"""Feed-forward bundle adjustment on one sparse camera–point graph."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pose import quat_to_mat


def scatter_softmax(scores, targets, dim_size):
    """Normalize attention independently for each destination node and head."""
    index = targets[:, None].expand_as(scores)
    maxima = scores.new_full((dim_size, scores.size(1)), -torch.inf)
    maxima.scatter_reduce_(0, index, scores, reduce="amax", include_self=True)
    values = (scores - maxima[targets]).exp()
    sums = scores.new_zeros(maxima.shape)
    sums.index_add_(0, targets, values)
    return values / (sums[targets] + 1e-16)


def q_mult(q1, q2):
    """Hamilton product for scalar-last (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = q1.unbind(dim=-1)
    x2, y2, z2, w2 = q2.unbind(dim=-1)

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return torch.stack((x, y, z, w), dim=-1)


def so3_exp_map(omega):
    """Map a rotation vector to a unit quaternion, including the zero-angle limit."""
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    mask = theta_sq < 1e-12
    theta = torch.sqrt(theta_sq.clamp_min(1e-12))
    scale_small = 0.5 - theta_sq / 48.0 + theta_sq * theta_sq / 3840.0
    scale_large = torch.sin(theta / 2.0) / theta
    scale = torch.where(mask, scale_small, scale_large)
    xyz = omega * scale
    w_small = 1.0 - theta_sq / 8.0 + theta_sq * theta_sq / 384.0
    w = torch.where(mask, w_small, torch.cos(theta / 2.0))
    return torch.cat([xyz, w], dim=-1)


class FFN(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))

    def forward(self, x):
        return self.net(x)


class Head(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_in // 2),
            nn.GELU(),
            nn.Linear(d_in // 2, d_in // 4),
            nn.GELU(),
            nn.Linear(d_in // 4, d_out),
        )

    def forward(self, x):
        return self.net(x)


class GraphCrossAttention(nn.Module):
    """Aggregate source messages over the observed edges of each target.

    ``edge_index[0]`` contains destination indices and ``edge_index[1]``
    contains source indices. Softmax normalizes incoming edges per destination
    and per attention head; nodes with no incoming edges receive a zero message.
    """

    def __init__(self, d_src, d_tgt, n_heads):
        super().__init__()
        d_total_out = d_tgt
        self.n_heads = n_heads
        self.d_head_per = d_total_out // n_heads
        self.scale = 1.0 / (self.d_head_per ** 0.5)

        self.W_q = nn.Linear(d_tgt, d_total_out, bias=False)
        self.W_k = nn.Linear(d_src, d_total_out, bias=False)
        self.W_v = nn.Linear(d_src, d_total_out, bias=False)

        self.W_b = nn.Parameter(torch.empty(1, n_heads, self.d_head_per))
        nn.init.kaiming_uniform_(self.W_b, a=0.2, nonlinearity="leaky_relu")

        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, src_feat, tgt_feat, edge_index):
        N_tgt, N_src = tgt_feat.size(0), src_feat.size(0)
        N_edges = edge_index.size(1)
        tgt_idx, src_idx = edge_index[0], edge_index[1]

        if N_edges == 0:
            out_dim = self.n_heads * self.d_head_per
            return tgt_feat.new_zeros((N_tgt, out_dim))

        q = self.W_q(tgt_feat).view(N_tgt, self.n_heads, self.d_head_per)
        k = self.W_k(src_feat).view(N_src, self.n_heads, self.d_head_per)
        v = self.W_v(src_feat).view(N_src, self.n_heads, self.d_head_per)

        # Normalize each head over the incoming edges of one target node.
        combined = self.leaky_relu(q[tgt_idx] + k[src_idx])
        logits = (combined * self.W_b).sum(dim=-1) * self.scale
        alpha = scatter_softmax(logits, tgt_idx, dim_size=N_tgt)

        msg = alpha.unsqueeze(-1) * v[src_idx]
        out_multi = msg.new_zeros((N_tgt, self.n_heads, self.d_head_per))
        out_multi.scatter_add_(dim=0, index=tgt_idx.view(N_edges, 1, 1).expand_as(msg), src=msg)

        return out_multi.reshape(N_tgt, -1)


class UpdateProjFeat(nn.Module):
    def __init__(self, d_p, d_v, d_s, d_g):
        super().__init__()
        self.ln_v = nn.LayerNorm(d_v)
        self.ln_s = nn.LayerNorm(d_s)
        self.ln_g = nn.LayerNorm(d_g)
        self.ln_p = nn.LayerNorm(d_p)

        self.ffn_proj = FFN(d_in=(d_v + d_s + d_g), d_hidden=(d_v + d_s + d_g), d_out=d_p)

        self.ffn_residual = FFN(d_in=(d_p + d_p), d_hidden=2 * d_p, d_out=d_p)
        # Both modules are carried by the released checkpoint and frozen during training.
        self.ln_p.requires_grad_(False)
        self.ffn_residual.requires_grad_(False)

    def forward(self, P, V, S, g, v_idx, s_idx):
        v_feat = self.ln_v(V[v_idx])
        s_feat = self.ln_s(S[s_idx])
        g_feat = self.ln_g(g.expand(P.size(0), -1))

        vs_context = torch.cat([v_feat, s_feat, g_feat], dim=-1)
        f_proj = self.ffn_proj(vs_context)

        return P + f_proj


class IterativeGNNLayer(nn.Module):
    """Update edges, aggregate them into cameras and points, then pool global context."""

    def __init__(self, d_p, d_v, d_s, d_g, n_heads=4):
        super().__init__()

        self.update_proj = UpdateProjFeat(d_p, d_v, d_s, d_g)

        self.attn_p2v = GraphCrossAttention(d_p, d_v, n_heads=n_heads)
        self.attn_p2s = GraphCrossAttention(d_p, d_s, n_heads=n_heads)

        self.ffn_v = FFN(d_v, d_v, d_v)
        self.ffn_s = FFN(d_s, d_s, d_s)
        self.conf_head = Head(d_p, 1)

        self.attn_v2g = GraphCrossAttention(d_v, d_g, n_heads=n_heads)
        self.attn_s2g = GraphCrossAttention(d_s, d_g, n_heads=n_heads)

        self.ffn_g = FFN(d_g * 2, d_g * 2, d_g)

        self.norm_p = nn.LayerNorm(d_p)
        self.norm_v = nn.LayerNorm(d_v)
        self.norm_s = nn.LayerNorm(d_s)
        self.norm_g = nn.LayerNorm(d_g)

    @staticmethod
    def _edge_counts(index, active_mask, dim_size):
        counts = torch.zeros(dim_size, device=index.device, dtype=torch.float32)
        if index.numel() > 0:
            counts.index_add_(0, index, active_mask.to(dtype=counts.dtype))
        return counts

    def _support_masks(
        self, v_idx, s_idx, active_mask, n_views, n_points, min_view_observations, min_point_observations
    ):
        support_v = self._edge_counts(v_idx, active_mask, n_views)
        support_s = self._edge_counts(s_idx, active_mask, n_points)
        return (
            support_v,
            support_s,
            support_v >= min_view_observations,
            support_s >= min_point_observations,
        )

    def _build_dynamic_masks(
        self,
        confidence,
        v_idx,
        s_idx,
        n_views,
        n_points,
        confidence_threshold,
        min_point_observations,
        min_view_observations,
        support_prune_iters,
    ):
        """Iteratively prune unsupported views, points and their incident observations."""
        if confidence.numel() == 0:
            device = confidence.device
            return {
                "active_mask": torch.zeros(0, device=device, dtype=torch.bool),
                "valid_v_mask": torch.zeros(n_views, device=device, dtype=torch.bool),
                "valid_s_mask": torch.zeros(n_points, device=device, dtype=torch.bool),
                "support_v": torch.zeros(n_views, device=device, dtype=torch.float32),
                "support_s": torch.zeros(n_points, device=device, dtype=torch.float32),
            }

        active_mask = confidence >= confidence_threshold

        prune_iters = max(int(support_prune_iters), 1)
        min_point_observations = max(int(min_point_observations), 0)
        min_view_observations = max(int(min_view_observations), 0)

        # The trained model takes one final pruning pass after the iteration
        # budget. Once the edge set is stable, its support counts are final.
        for _ in range(prune_iters + 1):
            support_v, support_s, valid_v_mask, valid_s_mask = self._support_masks(
                v_idx, s_idx, active_mask, n_views, n_points, min_view_observations, min_point_observations,
            )
            next_active = active_mask & valid_v_mask[v_idx] & valid_s_mask[s_idx]
            if torch.equal(next_active, active_mask):
                break
            active_mask = next_active

        else:
            # The last pass still removed edges. Report counts for the surviving set.
            support_v, support_s, valid_v_mask, valid_s_mask = self._support_masks(
                v_idx, s_idx, active_mask, n_views, n_points, min_view_observations, min_point_observations,
            )

        return {
            "active_mask": active_mask,
            "valid_v_mask": valid_v_mask,
            "valid_s_mask": valid_s_mask,
            "support_v": support_v,
            "support_s": support_s,
        }

    @staticmethod
    def _global_edges_from_mask(mask):
        indices = torch.where(mask)[0]
        return torch.stack([torch.zeros_like(indices), indices])

    def forward(
        self,
        P,
        V,
        S,
        g,
        v_idx,
        s_idx,
        edge_p2v,
        edge_p2s,
        confidence_min=0.03,
        confidence_threshold=0.1,
        min_point_observations=2,
        min_view_observations=10,
        support_prune_iters=10,
    ):
        P = self.update_proj(P, V, S, g, v_idx, s_idx)
        P_n = self.norm_p(P)
        confidence_logits = self.conf_head(P_n).squeeze(-1)
        confidence = confidence_min + (1.0 - confidence_min) * torch.sigmoid(confidence_logits)

        mask_info = self._build_dynamic_masks(
            confidence=confidence,
            v_idx=v_idx,
            s_idx=s_idx,
            n_views=V.size(0),
            n_points=S.size(0),
            confidence_threshold=confidence_threshold,
            min_point_observations=min_point_observations,
            min_view_observations=min_view_observations,
            support_prune_iters=support_prune_iters,
        )
        active_mask = mask_info["active_mask"]
        valid_v_mask = mask_info["valid_v_mask"]
        valid_s_mask = mask_info["valid_s_mask"]
        edge_p2v_active = edge_p2v[:, active_mask]
        edge_p2s_active = edge_p2s[:, active_mask]

        V_n = self.norm_v(V)

        msg_v = self.attn_p2v(P_n, V_n, edge_p2v_active)
        delta_V_feat = self.ffn_v(msg_v) * valid_v_mask.to(dtype=V.dtype).unsqueeze(-1)
        V = V + delta_V_feat

        S_n = self.norm_s(S)

        msg_s = self.attn_p2s(P_n, S_n, edge_p2s_active)
        delta_S_feat = self.ffn_s(msg_s) * valid_s_mask.to(dtype=S.dtype).unsqueeze(-1)
        S = S + delta_S_feat

        V_n = self.norm_v(V)
        S_n = self.norm_s(S)
        g_n = self.norm_g(g)

        edge_v2g_active = self._global_edges_from_mask(valid_v_mask)
        msg_g_v = self.attn_v2g(V_n, g_n, edge_v2g_active)

        edge_s2g_active = self._global_edges_from_mask(valid_s_mask)
        msg_g_s = self.attn_s2g(S_n, g_n, edge_s2g_active)

        g_delta = self.ffn_g(torch.cat([msg_g_v, msg_g_s], dim=-1))
        has_global_support = (valid_v_mask.any() | valid_s_mask.any()).to(dtype=g.dtype)
        g = g + has_global_support * g_delta

        mask_info["confidence"] = confidence
        mask_info["confidence_logits"] = confidence_logits
        return P, V, S, g, mask_info


class FFBA(nn.Module):
    """One forward pass refines one graph and returns predictions from every layer.

    M_t and O_t have leading dimensions [views, points]. Camera poses V_init
    use world-to-camera translation, an XYZW quaternion and vertical/horizontal
    FoV. Use K_pred for the refined intrinsics, including off-center principal points.
    """

    def __init__(self):
        super().__init__()
        d_p, d_s, d_v, d_g = 128, 128, 256, 256
        self.layer_num, self.embedding_dim, self.attention_heads = 8, 192, 8
        self.confidence_min, self.confidence_threshold = 0.03, 0.1
        self.min_point_observations, self.min_view_observations = 2, 10
        self.support_prune_iters = 10
        self.embed_P = FFN(d_in=2, d_hidden=self.embedding_dim, d_out=d_p)
        self.embed_S = FFN(d_in=3, d_hidden=self.embedding_dim, d_out=d_s)
        self.embed_V = FFN(d_in=9, d_hidden=self.embedding_dim, d_out=d_v)
        full7_embed_residual = FFN(d_in=7, d_hidden=self.embedding_dim, d_out=d_p)
        # Reproduce the seeded initialization: the two signed pixel offsets use
        # the first two columns of the training recipe's seven-column draw.
        rng_after_full7 = torch.random.get_rng_state()
        pixel2_embed = FFN(d_in=2, d_hidden=self.embedding_dim, d_out=d_p)
        with torch.no_grad():
            pixel2_embed.net[0].weight.copy_(full7_embed_residual.net[0].weight[:, :2])
            pixel2_embed.net[0].bias.copy_(full7_embed_residual.net[0].bias)
            pixel2_embed.net[2].weight.copy_(full7_embed_residual.net[2].weight)
            pixel2_embed.net[2].bias.copy_(full7_embed_residual.net[2].bias)
        torch.random.set_rng_state(rng_after_full7)
        self.embed_residual = pixel2_embed
        self.g_init = nn.Parameter(torch.randn(1, d_g) * 0.01)

        self.ln_P_in = nn.LayerNorm(d_p)
        self.ln_S_in = nn.LayerNorm(d_s)
        self.ln_V_in = nn.LayerNorm(d_v)

        self.layers = nn.ModuleList(
            [
                IterativeGNNLayer(d_p, d_v, d_s, d_g, n_heads=self.attention_heads)
                for _ in range(self.layer_num)
            ]
        )

        self.norm_head_v = nn.LayerNorm(d_v)
        self.norm_head_s = nn.LayerNorm(d_s)
        self.head_v = Head(d_v, 6)
        self.head_s = Head(d_s, 3)
        self.log_step_p = nn.Parameter(torch.full((self.layer_num,), -4.0))
        self.step_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_g),
                    nn.Linear(d_g, max(d_g // 2, 1)),
                    nn.GELU(),
                    nn.Linear(max(d_g // 2, 1), 3),
                )
                for _ in range(self.layer_num)
            ]
        )

        self._init_delta_heads(1e-3)
        self._init_step_heads(-2.5)
        self._init_confidence_heads(4.0)
        rng_before_focal = torch.random.get_rng_state()
        self.focal_head = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d_v), nn.Linear(d_v, 1)) for _ in range(self.layer_num)]
        )
        for head in self.focal_head:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        torch.random.set_rng_state(rng_before_focal)

    def _init_delta_heads(self, std):
        for head in (self.head_v, self.head_s):
            last = head.net[-1]
            nn.init.normal_(last.weight, mean=0.0, std=std)
            nn.init.zeros_(last.bias)

    def _init_step_heads(self, step_init):
        for head in self.step_head:
            last = head[-1]
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, step_init)

    def _init_confidence_heads(self, confidence_init):
        for layer in self.layers:
            last = layer.conf_head.net[-1]
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, confidence_init)

    @staticmethod
    def _residual(pose, points, pixels, vi, si, H, W, K):
        """Scale signed reprojection displacement by 2 / max(height, width)."""
        rotation = quat_to_mat(pose[:, 3:7])
        rotated_points = torch.bmm(rotation[vi], points[si].unsqueeze(-1))
        camera = (rotated_points + pose[vi, :3].unsqueeze(-1)).squeeze(-1)
        homogeneous = (K[vi] @ camera.unsqueeze(-1)).squeeze(-1)
        z = camera[:, 2]
        sign = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))
        denominator = sign * z.abs().clamp_min(1e-6)
        return (homogeneous[:, :2] / denominator[:, None] - pixels) * (2.0 / max(float(H), float(W)))

    def forward(self, M_t, S_init, V_init, O_t, H, W, K_init):
        """Refine a single graph, retaining the input camera and point ordering.

        Args:
            M_t: Pixel observations, shape ``[views, points, 2]``.
            S_init: World-space points, shape ``[points, 3]``.
            V_init: Camera encoding ``[t_xyz, q_xyzw, fov_y, fov_x]``,
                shape ``[views, 9]``, with world-to-camera poses.
            O_t: Observation visibility, shape ``[views, points]``.
            H, W: Image height and width used to normalize edge features.
            K_init: Pinhole intrinsics, shape ``[views, 3, 3]``.

        Returns:
            One prediction dictionary per layer. ``V_pred`` and ``S_pred``
            preserve the input shapes. ``K_pred`` contains the refined focal
            lengths; the FoV slots in ``V_pred`` remain the input encoding.
            Confidence and active masks follow ``torch.where(O_t > 0.5)``
            in view-major order, including observations removed from messages.
        """
        if V_init.ndim != 2 or V_init.shape[1] != 9 or S_init.ndim != 2 or S_init.shape[1] != 3:
            raise ValueError("Expected V_init [views,9] and S_init [points,3]")
        shape = (V_init.shape[0], S_init.shape[0])
        if M_t.shape != (*shape, 2) or O_t.shape != shape:
            raise ValueError("M_t and O_t must share the camera and point dimensions")
        if K_init.ndim == 4 and K_init.shape[0] == 1:
            K_init = K_init[0]
        if K_init.shape != (V_init.shape[0], 3, 3):
            raise ValueError(f"Expected K_init [views,3,3], received {tuple(K_init.shape)}")
        if S_init.shape[0] == 0 or min(H, W) < 2:
            raise ValueError("The graph must contain points and both image dimensions must exceed one.")
        device = M_t.device
        v_idx, s_idx = torch.where(O_t if O_t.dtype == torch.bool else O_t > 0.5)
        if not v_idx.numel():
            raise ValueError("The graph must contain measured observations")
        observation_ids = torch.arange(v_idx.numel(), device=device)
        edge_p2v = torch.stack([v_idx, observation_ids])
        edge_p2s = torch.stack([s_idx, observation_ids])
        uvs_raw = M_t[v_idx, s_idx]
        uvs_norm = uvs_raw.clone()
        uvs_norm[:, 0] = 2.0 * uvs_raw[:, 0] / (W - 1) - 1.0
        uvs_norm[:, 1] = 2.0 * uvs_raw[:, 1] / (H - 1) - 1.0

        P_input = self.ln_P_in(self.embed_P(uvs_norm))
        # A common scene scale for points and translations preserves projection.
        S_centroid = S_init.mean(dim=0, keepdim=True)
        S_scale = torch.norm(S_init - S_centroid, dim=-1).mean() + 1e-6

        S_init_norm = S_init / S_scale
        S_input = self.ln_S_in(self.embed_S(S_init_norm))

        t_init_norm = V_init[:, :3] / S_scale
        V_init_norm = torch.cat([t_init_norm, V_init[:, 3:]], dim=-1)
        V_input = self.ln_V_in(self.embed_V(V_init_norm))

        g_input = self.g_init.clone()

        # Feature states: cameras (v), points (s), observations (p), global (g).
        h_v = V_input
        h_s = S_input
        h_p = P_input
        h_g = g_input

        curr_V = V_init.clone()
        curr_S = S_init.clone()
        K_base = K_init.to(device=curr_S.device, dtype=curr_S.dtype)
        K_curr = K_base.clone()
        predictions_list = []

        for i, layer in enumerate(self.layers):
            # Geometry conditions the edge features. Only the residual embedding
            # and its step size receive gradients through this injection.
            with torch.no_grad():
                residual = self._residual(curr_V, curr_S, uvs_raw, v_idx, s_idx, H, W, K_curr)
            h_p = h_p + F.softplus(self.log_step_p[i]) * self.embed_residual(residual)
            h_p, h_v, h_s, h_g, mask_info = layer(
                h_p,
                h_v,
                h_s,
                h_g,
                v_idx,
                s_idx,
                edge_p2v,
                edge_p2s,
                confidence_min=self.confidence_min,
                confidence_threshold=self.confidence_threshold,
                min_point_observations=self.min_point_observations,
                min_view_observations=self.min_view_observations,
                support_prune_iters=self.support_prune_iters,
            )
            delta_v = self.head_v(self.norm_head_v(h_v))
            delta_s = self.head_s(self.norm_head_s(h_s))

            step = F.softplus(self.step_head[i](h_g)).squeeze(0)
            step_s, step_t, step_r = step[0], step[1], step[2]

            valid_s_update = mask_info["valid_s_mask"].to(dtype=delta_s.dtype).unsqueeze(-1)
            valid_v_update = mask_info["valid_v_mask"].to(dtype=delta_v.dtype).unsqueeze(-1)
            delta_s = delta_s * S_scale
            curr_S = curr_S + valid_s_update * step_s * delta_s

            dt = delta_v[:, 0:3] * S_scale
            curr_V_t = curr_V[:, :3] + valid_v_update * step_t * dt

            d_omega = valid_v_update * step_r * delta_v[:, 3:6]
            curr_V_q = curr_V[:, 3:7]
            dq = so3_exp_map(d_omega)
            curr_V_q_new = q_mult(curr_V_q, dq)
            curr_V_q_new = F.normalize(curr_V_q_new, p=2, dim=-1, eps=1e-6)
            curr_V = torch.cat([curr_V_t, curr_V_q_new, curr_V[:, 7:9]], dim=-1)

            # Each layer predicts an absolute correction relative to the input focal length.
            delta_f = self.focal_head[i](h_v).squeeze(-1)
            delta_f = delta_f * mask_info["valid_v_mask"].to(delta_f.dtype)
            focal_scale = 1.0 + delta_f
            if not torch.isfinite(focal_scale).all() or torch.any(focal_scale <= 0):
                raise FloatingPointError(
                    "Predicted per-view focal scales must be finite and strictly positive."
                )
            K_curr = K_base.clone()
            K_curr[:, 0, 0] = K_base[:, 0, 0] * focal_scale
            K_curr[:, 1, 1] = K_base[:, 1, 1] * focal_scale

            prediction = {
                "V_pred": curr_V,
                "S_pred": curr_S,
                "confidence": mask_info["confidence"],
                "confidence_logits": mask_info["confidence_logits"],
                "active_mask": mask_info["active_mask"],
                "valid_v_mask": mask_info["valid_v_mask"],
                "valid_s_mask": mask_info["valid_s_mask"],
                "support_v": mask_info["support_v"],
                "support_s": mask_info["support_s"],
                "confidence_threshold": self.confidence_threshold,
                "K_pred": K_curr,
                "delta_f": delta_f,
                "focal_scale": focal_scale,
            }
            predictions_list.append(prediction)
        return predictions_list
