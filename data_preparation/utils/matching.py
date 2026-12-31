"""Reuse LightGlue's first self-attention block for every pair involving a view.

Adapted from cvg/LightGlue's pair matching loop (Apache 2.0; see LICENSE).
Only the first self-attention results are cached.
"""

import torch
from lightglue.lightglue import filter_matches, normalize_keypoints


class SceneMatcher:
    def __init__(self, model, features):
        self.model = model
        self.cache = []
        for view in features:
            xy = normalize_keypoints(view["keypoints"], view["image_size"]).clone()
            descriptors = model.input_proj(view["descriptors"].detach().contiguous())
            encoding = model.posenc(xy)
            per_view = model.transformers[0].self_attn(descriptors, encoding)
            self.cache.append((per_view, encoding))

    def _prune(self, layer, desc, encoding, ids, confidence):
        scores = self.model.log_assignment[layer].get_matchability(desc)
        keep = torch.where(self.model.get_pruning_mask(confidence, scores, layer))[1]
        return desc.index_select(1, keep), encoding.index_select(-2, keep), ids.index_select(1, keep)

    def match(self, i, j):
        model = self.model
        left, enc0 = self.cache[i]
        right, enc1 = self.cache[j]
        m, n = left.shape[1], right.shape[1]
        ids0 = torch.arange(m, device=left.device)[None]
        ids1 = torch.arange(n, device=left.device)[None]
        pruning_threshold = model.pruning_min_kpts(left.device)
        for layer, transformer in enumerate(model.transformers):
            if left.shape[1] == 0 or right.shape[1] == 0:
                break
            if layer == 0:
                left, right = transformer.cross_attn(left, right)
            else:
                left, right = transformer(left, right, enc0, enc1)
            if layer == len(model.transformers) - 1:
                break
            conf0, conf1 = model.token_confidence[layer](left, right)
            if model.check_if_stop(conf0[..., :m], conf1[..., :n], layer, m + n):
                break
            if model.conf.width_confidence > 0 and left.shape[1] > pruning_threshold:
                left, enc0, ids0 = self._prune(layer, left, enc0, ids0, conf0)
            if model.conf.width_confidence > 0 and right.shape[1] > pruning_threshold:
                right, enc1, ids1 = self._prune(layer, right, enc1, ids1, conf1)

        if left.shape[1] == 0 or right.shape[1] == 0:
            return left.new_empty((0, 2), dtype=torch.long), left.new_empty((0,))
        scores, _ = model.log_assignment[layer](left, right)
        matches, _, confidence, _ = filter_matches(scores, model.conf.filter_threshold)
        indices = torch.where(matches[0] > -1)[0]
        pairs = torch.stack((ids0[0, indices], ids1[0, matches[0, indices]]), dim=-1)
        return pairs, confidence[0, indices]
