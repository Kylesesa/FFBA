"""Step 3 kernels: ALIKED, LightGlue and geometrically verified multiview tracks."""

from collections import defaultdict, deque

import torch
from torch.nn import functional as F


def _candidate_pairs(features):
    n = len(features)
    # Adjacent frames cover short motions. Descriptor retrieval adds loop closures.
    pairs = {(i, j) for i in range(n) for j in range(i + 1, min(i + 6, n))}
    descriptors = []
    for index, view in enumerate(features):
        desc = view["descriptors"][0].detach().float()
        if desc.shape[0] == 0:
            raise ValueError(f"View {index} has no ALIKED features for retrieval.")
        descriptors.append(F.normalize(F.normalize(desc, dim=-1).mean(0), dim=0))
    embeddings = torch.stack(descriptors)
    similarity = embeddings @ embeddings.T
    similarity.fill_diagonal_(-float("inf"))
    for i, row in enumerate(similarity):
        for j in torch.topk(row, min(10, n - 1)).indices.tolist():
            pairs.add((min(i, j), max(i, j)))
    return sorted(pairs, key=lambda pair: (pair[1] - pair[0], *pair))


def _merge_edges(edges):
    """Merge high-confidence edges first, forbidding two keypoints from the same view."""
    parent, sizes, views = {}, {}, {}
    neighbors = defaultdict(set)

    def find(node):
        if node not in parent:
            parent[node], sizes[node], views[node] = node, 1, 1 << node[0]
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != node:
            previous = node
            node = parent[node]
            parent[previous] = root
        return root

    for _, a, b in sorted(edges, key=lambda edge: edge[0], reverse=True):
        left, right = find(a), find(b)
        if left != right:
            if views[left] & views[right]:
                continue
            if sizes[left] < sizes[right]:
                left, right = right, left
            parent[right] = left
            sizes[left] += sizes[right]
            views[left] |= views[right]
        neighbors[a].add(b)
        neighbors[b].add(a)

    components = defaultdict(list)
    for node in parent:
        components[find(node)].append(node)
    tracks = []
    for component in components.values():
        if len(component) == 2:
            tracks.append(sorted(component))
            continue
        # Retain only the 2-core: a three-view chain lacks a closing match.
        degree = {node: len(neighbors[node]) for node in component}
        leaves = deque(node for node in component if degree[node] < 2)
        while leaves:
            node = leaves.popleft()
            if node not in degree:
                continue
            del degree[node]
            for other in neighbors[node]:
                if other in degree:
                    degree[other] -= 1
                    if degree[other] < 2:
                        leaves.append(other)
        while degree:
            start = next(iter(degree))
            stack, group = [start], []
            del degree[start]
            while stack:
                node = stack.pop()
                group.append(node)
                for other in neighbors[node]:
                    if other in degree:
                        del degree[other]
                        stack.append(other)
            if len(group) >= 3:
                tracks.append(sorted(group))
    return sorted(tracks, key=lambda track: (-len(track), *track[0]))


@torch.inference_mode()
def build_tracks(images, original_sizes, device):
    """Return pixel coordinates and hard visibility in original-image order."""
    import cv2
    from lightglue import ALIKED, LightGlue

    from .matching import SceneMatcher

    cv2.setRNGSeed(42)
    extractor = ALIKED(max_num_keypoints=4096).eval().to(device)
    features = [extractor.extract(image.to(device)) for image in images]
    pairs = _candidate_pairs(features)
    matcher = SceneMatcher(LightGlue(features="aliked", depth_confidence=0.95).eval().to(device), features)
    keypoints = [view["keypoints"][0] for view in features]
    edges = []
    for i, j in pairs:
        matches, scores = matcher.match(i, j)
        keep = scores >= 0.2
        matches, scores = matches[keep], scores[keep]
        if len(scores) < 30:
            continue
        xy0 = keypoints[i][matches[:, 0]].cpu().numpy()
        xy1 = keypoints[j][matches[:, 1]].cpu().numpy()
        try:
            _, inliers = cv2.findFundamentalMat(xy0, xy1, cv2.USAC_MAGSAC, 0.5, 0.999)
        except cv2.error:
            continue
        if inliers is None:
            continue
        mask = inliers.ravel().astype(bool)
        if mask.sum() < 30 or mask.mean() < 0.1:
            continue
        for (a, b), score in zip(matches.cpu().numpy()[mask].tolist(), scores.cpu().numpy()[mask].tolist()):
            edges.append((score, (i, a), (j, b)))

    tracks = _merge_edges(edges)
    if not tracks:
        raise ValueError("No geometrically verified multiview tracks survived.")
    coordinates = torch.zeros(len(images), len(tracks), 2, device=device)
    visible = torch.zeros(len(images), len(tracks), device=device)
    by_view = defaultdict(list)
    for track_id, track in enumerate(tracks):
        for view, keypoint_id in track:
            by_view[view].append((track_id, keypoint_id))
    for view, rows in by_view.items():
        track_ids, keypoint_ids = zip(*rows)
        h, w = images[view].shape[-2:]
        original_h, original_w = original_sizes[view]
        xy = keypoints[view][list(keypoint_ids)].float()
        scale = xy.new_tensor([original_w / w, original_h / h])
        coordinates[view, list(track_ids)] = xy * scale
        visible[view, list(track_ids)] = 1
    return coordinates, visible
