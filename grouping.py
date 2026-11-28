"""Compare nested geometric partitions using whole-chair shape evidence."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def partitions(
    tris, shells, indices, span, ground, height, encoder, score, geometry_only=False
):
    if not indices:
        return []
    lo = np.array([tris[shells[i]].reshape(-1, 3).min(0) for i in indices])
    hi = np.array([tris[shells[i]].reshape(-1, 3).max(0) for i in indices])
    gaps = np.maximum(lo[:, None] - hi[None, :], lo[None, :] - hi[:, None])
    dist = np.linalg.norm(np.maximum(gaps, 0), axis=-1)
    legacy = 0.012 * span
    radius = max(legacy, 0.035 * height)

    def tree_for(sub):
        return (
            linkage(squareform(dist[np.ix_(sub, sub)], checks=False), method="single")
            if len(sub) > 1
            else None
        )

    def cuts(sub, threshold, tree):
        if len(sub) == 1:
            return [tuple(sub)]
        labels = fcluster(tree, threshold, criterion="distance")
        return [
            tuple(sub[k] for k in np.flatnonzero(labels == v))
            for v in np.unique(labels)
        ]

    output = []
    all_ids = list(range(len(indices)))
    for neighborhood in cuts(all_ids, radius if encoder else legacy, tree_for(all_ids)):
        tree = tree_for(neighborhood)
        default = cuts(neighborhood, np.nextafter(legacy, 0), tree)
        best = default
        trials = []
        if encoder and len(neighborhood) > 1:
            # A geometric split is observable only when a different inter-shell gap opens.
            levels = np.unique(np.r_[0.0, tree[:, 2]])
            proposals = {tuple(sorted(default)), (neighborhood,)}
            for level in levels[(levels >= 0) & (levels <= radius)]:
                proposals.add(tuple(sorted(cuts(neighborhood, level, tree))))
            best_value = -np.inf
            for proposal in sorted(proposals):
                margins = []
                for group in proposal:
                    low = lo[list(group)].min(0)
                    high = hi[list(group)].max(0)
                    if (
                        abs(low[1] - ground) > 0.04 * height
                        or high[1] - low[1] < 0.06 * height
                    ):
                        break
                    geom = tris[np.concatenate([shells[indices[i]] for i in group])]
                    # Each proposed chair needs both an above-ground horizontal surface
                    # and geometry extending above that surface.
                    cross = np.cross(geom[:, 1] - geom[:, 0], geom[:, 2] - geom[:, 0])
                    y = (geom[:, :, 1].mean(1) - low[1]) / (high[1] - low[1])
                    horizontal = np.abs(cross[:, 1]) > 0.9 * np.linalg.norm(
                        cross, axis=1
                    )
                    if not np.any(horizontal & (y > 0.16) & (y < 0.84)):
                        break
                    if geometry_only:
                        margins.append(0.0)
                        continue
                    scores = score(tuple(sorted(indices[i] for i in group)))
                    margin = scores["chair"] - max(
                        v for k, v in scores.items() if k != "chair"
                    )
                    if margin <= 0.004:
                        break
                    margins.append(margin)
                valid = len(margins) == len(proposal)
                value = min(margins) if valid else None
                trials.append(
                    {
                        "groups": [[int(indices[i]) + 1 for i in g] for g in proposal],
                        "weakest_margin": None if geometry_only else value,
                        "valid": valid,
                    }
                )
                objective = len(proposal) if geometry_only else value
                if valid and (
                    objective > best_value
                    or (objective == best_value and list(proposal) == default)
                ):
                    best_value = objective
                    best = list(proposal)
        chosen = {tuple(int(indices[i]) + 1 for i in g) for g in best}
        for trial in trials:
            trial["selected"] = set(map(tuple, trial["groups"])) == chosen
        for group in best:
            output.append((sorted(indices[i] for i in group), trials))
    return output
