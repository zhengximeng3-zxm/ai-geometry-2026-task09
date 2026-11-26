"""CPU inference port of the OpenShape B/32 point patch transformer."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

LABELS = [
    "chair",
    "table",
    "cabinet",
    "stool",
    "sofa",
    "door",
    "window",
    "picture frame",
    "wall",
    "floor",
    "door handle",
    "box",
]


def sample_surface(tris, count=10000):
    # Canonical face ordering removes dependence on the file's triangle order.
    tris = tris[np.lexsort(tris.mean(1).round(6).T)]
    rng = np.random.default_rng(91)
    edges = tris[:, 1:] - tris[:, :1]
    areas = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    ids = rng.choice(len(tris), count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    pts = tris[ids, 0] + (edges[ids] * uv[:, :, None]).sum(1)
    pts -= pts.mean(0)
    return (pts / np.linalg.norm(pts, axis=1).max()).astype("float32")


def patches(xyz):
    # Farthest-point sampling, then first 256 source indices in radius 0.4.
    ids = []
    distance = np.full(len(xyz), np.inf)
    farthest = 0
    groups = []
    for _ in range(64):
        ids.append(farthest)
        delta = xyz - xyz[farthest]
        sq = np.einsum("ij,ij->i", delta, delta)
        near = np.flatnonzero(sq <= 0.4**2)[:256]
        groups.append(np.pad(near, (0, 256 - len(near)), constant_values=near[0]))
        distance = np.minimum(distance, sq)
        farthest = int(distance.argmax())
    centers = xyz[ids]
    neighborhood = xyz[np.array(groups)]
    feats = np.concatenate(
        [
            neighborhood - centers[:, None],
            neighborhood,
            np.full_like(neighborhood, 0.4),
        ],
        axis=2,
    )
    return torch.from_numpy(centers), torch.from_numpy(feats)


class Encoder:
    def __init__(self, weights):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        weights = Path(weights)
        state = torch.load(weights / "model.pt", weights_only=True, map_location="cpu")
        self.w = {
            k.removeprefix("pc_encoder."): v
            for k, v in state.items()
            if k.startswith("pc_encoder.")
        }
        self.text = torch.from_numpy(np.load(Path(__file__).with_name("text_b32.npy")))

    @torch.inference_mode()
    def score(self, tris):
        centers, features = patches(sample_surface(tris))
        w = self.w

        def affine(x, key):
            return F.linear(
                x,
                w[key + ".weight"].squeeze(-1)
                if w[key + ".weight"].ndim == 3
                else w[key + ".weight"],
                w.get(key + ".bias"),
            )

        def norm(x, key):
            return F.layer_norm(x, (512,), w[key + ".weight"], w[key + ".bias"])

        for i in range(3):
            conv = f"sa.mlp_convs.{i}"
            bn = f"sa.mlp_bns.{i}"
            features = F.linear(
                features, w[conv + ".weight"][:, :, 0, 0], w[conv + ".bias"]
            )
            features = F.relu(
                (features - w[bn + ".running_mean"])
                * torch.rsqrt(w[bn + ".running_var"] + 1e-5)
                * w[bn + ".weight"]
                + w[bn + ".bias"]
            )
        tokens = norm(
            affine(torch.cat([centers, features.amax(1)], 1), "lift.0"), "lift.2"
        )
        tokens = torch.cat([w["cls_token"][None, :], tokens])
        for i in range(12):
            a = f"transformer.layers.{i}.0"
            b = f"transformer.layers.{i}.1"
            q, k, v = (
                affine(norm(tokens, a + ".norm"), a + ".fn.to_qkv")
                .reshape(65, 3, 8, 64)
                .permute(1, 2, 0, 3)
            )
            attention = torch.softmax(q @ k.transpose(-2, -1) / 8, dim=-1)
            tokens = tokens + affine(
                (attention @ v).transpose(0, 1).reshape(65, 512), a + ".fn.to_out.0"
            )
            tokens = tokens + affine(
                F.gelu(affine(norm(tokens, b + ".norm"), b + ".fn.net.0")),
                b + ".fn.net.3",
            )
        sims = F.normalize(tokens[:1], dim=1) @ self.text.T
        return {label: round(float(score), 6) for label, score in zip(LABELS, sims[0])}
