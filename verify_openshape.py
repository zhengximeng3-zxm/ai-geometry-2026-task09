"""Compare official B32 and the local CPU port on the same input/weights."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from encoder import LABELS, Encoder, sample_surface
from geometry import read_package


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--upstream", default="local/upstream-verification")
    p.add_argument("--weights", default="local")
    a = p.parse_args()
    os.environ.setdefault("DGLBACKEND", "pytorch")
    sys.path[:0] = [
        str(Path(a.upstream).resolve()),
        str(Path("local/refdeps").resolve()),
    ]
    import dgl.geometry
    import openshape

    model = Encoder(a.weights)
    ref = openshape.B32(
        torch.load(Path(a.weights) / "model.pt", weights_only=True, map_location="cpu")
    ).eval()
    native_fps = dgl.geometry.farthest_point_sampler
    meshes = read_package(a.input)
    records = []
    with torch.inference_mode():
        for index in [-1, -3, -5]:
            mesh = meshes[index]
            xyz = sample_surface(mesh)
            cloud = torch.from_numpy(
                np.concatenate([xyz, np.full_like(xyz, 0.4)], axis=1).T.copy()
            )[None]
            dgl.geometry.farthest_point_sampler = native_fps
            torch.manual_seed(91)
            native = torch.nn.functional.normalize(ref(cloud), dim=-1) @ model.text.T
            # Keep DGL's real operator and only match the starting-point policy.
            dgl.geometry.farthest_point_sampler = lambda xyz, n: native_fps(
                xyz, n, start_idx=0
            )
            aligned = torch.nn.functional.normalize(ref(cloud), dim=-1) @ model.text.T
            local = model.score(mesh)
            delta = np.abs(aligned.numpy().ravel() - [local[k] for k in LABELS]).max()
            records.append(
                {
                    "fixture": index,
                    "upstream_top": LABELS[native.argmax().item()],
                    "aligned_top": LABELS[aligned.argmax().item()],
                    "local_top": max(local, key=local.get),
                    "max_cosine_difference_fixed_start": float(delta),
                }
            )
    dgl.geometry.farthest_point_sampler = native_fps
    report = {
        "upstream_commit": subprocess.check_output(
            ["git", "-C", a.upstream, "rev-parse", "HEAD"], text=True
        ).strip(),
        "comparisons": records,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/upstream-parity.json").write_text(json.dumps(report, indent=2))
    print(report)
    if any(s["max_cosine_difference_fixed_start"] > 0.0001 for s in records):
        raise SystemExit("Parity tolerance exceeded")


if __name__ == "__main__":
    main()
