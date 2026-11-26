"""Evaluation only: source labels never enter identify(). Fixed, disclosed fixtures."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from encoder import Encoder
from geometry import bounds, read_package
from recognize import identify

REFERENCE = [
    "floor",
    "wall",
    "wall",
    "wall",
    "door",
    "door",
    "door",
    "door",
    "door",
    "window",
    "window",
    "picture frame",
    "picture frame",
    "chair",
]
INSTANCES = [0, 1, 2, 3, 4, 4, 4, 4, 4, 5, 5, 6, 6, 7]
HOST = {4: 1, 5: 2, 6: 3}


def brick(center, size):
    vertices = (
        np.array(
            [[x, y, z] for x in [-0.5, 0.5] for y in [-0.5, 0.5] for z in [-0.5, 0.5]]
        )
        * size
        + center
    )
    faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ]
    return vertices[
        np.array([[f[0], f[a], f[b]] for f in faces for a, b in [(1, 2), (2, 3)]])
    ]


def furniture(style):
    if style in ["pedestal-chair", "armchair", "bench", "lectern"]:
        if style == "lectern":
            return np.concatenate(
                [
                    brick([0, 0.04, 0], [0.48, 0.08, 0.48]),
                    brick([0, 0.52, 0], [0.09, 0.88, 0.09]),
                    brick([0, 1, 0], [0.62, 0.08, 0.42]),
                    brick([0, 1.09, -0.18], [0.62, 0.1, 0.05]),
                ]
            )
        if style == "pedestal-chair":
            return np.concatenate(
                [
                    brick([0, 0.035, 0], [0.48, 0.07, 0.48]),
                    brick([0, 0.225, 0], [0.07, 0.31, 0.07]),
                    brick([0, 0.42, 0], [0.49, 0.08, 0.48]),
                    brick([0, 0.69, -0.21], [0.49, 0.46, 0.055]),
                ]
            )
        if style == "armchair":
            return np.concatenate(
                [furniture("slat-chair")]
                + [
                    brick([side * 0.24, 0.53, 0], [0.065, 0.15, 0.44])
                    for side in [-1, 1]
                ]
            )
        return np.concatenate(
            [brick([0, 0.44, 0], [1.5, 0.08, 0.45])]
            + [brick([x, 0.20, 0], [0.12, 0.40, 0.38]) for x in [-0.58, 0.58]]
        )
    if style == "crate":
        return brick([0, 0.38, 0], [0.55, 0.76, 0.46])
    if style in ["shelf", "nightstand", "steps"]:
        if style == "shelf":
            return np.concatenate(
                [brick([x, 0.56, 0], [0.05, 1.12, 0.34]) for x in [-0.32, 0.32]]
                + [brick([0, y, 0], [0.59, 0.04, 0.34]) for y in [0.08, 0.48, 1.08]]
            )
        if style == "nightstand":
            return np.concatenate(
                [
                    brick([0, 0.18, 0], [0.45, 0.36, 0.4]),
                    brick([0, 0.38, 0], [0.55, 0.04, 0.48]),
                    brick([0, 0.49, -0.1], [0.4, 0.18, 0.22]),
                ]
            )
        return np.concatenate(
            [
                brick([0, 0.10, 0], [0.55, 0.20, 0.65]),
                brick([0, 0.3, -0.10], [0.55, 0.20, 0.45]),
                brick([0, 0.50, -0.20], [0.55, 0.20, 0.25]),
            ]
        )
    if style in ["child-chair", "high-chair", "wide-chair"]:
        scale = {
            "child-chair": [0.52, 0.40, 0.52],
            "high-chair": [1, 1.94, 1],
            "wide-chair": [1.55, 1, 1],
        }[style]
        return furniture("slat-chair") * scale
    top = 0.43 if style != "table" else 0.72
    width = 0.49 if style != "table" else 1.05
    pieces = [brick([0, top, 0], [width, 0.06, 0.46])]
    for x in [-1, 1]:
        for z in [-1, 1]:
            pieces.append(
                brick(
                    [x * (width / 2 - 0.04), (top - 0.03) / 2, z * 0.19],
                    [0.046, top - 0.03, 0.046],
                )
            )
    if style in ["slat-chair", "tall-chair"]:
        height = 0.43 if style == "slat-chair" else 0.73
        for x in [-1, 1]:
            pieces.append(
                brick([x * 0.2, top + 0.03 + height / 2, -0.19], [0.04, height, 0.04])
            )
        pieces.append(brick([0, top + height, -0.19], [0.44, 0.08, 0.045]))
    return np.concatenate(pieces)


def fixtures(package):
    # These independently assigned annotations apply only to this supplied export.
    meshes = read_package(package)[4:]
    if list(map(len, meshes)) != [
        12,
        28,
        32,
        12,
        12,
        12,
        12,
        12,
        528,
        32,
        12,
        32,
        12,
        176,
    ]:
        raise ValueError("Reference annotation is for the official glTF export only")
    for index, (name, style, scale, angle) in enumerate(
        [
            ("original", None, 1, 0),
            ("rigid-shuffle", None, 1, 37),
            ("smaller-room", None, 0.78, 115),
            ("larger-room", None, 1.32, 214),
            ("move-chair", None, 1, 22),
            ("resize-chair", None, 1, 59),
            ("slat-chair", "slat-chair", 1, 18),
            ("tall-chair", "tall-chair", 1, 76),
            ("stool", "stool", 1, 0),
            ("table", "table", 1, 52),
            ("crate", "crate", 1, 15),
            ("stretch-room", None, 1, 31),
            ("wider-window", None, 1, 40),
            ("child-chair", "child-chair", 1, 47),
            ("high-chair", "high-chair", 1, 53),
            ("wide-chair", "wide-chair", 1, 106),
            ("shelf", "shelf", 1, 29),
            ("nightstand", "nightstand", 1, 35),
            ("steps", "steps", 1, 62),
            ("pedestal-chair", "pedestal-chair", 1, 44),
            ("armchair", "armchair", 1, 24),
            ("bench", "bench", 1, 79),
            ("lectern", "lectern", 1, 103),
        ]
    ):
        parts = [m.copy() for m in meshes]
        labels = list(REFERENCE)
        lo, hi = bounds(parts[-1])
        anchor = (lo + hi) / 2
        anchor[1] = lo[1]
        if style:
            parts[-1] = furniture(style) + anchor
            labels[-1] = "chair" if "chair" in style else "unknown"
        if name == "move-chair":
            parts[-1] += np.array([1.1, 0, -0.5])
        if name == "resize-chair":
            parts[-1] = (parts[-1] - anchor) * [1.22, 0.87, 1.16] + anchor
        if name == "stretch-room":
            parts = [m * [1.17, 1, 0.9] for m in parts]
        if name == "wider-window":
            # Stretch back-wall opening and both window components together.
            for j in [2, 9, 10]:
                x = parts[j][:, :, 0]
                mask = np.abs(x - 7) < 0.9
                x[mask] = 7 + 1.19 * (x[mask] - 7)
        raw = np.concatenate(parts) * scale
        raw = raw @ Rotation.from_euler("y", angle, degrees=True).as_matrix().T
        truth = np.concatenate([[lab] * len(m) for lab, m in zip(labels, parts)])
        inst = np.concatenate([[i] * len(m) for i, m in zip(INSTANCES, parts)])
        if index:
            raw += np.array([1.73, 2.22, -4.36])
            order = np.random.default_rng(600 + index).permutation(len(raw))
            raw, truth, inst = raw[order], truth[order], inst[order]
        yield name, raw, truth, inst
    from rooms import build_room

    for name, w, depth, angle in [
        ("independent-narrow", 3.8, 3.6, 47),
        ("independent-wide", 5.7, 4.4, 68),
    ]:
        parts = build_room(brick, furniture, w, depth, angle)
        raw = np.concatenate(parts)
        truth = np.concatenate([[lab] * len(m) for lab, m in zip(REFERENCE, parts)])
        inst = np.concatenate([[i] * len(m) for i, m in zip(INSTANCES, parts)])
        order = np.random.default_rng(357).permutation(len(raw))
        yield name, raw[order], truth[order], inst[order]


def assess(raw, truth, inst, result):
    pred = np.full(len(raw), "unassigned", dtype=object)
    mapping = {}
    matches = 0
    areas = (
        np.linalg.norm(np.cross(raw[:, 1] - raw[:, 0], raw[:, 2] - raw[:, 0]), axis=1)
        / 2
    )
    seen = set()
    for o in result["objects"]:
        ix = np.concatenate([r["faces"] for r in o["regions"]])
        pred[ix] = o["class"]
        i = int(np.bincount(inst[ix], weights=areas[ix]).argmax())
        inter = areas[ix][inst[ix] == i].sum()
        union = areas[inst == i].sum() + areas[ix].sum() - inter
        if (
            inter / union >= 0.5
            and o["class"] == truth[np.flatnonzero(inst == i)[0]]
            and i not in seen
        ):
            matches += 1
            seen.add(i)
            mapping[o["id"]] = i
    relations = sum(
        mapping.get(o["host"]) == HOST[mapping[o["id"]]]
        for o in result["objects"]
        if mapping.get(o["id"]) in HOST
    )
    chair_room = any(
        o["class"] == "chair" and o["host"] == "room-1" and mapping.get(o["id"]) == 7
        for o in result["objects"]
    )
    return {
        "correct_instances": matches,
        "expected_instances": len(np.unique(inst)),
        "predicted_instances": len(result["objects"]),
        "surface_accuracy": round(float(areas[pred == truth].sum() / areas.sum()), 5),
        "host_walls_correct": relations,
        "chair_room_correct": chair_room if "chair" in truth else None,
        "furniture_output": sorted(set(pred[inst == 7])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--weights", default="local")
    p.add_argument("--out", default="results/benchmark.json")
    a = p.parse_args()
    model = Encoder(a.weights)
    rows = []
    for name, raw, truth, inst in fixtures(a.input):
        for mode, encoder in [
            ("rules", None),
            ("adaptive-rules", None),
            ("hybrid", model),
        ]:
            start = time.perf_counter()
            res = identify(raw, encoder, adaptive_rules=mode == "adaptive-rules")
            row = assess(raw, truth, inst, res)
            row.update(
                scene=name, method=mode, seconds=round(time.perf_counter() - start, 4)
            )
            rows.append(row)
            print(
                name,
                mode,
                row["correct_instances"],
                row["furniture_output"],
                flush=True,
            )
    path = Path(a.out)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
