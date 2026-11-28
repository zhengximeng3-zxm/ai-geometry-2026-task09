"""Hold partitions fixed for classification and compare boundaries without labels."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from encoder import Encoder
from evaluate import INSTANCES, REFERENCE, assess, fixtures, furniture
from geometry import read_package
from recognize import identify


def face_groups(result, instances):
    groups = {}
    for obj in result["objects"]:
        faces = frozenset(face for region in obj["regions"] for face in region["faces"])
        if any(instances[face] >= 7 for face in faces):
            groups[faces] = obj["class"]
    return groups


def true_groups(truth, instances):
    return {
        frozenset(np.flatnonzero(instances == item)): truth[instances == item][0]
        for item in np.unique(instances)
        if item >= 7
    }


def diagnostic_cases(package):
    room = read_package(package)[4:]
    for chair_name, chair in (
        ("official", room[-1]),
        ("pedestal", furniture("pedestal-chair") + [6.7, 0, 0.4]),
    ):
        low = chair.min(axis=(0, 1))
        high = chair.max(axis=(0, 1))
        for other in ("shelf", "nightstand", "table"):
            neighbor = furniture(other)
            neighbor_low = neighbor.min(axis=(0, 1))
            neighbor_high = neighbor.max(axis=(0, 1))
            z = ((low + high - neighbor_low - neighbor_high) / 2)[2]
            for gap in (0.02, 0.06):
                translation = [
                    high[0] + gap - neighbor_low[0],
                    low[1] - neighbor_low[1],
                    z,
                ]
                yield (
                    f"{chair_name}-{other}-{gap:g}m",
                    room[:-1] + [chair, neighbor + translation],
                    REFERENCE + ["unknown"],
                    INSTANCES + [8],
                )

    for axis, factor in ((0, 1.6), (1, 0.8), (1, 1.25), (2, 1.6)):
        scale = np.ones(3)
        scale[axis] = factor
        yield (
            f"scale-{'xyz'[axis]}-{factor:g}",
            [mesh * scale for mesh in room],
            REFERENCE,
            INSTANCES,
        )

    rng = np.random.default_rng(3409)
    for index, name in ((0, "floor"), (2, "window-wall"), (len(room) - 1, "chair")):
        parts = list(room)
        keep = np.ones(len(parts[index]), dtype=bool)
        keep[rng.choice(len(keep), max(1, round(0.05 * len(keep))), replace=False)] = (
            False
        )
        parts[index] = parts[index][keep]
        yield f"drop-faces-{name}", parts, REFERENCE, INSTANCES

    raw = np.concatenate(room)
    vertices, inverse = np.unique(raw.reshape(-1, 3), axis=0, return_inverse=True)
    offsets = rng.uniform(-1, 1, vertices.shape)
    for meters in (0.001, 0.005):
        distorted = (vertices + meters * offsets)[inverse].reshape(raw.shape)
        parts = np.split(distorted, np.cumsum(list(map(len, room)))[:-1])
        yield f"vertex-noise-±{meters * 1000:g}mm", parts, REFERENCE, INSTANCES


def run_suite(package, weights):
    model = Encoder(weights)
    classification = []
    for name, raw, truth, instances in fixtures(package):
        expected = true_groups(truth, instances)
        candidates = None
        for name_of_method, encoder, adaptive in (
            ("rules", None, False),
            ("adaptive-rules", None, True),
            ("openshape-fixed-partition", model, False),
        ):
            start = perf_counter()
            result = identify(
                raw, encoder, adaptive_rules=adaptive, compare_groups=False
            )
            seconds = perf_counter() - start
            predicted = face_groups(result, instances)
            if candidates is None:
                candidates = predicted.keys()
            if predicted.keys() != candidates:
                raise RuntimeError(
                    f"{name}: methods received different furniture partitions"
                )
            if predicted.keys() != expected.keys():
                raise RuntimeError(f"{name}: expected one intact furniture candidate")
            classification.append(
                {
                    "scene": name,
                    "method": name_of_method,
                    "expected": next(iter(expected.values())),
                    "predicted": next(iter(predicted.values())),
                    "faces": len(next(iter(expected))),
                    "seconds": round(seconds, 6),
                    **assess(raw, truth, instances, result),
                }
            )

    diagnostics = []
    for name, parts, labels, ids in diagnostic_cases(package):
        raw = np.concatenate(parts)
        counts = list(map(len, parts))
        truth = np.repeat(labels, counts)
        instances = np.repeat(ids, counts)
        expected = true_groups(truth, instances)
        kind = (
            "mixed-neighbors"
            if len(parts) > len(REFERENCE)
            else "geometry-perturbation"
        )
        for mode in ("legacy", "geometry-partition", "hybrid"):
            start = perf_counter()
            row = {"scene": name, "method": mode, "family": kind}
            try:
                result = identify(
                    raw,
                    model,
                    compare_groups=mode != "legacy",
                    geometry_split=mode == "geometry-partition",
                )
            except ValueError as error:
                row["error"] = str(error)
            else:
                predicted = face_groups(result, instances)
                row["furniture_boundaries_exact"] = predicted.keys() == expected.keys()
                row["furniture_labels_and_boundaries_exact"] = predicted == expected
                row.update(assess(raw, truth, instances, result))
                if kind == "mixed-neighbors":
                    outputs = []
                    comparisons = []
                    for obj in result["objects"]:
                        faces = [
                            face
                            for region in obj["regions"]
                            for face in region["faces"]
                        ]
                        matched, counts = np.unique(
                            instances[faces], return_counts=True
                        )
                        if matched[-1] < 7:
                            continue
                        evidence = obj["evidence"]
                        outputs.append(
                            {
                                "class": obj["class"],
                                "faces_by_reference_instance": dict(
                                    zip(map(int, matched), map(int, counts))
                                ),
                                "top_shape_classes": evidence.get("top", []),
                            }
                        )
                        trials = evidence.get("partition_trials")
                        if trials and trials not in comparisons:
                            comparisons.append(trials)
                    row["furniture_predictions"] = outputs
                    row["partition_comparisons"] = comparisons
            row["seconds"] = round(perf_counter() - start, 6)
            diagnostics.append(row)
    return {
        "fixed_partition_classification": classification,
        "exploratory_diagnostics": diagnostics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--weights", default="local")
    parser.add_argument(
        "--out", type=Path, default=Path("results/audit-experiments.json")
    )
    args = parser.parse_args()
    results = run_suite(args.input, args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, rows in results.items():
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
