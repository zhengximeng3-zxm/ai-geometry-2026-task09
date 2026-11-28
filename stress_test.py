"""Freeze the submitted recognizer and probe one geometric change at a time."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument(
        "--package", type=Path, default=Path.home() / "Downloads/AI-Geometry-Models.zip"
    )
    args = p.parse_args()
    sys.path.insert(0, str(args.repo))
    from encoder import Encoder
    from evaluate import INSTANCES, REFERENCE, assess, brick, furniture
    from geometry import read_package
    from recognize import identify
    from rooms import build_room

    model = Encoder(args.repo / "local")
    src = read_package(args.package)[4:]

    def cases():
        for angle in [15, 45, 90, 160]:
            m = [x.copy() for x in src]
            c = (m[-1].min((0, 1)) + m[-1].max((0, 1))) / 2
            m[-1] = (m[-1] - c) @ Rotation.from_euler(
                "y", angle, degrees=True
            ).as_matrix().T + c
            yield f"chair-yaw-{angle}", m, REFERENCE, INSTANCES
        for angle in [0, 10, 45, 80, 90]:
            yield (
                f"door-angle-{angle}",
                build_room(brick, furniture, 4.8, 4, angle),
                REFERENCE,
                INSTANCES,
            )
        for gap in [0.25, 0.08, 0.05, 0.04, 0.02]:
            m = [x.copy() for x in src]
            width = np.ptp(m[-1][:, :, 0])
            m.append(m[-1] + [width + gap, 0, 0])
            yield f"two-chairs-gap-{gap}", m, REFERENCE + ["chair"], INSTANCES + [8]
        # Physical air gaps are harder than a file-level split with coincident vertices.
        for gap in [0, 0.02, 0.04, 0.06, 0.08, 0.12]:
            m = [x.copy() for x in src]
            chair = furniture("pedestal-chair")
            chair[-12:, :, 1] += gap
            chair += [6.7, 0, 0.4]
            m[-1] = chair
            yield f"detached-back-{gap}", m, REFERENCE, INSTANCES
        for gap in [0.02, 0.04, 0.08]:
            m = [x.copy() for x in src]
            chair = furniture("slat-chair") + [6.3, 0, 0.4]
            m[-1] = chair
            m.append(chair + [np.ptp(chair[:, :, 0]) + gap, 0, 0])
            yield f"two-fragmented-{gap}", m, REFERENCE + ["chair"], INSTANCES + [8]
        # Grounded modular chair: upholstered seat and independent back panel.
        # Both modules have horizontal faces at intermediate heights.
        for gap in [0.02, 0.06]:
            seat = np.concatenate(
                [
                    brick([0, 0.18, 0], [0.37, 0.36, 0.36]),
                    brick([0, 0.415, 0], [0.5, 0.11, 0.46]),
                ]
            )
            z = -0.23 - gap - 0.035
            back = np.concatenate(
                [
                    brick([0, 0.24, z], [0.32, 0.48, 0.065]),
                    brick([0, 0.69, z], [0.49, 0.42, 0.07]),
                ]
            )
            m = list(src)
            m[-1] = np.concatenate([seat, back]) + [6.3, 0, 0.4]
            yield f"grounded-back-{gap}", m, REFERENCE, INSTANCES
        for w, d in [(6, 5), (8, 7), (9, 8)]:
            yield (
                f"room-{w}x{d}",
                build_room(brick, furniture, w, d, 50),
                REFERENCE,
                INSTANCES,
            )
        m = src + [brick([7.8, 0.90, 0.8], [0.7, 1.8, 0.42])]
        yield "freestanding-tall-cabinet", m, REFERENCE + ["unknown"], INSTANCES + [8]
        for angle in [5, 15, 90]:
            r = Rotation.from_euler("x", angle, degrees=True).as_matrix()
            yield f"world-roll-{angle}", [a @ r.T for a in src], REFERENCE, INSTANCES

    import time

    from viewer import write_view

    rows = []
    for name, parts, labels, ids in cases():
        raw = np.concatenate(parts)
        truth = np.repeat(labels, [len(x) for x in parts])
        inst = np.repeat(ids, [len(x) for x in parts])
        order = np.random.default_rng(1129).permutation(len(raw))
        raw, truth, inst = raw[order], truth[order], inst[order]
        for mode, enc in [
            ("legacy", model),
            ("geometry-partition", model),
            ("hybrid", model),
        ]:
            row = {"case": name, "method": mode, "expected": len(set(ids))}
            try:
                start = time.perf_counter()
                r = identify(
                    raw,
                    enc,
                    compare_groups=mode != "legacy",
                    geometry_split=mode == "geometry-partition",
                )
                seconds = time.perf_counter() - start
                if mode == "hybrid" and name == "two-chairs-gap-0.02":
                    out = Path("results/crowded")
                    out.mkdir(exist_ok=True, parents=True)
                    write_view(raw, r, out)
                row["seconds"] = round(seconds, 4)
                row.update(assess(raw, truth, inst, r))
                # Exact face-set match detects swallowed legs even when IoU still exceeds .5.
                truthsets = {
                    frozenset(np.flatnonzero(inst == j))
                    for j in set(inst[truth == "chair"])
                }
                predsets = {
                    frozenset(i for reg in obj["regions"] for i in reg["faces"])
                    for obj in r["objects"]
                    if obj["class"] == "chair"
                }
                row["chair_partition_exact"] = truthsets == predsets
                row["trials"] = [
                    o["evidence"]["partition_trials"]
                    for o in r["objects"]
                    if "partition_trials" in o["evidence"]
                ]
                row["outputs"] = [o["class"] for o in r["objects"]]
                if len(parts) > 14:
                    row["last_object_assigned"] = sorted(
                        {
                            o["class"]
                            for o in r["objects"]
                            for reg in o["regions"]
                            if np.any(inst[reg["faces"]] == 8)
                        }
                    )
            except (ValueError, IndexError) as e:
                row["error"] = str(e)
            rows.append(row)
            print(
                name,
                mode,
                row.get("correct_instances"),
                row.get("predicted_instances"),
                row.get("host_walls_correct"),
                row.get("last_object_assigned", row.get("error", "")),
            )
    (Path(__file__).resolve().parent / "results" / "stress-results.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
