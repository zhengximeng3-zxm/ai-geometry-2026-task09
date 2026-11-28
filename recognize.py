"""Task 09. All decisions operate on a flat list of triangle coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np

from geometry import bounds, box, frame, read_package, shells, wall_hits


def gap(a, b):
    amin, amax = bounds(a)
    bmin, bmax = bounds(b)
    return np.linalg.norm(np.maximum(np.maximum(amin - bmax, bmin - amax), 0))


def split_chair(t):
    levels = np.unique(t[:, :, 1].round(4))
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    y = t[:, :, 1].mean(1)
    height = max(np.ptp(levels), 1e-7)
    choices = [v for v in levels if 0.22 < (v - levels.min()) / height < 0.8]
    if not choices:
        return {"body": np.arange(len(t))}
    seat = max(
        choices,
        key=lambda v: np.abs(
            cross[np.max(np.abs(t[:, :, 1] - v), axis=1) < height * 0.006, 1]
        ).sum(),
    )
    return {
        label: np.flatnonzero(mask)
        for label, mask in {
            "lower supports": y < seat - 0.09 * height,
            "seat region": np.abs(y - seat) <= 0.09 * height,
            "upper back region": y > seat + 0.09 * height,
        }.items()
        if mask.any()
    }


def identify(
    raw, encoder=None, adaptive_rules=False, compare_groups=True, geometry_split=False
):
    t, source, origin, rot = frame(raw)
    parts = shells(t)
    parts.sort(key=lambda ids: tuple(box(t[ids])[0].round(5)))
    c = np.array([box(t[s])[0] for s in parts])
    d = np.array([box(t[s])[1] for s in parts])
    floor = int(
        np.argmax(
            np.where(
                d[:, 1] < 0.15 * np.maximum(d[:, 0], d[:, 2]), d[:, 0] * d[:, 2], 0
            )
        )
    )
    span = min(d[floor, 0], d[floor, 2])
    ground = c[floor, 1] + d[floor, 1] / 2
    walls = [
        i
        for i, v in enumerate(d)
        if v[1] > 0.37 * span
        and max(v[0], v[2]) > 0.55 * span
        and min(v[0], v[2]) < 0.14 * span
    ]
    if not walls:
        raise ValueError("No enclosing wall candidates")
    h = np.median(d[walls, 1])
    objects = []
    used = set()

    def add(kind, roles, host=None, evidence=None):
        regions = []
        for i, role in roles:
            used.add(i)
            regions.append(
                {"id": f"R{i + 1:03}", "role": role, "faces": source[parts[i]].tolist()}
            )
        instance = {
            "id": f"I{len(objects) + 1:03}",
            "class": kind,
            "regions": regions,
            "host": host,
            "evidence": evidence or {},
        }
        objects.append(instance)
        return instance

    add("floor", [(floor, "slab")], "room-1")
    wall_ids = {i: add("wall", [(i, "wall body")], "room-1")["id"] for i in walls}
    wall_axis = {i: (0 if d[i, 0] < d[i, 2] else 2) for i in walls}

    def closest(i):
        return min(
            walls,
            key=lambda w: (
                gap(t[parts[i]], t[parts[w]])
                + 0.001 * abs(c[i, wall_axis[w]] - c[w, wall_axis[w]])
            ),
        )

    def hits(i, w):
        a = wall_axis[w]
        across = 2 - a
        points = np.repeat(c[i, None], 25, axis=0)
        u, v = np.meshgrid(np.linspace(-0.32, 0.32, 5), np.linspace(-0.32, 0.32, 5))
        points[:, across] += u.ravel() * d[i, across]
        points[:, 1] += v.ravel() * d[i, 1]
        radius = d[w, a] + 0.08 * span
        points[:, a] = c[w, a] - radius
        return sum(wall_hits(t[parts[w]], points, np.eye(3)[a], 2 * radius))

    remaining = lambda: [i for i in range(len(parts)) if i not in used]
    doors = [
        i
        for i in remaining()
        if d[i, 1] > 0.47 * h
        and max(d[i, 0], d[i, 2]) > 0.12 * span
        and c[i, 1] - d[i, 1] / 2 < ground + 0.09 * h
    ]
    for i in doors:
        if i in used:
            continue
        w = closest(i)
        roles = [(i, "door leaf")]
        for j in remaining():
            if i == j:
                continue
            dist = gap(t[parts[i]], t[parts[j]])
            a = wall_axis[w]
            narrow = min(d[j, 1], d[j, 2 - a]) < 0.055 * h
            if (
                narrow
                and max(d[j]) > 0.22 * h
                and abs(c[j, a] - c[w, a]) < 0.07 * span
                and dist < 0.32 * span
            ):
                roles.append((j, "frame jamb" if d[j, 1] > 0.22 * h else "frame head"))
            elif max(d[j]) < 0.14 * h and dist < 0.04 * span:
                roles.append((j, "door hardware"))
        evidence = {
            "nearest_wall_gap_m": round(float(gap(t[parts[i]], t[parts[w]])), 5)
        }
        if encoder:
            evidence["leaf_scores"] = encoder.score(t[parts[i]])
        add("door", roles, wall_ids[w], evidence)
    for i in sorted(remaining(), key=lambda j: -np.prod(np.maximum(d[j], 1e-6))):
        if i in used:
            continue
        w = closest(i)
        a = wall_axis[w]
        horizontal = 2 - a
        if (
            c[i, 1] - d[i, 1] / 2 < ground + 0.07 * h
            or d[i, a] > 0.13 * span
            or abs(c[i, a] - c[w, a]) > 0.13 * span
        ):
            continue
        if min(d[i, 1], d[i, horizontal]) < 0.12 * h:
            continue
        n = hits(i, w)
        kind = "window" if n <= 2 else "picture frame" if n >= 23 else "unknown"
        roles = [(i, "outer frame")]
        for j in remaining():
            if (
                i != j
                and np.linalg.norm(c[i] - c[j]) < 0.12 * max(d[i])
                and np.all(d[j] <= d[i] + 0.01 * span)
            ):
                roles.append((j, "pane" if kind == "window" else "inset panel"))
        evidence = {
            "wall_hits": n,
            "rays": 25,
            "reason": "partial wall coverage"
            if kind == "unknown"
            else "wall-only transverse ray grid",
        }
        if encoder:
            evidence["frame_scores"] = encoder.score(t[parts[i]])
        add(kind, roles, wall_ids[w], evidence)
    from grouping import partitions

    score_cache = {}

    def group_score(key):
        if key not in score_cache:
            score_cache[key] = encoder.score(t[np.concatenate([parts[i] for i in key])])
        return score_cache[key]

    groups = partitions(
        t,
        parts,
        remaining(),
        span,
        ground,
        h,
        encoder if compare_groups else None,
        group_score,
        geometry_split,
    )
    for group, trials in groups:
        ids = np.concatenate([parts[i] for i in group])
        geom = t[ids]
        center, size = box(geom)
        supported = abs(center[1] - size[1] / 2 - ground) < 0.04 * h
        floor_lo, floor_hi = bounds(t[parts[floor]])
        g_lo, g_hi = bounds(geom)
        inside = bool(
            np.all(g_lo[[0, 2]] >= floor_lo[[0, 2]] - 0.002 * span)
            and np.all(g_hi[[0, 2]] <= floor_hi[[0, 2]] + 0.002 * span)
        )
        if encoder:
            scores = group_score(tuple(group))
            ranking = sorted(scores, key=scores.get, reverse=True)
            chair = (
                supported
                and inside
                and ranking[0] == "chair"
                and scores["chair"] - scores[ranking[1]] > 0.004
            )
            evidence = {
                "cosine_scores": scores,
                "top": ranking[:3],
                "floor_supported": bool(supported),
            }
        else:
            # Traditional chair heuristic: seat-like horizontal patch plus elevated back.
            sub = split_chair(geom)
            chair = (
                supported
                and inside
                and 0.13 * h < size[1] < 0.52 * h
                and "upper back region" in sub
                and "lower supports" in sub
            )
            if adaptive_rules:
                supports = sub.get("lower supports", [])
                count = len(shells(geom[supports])) if len(supports) else 0
                chair = (
                    supported
                    and inside
                    and 3 <= count <= 5
                    and "upper back region" in sub
                )
            evidence = {
                "floor_supported": bool(supported),
                "rule": "seat/support/back height bands",
            }
        kind = "chair" if chair else "unknown"
        if not chair:
            evidence["reason"] = "insufficient evidence for a requested object class"
        if trials:
            evidence["partition_trials"] = trials
        evidence["inside_floor"] = inside
        instance = add(
            kind, [(i, "body") for i in group], "room-1" if inside else None, evidence
        )
        if chair:
            subparts = split_chair(geom)
            supports = subparts.pop("lower supports", [])
            if len(supports):
                fragments = shells(geom[supports])
                fragments.sort(key=lambda v: tuple(box(geom[supports[v]])[0].round(5)))
                for n, fragment in enumerate(fragments, 1):
                    subparts[f"support {n}"] = supports[fragment]
            instance["part_regions"] = {
                name: source[ids[k]].tolist() for name, k in subparts.items()
            }
    return {
        "room": "room-1",
        "unit": "m",
        "height_axis": "Y",
        "scene_faces": len(t),
        "objects": objects,
        "room_frame_origin": origin.tolist(),
        "room_frame_basis": rot.tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--weights", default="local")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    if args.input.endswith(".npz"):
        raw = np.load(args.input, allow_pickle=False)["triangles"]
    else:
        raw = np.concatenate(read_package(args.input))
    encoder = None
    if not args.baseline:
        from encoder import Encoder

        encoder = Encoder(args.weights)
    result = identify(raw, encoder)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    from viewer import write_view

    write_view(raw, result, out)
    print([(o["class"], len(o["regions"]), o["host"]) for o in result["objects"]])


if __name__ == "__main__":
    main()
