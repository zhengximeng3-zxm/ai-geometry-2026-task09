"""Metamorphic input audit. Labels and file groupings change, world triangles do not."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from encoder import Encoder
from geometry import read_package
from recognize import identify


def encode(folder, triangles, order, split=False, metadata=False, nested=False):
    data = triangles[order].astype("<f4")
    (folder / "xyz.bin").write_bytes(data.tobytes())
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "buffers": [{"uri": "xyz.bin", "byteLength": data.nbytes}],
        "bufferViews": [{"buffer": 0, "byteLength": data.nbytes}],
        "accessors": [],
        "meshes": [],
        "nodes": [],
    }
    if metadata:
        doc["materials"] = [
            {
                "name": "IfcDoor_fake",
                "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 1, 1]},
            }
        ]
    chunks = np.array_split(np.arange(len(order)), 7 if split else 1)
    for i, chunk in enumerate(chunks):
        points = data[chunk].reshape(-1, 3)
        doc["accessors"].append(
            {
                "bufferView": 0,
                "byteOffset": int(chunk[0]) * 36,
                "componentType": 5126,
                "count": len(points),
                "type": "VEC3",
                "min": points.min(0).tolist(),
                "max": points.max(0).tolist(),
            }
        )
        prim = {"attributes": {"POSITION": i}}
        node = {"mesh": i}
        if metadata:
            prim["material"] = 0
            node.update(
                name="Chair" if i % 2 else "Wall",
                extras={"category": "Window", "class": "Floor", "host": "FakeWall"},
            )
        doc["meshes"].append({"primitives": [prim]})
        doc["nodes"].append(node)
    roots = list(range(len(chunks)))
    if nested:
        parents = []
        for children, offset, label in [
            (roots[:3], [8, -4, 2], "Door"),
            (roots[3:], [-6, 3, 1], "Wall"),
        ]:
            for child in children:
                doc["nodes"][child]["translation"] = [-v for v in offset]
            parents.append(len(doc["nodes"]))
            doc["nodes"].append(
                {
                    "children": children,
                    "translation": offset,
                    "name": label,
                    "extras": {"class": label},
                }
            )
        roots = parents
    doc["scenes"] = [{"nodes": roots}]
    path = folder / "audit.gltf"
    path.write_text(json.dumps(doc))
    return path


def signatures(result, order):
    def faces(ix):
        return tuple(sorted(order[ix].tolist()))

    def key(o):
        return (
            o["class"],
            tuple(sorted((r["role"], faces(r["faces"])) for r in o["regions"])),
        )

    keys = {o["id"]: key(o) for o in result["objects"]}
    return sorted(
        (
            key(o),
            keys.get(o["host"], o["host"]),
            sorted((k, faces(v)) for k, v in o.get("part_regions", {}).items()),
        )
        for o in result["objects"]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    a = p.parse_args()
    raw = np.concatenate(read_package(a.input))
    order = np.arange(len(raw))
    model = Encoder("local")
    ref = signatures(identify(raw, model), order)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, split, metadata, nested, shuffle in [
            ("merged-neutral", False, False, False, False),
            ("misleading-metadata", False, True, False, False),
            ("random-regroup-hierarchy", True, True, True, True),
        ]:
            perm = np.random.default_rng(701).permutation(order) if shuffle else order
            path = encode(Path(tmp), raw, perm, split, metadata, nested)
            actual = np.concatenate(read_package(path))
            unchanged = bool(np.array_equal(actual, raw[perm]))
            same = signatures(identify(actual, model), perm) == ref
            rows.append(
                {
                    "case": name,
                    "same_world_triangles": unchanged,
                    "same_classes_regions_parts_hosts": same,
                }
            )
    print(rows)
    Path("results/geometry-only.json").write_text(json.dumps(rows, indent=2))
    assert all(
        r["same_world_triangles"] and r["same_classes_regions_parts_hosts"]
        for r in rows
    )


if __name__ == "__main__":
    main()
