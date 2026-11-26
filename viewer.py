"""Export exact (unmoved) triangle coordinates to a GLB and an offline viewer."""

import json
import struct
from pathlib import Path

import numpy as np

COLORS = {
    "floor": "#a3afb5",
    "wall": "#c3d1d7",
    "door": "#c67f50",
    "chair": "#287c76",
    "window": "#367eac",
    "picture frame": "#ae5982",
    "unknown": "#d6a53d",
}


def write_view(raw, result, out):
    out = Path(out)
    bins = bytearray()
    meshes = []
    views = []
    accessors = []
    materials = []
    nodes = []
    data = []
    for o in result["objects"]:
        ids = np.concatenate([r["faces"] for r in o["regions"]])
        tris = raw[ids]
        data.append(
            {"object": o, "tris": tris.round(6).tolist(), "color": COLORS[o["class"]]}
        )
        col = bytes.fromhex(COLORS[o["class"]][1:])
        mi = len(materials)
        materials.append(
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": [v / 255 for v in col] + [1],
                    "metallicFactor": 0,
                },
                "doubleSided": True,
            }
        )
        primitives = []
        for region in o["regions"]:
            pts = raw[region["faces"]].reshape(-1, 3).astype("<f4")
            vi = len(views)
            views.append(
                {
                    "buffer": 0,
                    "byteOffset": len(bins),
                    "byteLength": pts.nbytes,
                    "target": 34962,
                }
            )
            bins.extend(pts.tobytes())
            ai = len(accessors)
            accessors.append(
                {
                    "bufferView": vi,
                    "componentType": 5126,
                    "count": len(pts),
                    "type": "VEC3",
                    "min": pts.min(0).tolist(),
                    "max": pts.max(0).tolist(),
                }
            )
            primitives.append(
                {
                    "attributes": {"POSITION": ai},
                    "material": mi,
                    "extras": {"region": region["id"], "role": region["role"]},
                }
            )
        nodes.append(
            {
                "mesh": len(meshes),
                "name": o["id"] + " " + o["class"],
                "extras": {"host": o["host"]},
            }
        )
        meshes.append({"primitives": primitives})
    g = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(bins)}],
    }
    buf = json.dumps(g, separators=(",", ":")).encode()
    buf += b" " * (-len(buf) % 4)
    blob = (
        struct.pack("<4sII", b"glTF", 2, 28 + len(buf) + len(bins))
        + struct.pack("<I4s", len(buf), b"JSON")
        + buf
        + struct.pack("<I4s", len(bins), b"BIN\x00")
        + bins
    )
    (out / "room-labeled.glb").write_bytes(blob)
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    (out / "room.html").write_text(
        page.replace("__DATA__", json.dumps(data, separators=(",", ":"))),
        encoding="utf8",
    )
