"""Read indexed triangles; infer connected shells without object/semantic metadata."""

import json
import struct
import zipfile
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError


def read_package(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            member = next(k for k in archive.namelist() if k.endswith(".gltf"))
            scene = json.loads(archive.read(member))
            data = archive.read(
                (Path(member).parent / scene["buffers"][0]["uri"]).as_posix()
            )
    elif path.suffix.lower() == ".glb":
        blob = path.read_bytes()
        magic, version, size = struct.unpack_from("<4sII", blob)
        if (magic, version, size) != (b"glTF", 2, len(blob)):
            raise ValueError("Invalid GLB 2.0 header")
        n, kind = struct.unpack_from("<I4s", blob, 12)
        if kind != b"JSON":
            raise ValueError("Missing GLB JSON")
        scene = json.loads(blob[20 : 20 + n])
        length, kind = struct.unpack_from("<I4s", blob, 20 + n)
        if kind != b"BIN\x00":
            raise ValueError("Missing GLB binary data")
        data = blob[28 + n : 28 + n + length]
    elif path.suffix.lower() == ".gltf":
        scene = json.loads(path.read_text(encoding="utf8"))
        data = (path.parent / scene["buffers"][0]["uri"]).read_bytes()
    else:
        raise ValueError("Expected official ZIP, glTF, GLB or anonymous triangle NPZ")
    if len(scene["buffers"]) != 1:
        raise ValueError("Expected a single geometry buffer")

    def accessor(i):
        a = scene["accessors"][i]
        view = scene["bufferViews"][a["bufferView"]]
        dtype = np.dtype(
            {5123: "<u2", 5125: "<u4", 5126: "<f4", 5121: "u1"}[a["componentType"]]
        )
        width = {"VEC3": 3, "SCALAR": 1}[a["type"]]
        return np.ndarray(
            (a["count"], width),
            dtype,
            data,
            view.get("byteOffset", 0) + a.get("byteOffset", 0),
            strides=(view.get("byteStride", width * dtype.itemsize), dtype.itemsize),
        )

    from scipy.spatial.transform import Rotation

    triangles = []

    def visit(i, parent):
        n = scene["nodes"][i]
        mat = np.eye(4)
        if "matrix" in n:
            mat = np.array(n["matrix"]).reshape(4, 4).T
        else:
            mat[:3, :3] = Rotation.from_quat(
                n.get("rotation", [0, 0, 0, 1])
            ).as_matrix() @ np.diag(n.get("scale", [1, 1, 1]))
            mat[:3, 3] = n.get("translation", [0, 0, 0])
        world = parent @ mat
        if "mesh" in n:
            for p in scene["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    raise ValueError("Expected triangular geometry")
                xyz = (
                    accessor(p["attributes"]["POSITION"]) @ world[:3, :3].T
                    + world[:3, 3]
                )
                indices = (
                    accessor(p["indices"]).reshape(-1, 3)
                    if "indices" in p
                    else np.arange(len(xyz)).reshape(-1, 3)
                )
                triangles.append(xyz[indices])
        for child in n.get("children", []):
            visit(child, world)

    for root in scene["scenes"][scene.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4))
    return triangles


def shells(tris):
    # Shared edges with exactly two incident faces. Non-manifold junctions
    # between touching solids do not join otherwise independent shells.
    _, idx = np.unique(tris.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    faces = idx.reshape(-1, 3)
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, inv, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    starts = np.cumsum(counts) - counts
    first = starts[counts == 2]
    row, col = order[first] // 3, order[first + 1] // 3
    graph = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(tris), len(tris)))
    total, lab = connected_components(graph, directed=False)
    return [np.flatnonzero(lab == i) for i in range(total)]


def bounds(tris):
    points = tris.reshape(-1, 3)
    return points.min(0), points.max(0)


def box(tris):
    lo, hi = bounds(tris)
    return (hi + lo) / 2, hi - lo


def frame(tris):
    parts = shells(tris)
    floors = []
    for ids in parts:
        pts = tris[ids].reshape(-1, 3)
        if len(ids) < 4:
            continue
        span = np.ptp(pts, axis=0)
        if span[1] < 0.15 * max(span[0], span[2]) and min(span[0], span[2]) > 0:
            try:
                area = ConvexHull(pts[:, [0, 2]]).volume
            except QhullError:
                area = 0.0  # Collinear horizontal projection.
            floors.append((area, ids))
    if not floors:
        raise ValueError("No horizontal floor candidate")
    floor = tris[max(floors, key=lambda it: it[0])[1]]
    pts = floor.reshape(-1, 3)[:, [0, 2]]
    pts = np.unique(pts, axis=0)
    hull = pts[ConvexHull(pts).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis = axis / np.linalg.norm(axis)
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    rot = np.array([[axis[0], 0, -axis[1]], [0, 1, 0], [axis[1], 0, axis[0]]])
    origin = box(floor)[0]
    rel = (tris - origin) @ rot
    floor_local = (floor - origin) @ rot
    lo, hi = bounds(floor_local)
    pad = 0.07 * max(hi - lo)
    centers = rel.mean(1)
    mask = np.all(
        (centers[:, [0, 2]] >= lo[[0, 2]] - pad)
        & (centers[:, [0, 2]] <= hi[[0, 2]] + pad),
        axis=1,
    )
    return rel[mask], np.flatnonzero(mask), origin, rot


def wall_hits(tris, origins, direction, maximum):
    a = tris[:, 0]
    e = tris[:, 1] - a
    f = tris[:, 2] - a
    h = np.cross(direction, f)
    det = (e * h).sum(1)
    valid = np.abs(det) > 1e-10
    den = np.where(valid, det, 1)
    hits = []
    for o in origins:
        s = o - a
        u = (s * h).sum(1) / den
        q = np.cross(s, e)
        v = (q * direction).sum(1) / den
        t = (f * q).sum(1) / den
        hits.append(
            bool(
                np.any(
                    valid
                    & (u >= 0)
                    & (v >= 0)
                    & (u + v <= 1)
                    & (t >= 0)
                    & (t <= maximum)
                )
            )
        )
    return hits
