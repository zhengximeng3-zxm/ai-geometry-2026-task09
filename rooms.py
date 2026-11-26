"""Independent procedural rectangular rooms for evaluation. All lengths in metres."""

import numpy as np


def panel(length, height, thickness, opening):
    """A watertight slab with a rectangular opening; X/Y are local wall axes."""
    left, right, bottom, top = opening
    xs = sorted({-length / 2, left, right, length / 2})
    ys = sorted({0, bottom, top, height})
    cells = {
        (i, j)
        for i in range(len(xs) - 1)
        for j in range(len(ys) - 1)
        if not (
            left < (xs[i] + xs[i + 1]) / 2 < right
            and bottom < (ys[j] + ys[j + 1]) / 2 < top
        )
    }
    faces = []

    def quad(a, b, c, d):
        faces.extend([[a, b, c], [a, c, d]])

    for i, j in sorted(cells):
        xy = [
            (xs[i], ys[j]),
            (xs[i + 1], ys[j]),
            (xs[i + 1], ys[j + 1]),
            (xs[i], ys[j + 1]),
        ]
        front = [(x, y, thickness / 2) for x, y in xy]
        back = [(x, y, -thickness / 2) for x, y in xy]
        quad(*front)
        quad(*back[::-1])
        for edge, offset in enumerate([(0, -1), (1, 0), (0, 1), (-1, 0)]):
            if (i + offset[0], j + offset[1]) not in cells:
                nxt = (edge + 1) % 4
                quad(front[nxt], front[edge], back[edge], back[nxt])
    return np.array(faces, dtype=float)


def build_room(brick, furniture, width, depth, angle):
    h = 2.8
    th = 0.16
    door_width = 0.96
    door_h = 1.95
    side = width / 2 + th / 2
    rear = -(depth + th) / 2

    def rightwall(t):
        return t[:, :, [2, 1, 0]] + np.array([side, 0, 0])

    jamb_center = 0.22
    a = jamb_center - door_width / 2
    b = jamb_center + door_width / 2
    mid = -0.37
    wl = 1.12
    wh = 1.03
    wb = 1.02
    walls = [
        rightwall(panel(depth, h, th, (a, b, 0, door_h))),
        panel(width + 2 * th, h, th, (mid - wl / 2, mid + wl / 2, wb, wb + wh))
        + [0, 0, rear],
        brick([-side, h / 2, 0], [th, h, depth]),
    ]
    trim = [
        brick([side, door_h / 2, z], [th + 0.05, door_h, 0.045])
        for z in [a + 0.0225, b - 0.0225]
    ]
    trim.append(
        brick(
            [side, door_h - 0.023, jamb_center], [th + 0.05, 0.046, door_width - 0.09]
        )
    )
    length = door_width - 0.10
    radians = np.deg2rad(angle)
    tangent = np.array([-np.sin(radians), 0, np.cos(radians)])
    normal = np.array([np.cos(radians), 0, np.sin(radians)])
    hinge = np.array([width / 2 - 0.025, 0.02, a + 0.05])

    def place(t):
        return (
            hinge
            + t[:, :, 0, None] * normal
            + t[:, :, 1, None] * [0, 1, 0]
            + t[:, :, 2, None] * tangent
        )

    leaf = place(
        brick([0, (door_h - 0.09) / 2, length / 2], [0.04, door_h - 0.09, length])
    )
    handle = place(brick([-0.046, 0.97, length * 0.84], [0.08, 0.05, 0.10]))
    window = panel(wl, wh, 0.11, (-wl / 2 + 0.06, wl / 2 - 0.06, 0.06, wh - 0.06)) + [
        mid,
        wb,
        rear,
    ]
    glass = brick([mid, wb + wh / 2, rear], [wl - 0.12, wh - 0.12, 0.015])
    art = panel(0.81, 1.02, 0.065, (-0.35, 0.35, 0.07, 0.95))[:, :, [2, 1, 0]] + [
        -width / 2 + 0.033,
        0.93,
        0.51,
    ]
    inset = brick([-width / 2 + 0.035, 1.44, 0.51], [0.015, 0.88, 0.70])
    chair = furniture("pedestal-chair") + [0.35, 0, 0.68]
    return [
        brick([0, -0.05, 0], [width, 0.10, depth]),
        *walls,
        *trim,
        leaf,
        handle,
        window,
        glass,
        art,
        inset,
        chair,
    ]
