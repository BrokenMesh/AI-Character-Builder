"""The naked figure as one connected surface: torso, arms with hands, legs with feet, neck and head share their edges."""

from __future__ import annotations

import numpy as np

from ..core.math3d import smoothstep, unit
from ..core.mesh import Mesh, fit_cage, subdivide
from .measures import ARM_ROWS, HEAD_ROWS, LEG_ROWS, TORSO_ROWS, Measures

COLUMNS = 12
THETA = np.arange(COLUMNS) * 2 * np.pi / COLUMNS
TORSO, ARM_L, ARM_R, LEG_L, LEG_R, HEAD, HAND_L, HAND_R, FOOT_L, FOOT_R = range(10)
DIGITS = ["Thumb", "Index", "Middle", "Ring"]


class Cage:
    """Collects points and faces while the figure is built."""

    def __init__(self):
        self.points, self.rows, self.faces, self.regions = [], [], [], []

    def add(self, point, axial=0.0, arm=-1.0, leg=-1.0, digit=None, along=0.0) -> int:
        self.points.append(np.asarray(point, float))
        weights = np.zeros(4)
        if digit is not None:
            weights[digit] = 1
        self.rows.append([axial, arm, leg, along, *weights])
        return len(self.points) - 1

    def face(self, region: int, *corners: int) -> None:
        self.faces.append(list(corners) + [-1] * (4 - len(corners)))
        self.regions.append(region)

    def bridge(self, region: int, first: list[int], second: list[int], outward: bool) -> None:
        for k in range(len(first)):
            n = (k + 1) % len(first)
            quad = [first[k], first[n], second[n], second[k]]
            self.face(region, *(quad if outward else quad[::-1]))

    def mesh(self) -> Mesh:
        rows = np.array(self.rows)
        attrs = {"axial": rows[:, 0], "arm": rows[:, 1], "leg": rows[:, 2], "along": rows[:, 3], "digits": rows[:, 4:8]}
        return Mesh(np.array(self.points), np.array(self.faces), attrs, {"region": np.array(self.regions)})


def build_skin(m: Measures, level: int) -> Mesh:
    """level 0 is the coarse cage (about 1200 triangles), 1 the normal game model, 2 a smooth one."""
    cage = Cage()
    torso = _torso(cage, m)
    for side in (1, -1):
        _arm(cage, m, torso, side)
        _leg(cage, m, torso, side)
    _head(cage, m, torso)

    coarse = cage.mesh()
    skin = coarse if level == 0 else subdivide(fit_cage(coarse), level)
    skin.verts = skin.verts + _torso_bumps(m, skin)
    _signed_distances(m, skin)
    return skin


def _torso(cage: Cage, m: Measures) -> list[list[int]]:
    rows = []
    for r, t in enumerate(TORSO_ROWS):
        points = m.torso_point(t, THETA, soft=False)
        rows.append([cage.add(p, axial=t) for p in points])

    axis, radius = m.arm_direction, float(m.arm_radius(np.array(0.02))) * 1.12
    up = np.array([-axis[1], axis[0], 0])
    chest = float(m.torso_section(TORSO_ROWS[4])["width"])
    for side in (1, -1):
        loop = _arm_loop(rows, side)
        for k, v in enumerate(loop):
            a = np.radians(k * 45)
            stretch = 1.0 if k not in (5, 6, 7) else 1.12
            p = m.shoulder - axis * radius * 0.25 + (np.sin(a) * up * stretch + np.cos(a) * np.array([0, 0, 1.22])) * radius
            if k in (5, 6, 7):
                p[0] = max(p[0], chest * (0.98 if k == 6 else 0.86))
            cage.points[v] = p * [side, 1, 1]
            cage.rows[v][1] = 0

    for r in range(len(rows) - 1):
        for j in range(COLUMNS):
            hole = r in (4, 5) and j in (2, 3, 8, 9)
            if not hole:
                n = (j + 1) % COLUMNS
                cage.face(TORSO, rows[r][j], rows[r][n], rows[r + 1][n], rows[r + 1][j])
    return rows


def _arm_loop(rows: list[list[int]], side: int) -> list[int]:
    """Border of the arm hole. Starts at the front and runs over the top to the back and below."""
    column = (lambda j: j) if side == 1 else (lambda j: (COLUMNS - j) % COLUMNS)
    order = [(5, 2), (6, 2), (6, 3), (6, 4), (5, 4), (4, 4), (4, 3), (4, 2)]
    return [rows[r][column(j)] for r, j in order]


def _arm(cage: Cage, m: Measures, torso: list[list[int]], side: int) -> None:
    region, hand_region = (ARM_L, HAND_L) if side == 1 else (ARM_R, HAND_R)
    axis = m.arm_direction
    up, front = np.array([-axis[1], axis[0], 0]), np.array([0, 0, 1.0])
    place = lambda p: p * [side, 1, 1]
    outward = side == -1

    previous = _arm_loop(torso, side)
    for i, t in enumerate(ARM_ROWS):
        center, radius = m.arm_center(t), float(m.arm_radius(t))
        twist = 22.5 * np.clip((t - 0.55) / 0.42, 0, 1)
        flat = np.interp(t, [0.7, 1], [1, 0.88])
        ring = []
        for k in range(8):
            a = np.radians(k * 45 - twist)
            ring.append(cage.add(place(center + (np.sin(a) * up * flat + np.cos(a) * front) * radius), axial=0.85, arm=t, along=t))
        cage.bridge(region, previous, ring, outward)
        previous = ring

    _hand(cage, m, previous, side, hand_region, axis, up, front, place, outward)


def _hand(cage, m, wrist, side, region, axis, up, front, place, outward) -> None:
    """Ring order after the wrist: 0 front below, 1 to 4 along the top from front to back, 5 to 7 back along the bottom."""
    size, origin = m.hand, m.arm_center(0.97)
    fingers = m.body["hands"] == "fingers"
    width, thick = size * 0.44, size * 0.20

    def point(along, across, height):
        return place(origin + axis * along * size + front * across * width + up * height * thick)

    top, bottom = [1, 2, 3, 4], [0, 7, 6, 5]
    across = np.array([1.0, 0.36, -0.36, -1.0])
    previous = wrist
    palm = [(0.15, 0.78, 0.90), (0.46, 1.02, 1.05), (0.66, 1.0, 0.95)]
    rings = []
    for step, (along, wide, high) in enumerate(palm):
        ring = [0] * 8
        for c in range(4):
            round_edge = 0.80 if c in (0, 3) else 1.0
            bow = -0.05 * across[c] ** 2
            ring[top[c]] = cage.add(point(along + bow, across[c] * wide, high * round_edge), axial=0.85, arm=1 + along * 0.4, along=1 + along * 0.4)
            ring[bottom[c]] = cage.add(point(along + bow, across[c] * wide, -high * round_edge), axial=0.85, arm=1 + along * 0.4, along=1 + along * 0.4)
        thumb_side = step == 1
        for k in range(8):
            n = (k + 1) % 8
            if thumb_side and k == 0:
                continue
            quad = [previous[k], previous[n], ring[n], ring[k]]
            cage.face(region, *(quad if outward else quad[::-1]))
        rings.append(ring)
        previous = ring

    base = [rings[0][0], rings[0][1], rings[1][1], rings[1][0]]
    direction = unit(front * 0.80 + axis * 0.62 - up * 0.20)
    middle = np.mean([cage.points[i] for i in base], 0)
    shape = [cage.points[i] - middle for i in base]
    for reach, scale in [(0.17, 1.12), (0.36, 1.08), (0.52, 0.72)]:
        offset = direction * reach * size + axis * reach ** 2 * 0.35 * size
        ring = [cage.add(middle + place(offset) + p * scale, axial=0.85, arm=1.2 + reach * 0.3, digit=0, along=1.2 + reach * 0.3) for p in shape]
        for k in range(4):
            n = (k + 1) % 4
            quad = [base[k], base[n], ring[n], ring[k]]
            cage.face(region, *(quad if outward else quad[::-1]))
        base = ring
    cage.face(region, *(base if outward else base[::-1]))

    lengths = [0.40, 0.48, 0.40]
    if fingers:
        for f in range(3):
            base = [previous[top[f]], previous[top[f + 1]], previous[bottom[f + 1]], previous[bottom[f]]]
            center = np.mean([cage.points[i] for i in base], 0)
            for step, share in enumerate([0.12, 0.55, 1.0]):
                scale = [0.92, 0.86, 0.60][step]
                spread = (1 - f) * 0.05 * share * size
                offset = axis * share * lengths[f] * size + front * spread - up * share * share * 0.07 * size
                ring = [cage.add(center + place(offset) + (cage.points[i] - center) * scale, axial=0.85, arm=1.3 + share * 0.2, digit=f + 1, along=1.3 + share * 0.2) for i in base]
                source = base if step == 0 else last_ring
                for k in range(4):
                    n = (k + 1) % 4
                    quad = [source[k], source[n], ring[n], ring[k]]
                    cage.face(region, *(quad if outward else quad[::-1]))
                last_ring = ring
            cage.face(region, *(last_ring if outward else last_ring[::-1]))
        return

    for along, wide, high in [(0.90, 0.86, 0.80), (1.06, 0.58, 0.50)]:
        ring = [0] * 8
        for c in range(4):
            round_edge = 0.80 if c in (0, 3) else 1.0
            bow = -0.10 * across[c] ** 2
            drop = -(along - 0.66) * 0.9
            for order, sign in ((top, 1), (bottom, -1)):
                ring[order[c]] = cage.add(point(along + bow, across[c] * wide, sign * high * round_edge + drop), axial=0.85, arm=1 + along * 0.4, digit=2, along=1 + along * 0.4)
        cage.bridge(region, previous, ring, outward)
        previous = ring
    for f in range(3):
        quad = [previous[top[f]], previous[top[f + 1]], previous[bottom[f + 1]], previous[bottom[f]]]
        cage.face(region, *(quad if outward else quad[::-1]))


def _leg(cage: Cage, m: Measures, torso: list[list[int]], side: int) -> None:
    region, foot_region = (LEG_L, FOOT_L) if side == 1 else (LEG_R, FOOT_R)
    outward = side == -1
    column = (lambda j: j) if side == 1 else (lambda j: (COLUMNS - j) % COLUMNS)

    if not hasattr(cage, "crotch"):
        cage.crotch = cage.add([0, m.crotch - 0.012 * m.unit, -0.004 * m.unit], axial=-0.02, leg=0)
    loop = [torso[0][column(j)] for j in range(7)] + [cage.crotch]
    for v in loop:
        cage.rows[v][2] = 0

    angles = np.radians([-45, 0, 45, 90, 135, 180, 225, 270])
    previous = loop
    for t in LEG_ROWS:
        center, radius = m.leg_center(t), float(m.leg_radius(t))
        tilt = np.interp(t, [0, 0.3], [0.10, 0]) * m.torso
        ring = []
        for k, a in enumerate(angles):
            deep = 1.06 if t < 0.8 else 1.0
            p = center + np.array([np.sin(a), 0, np.cos(a) * deep]) * radius
            p[1] += tilt * max(np.sin(a), 0)
            p[0] = max(p[0], 0.004 * m.unit)
            if t in LEG_ROWS[5:6]:
                p[2] -= 0.006 * m.unit
            ring.append(cage.add(p * [side, 1, 1], axial=-t, leg=t, along=t))
        cage.bridge(region, previous, ring, outward)
        previous = ring

    ankle, length = m.ankle, m.foot
    wide = length * 0.27 * m.body["foot_width"]
    outline = [(-0.62, 0.52), (0, 0.72), (0.70, 0.50), (0.92, 0.06), (0.66, -0.24), (0, -0.32), (-0.60, -0.22), (-0.78, 0.10)]
    ankle_radius = float(m.leg_radius(np.array(0.95)))
    for level, (height, spread, out) in enumerate([(0.72, 0.30, 0.55), (0.34, 0.86, 0.95), (0.02, 0.90, 0.92)]):
        ring = []
        for k, (x, z) in enumerate(outline):
            tight = np.array([np.sin(angles[k]) * ankle_radius, np.cos(angles[k]) * ankle_radius])
            full = np.array([x * wide, z * length])
            flat = tight * (1 - spread) + full * spread * out / max(spread, 0.9)
            ring.append(cage.add([(ankle[0] + flat[0]) * side, height * ankle[1], ankle[2] + flat[1]], axial=-1 - level * 0.05, leg=1 + 0.05 * level, along=1 + 0.15 * (level + 1)))
        cage.bridge(foot_region, previous, ring, outward)
        previous = ring
    for a, b, c, d in [(0, 1, 2, 7), (7, 2, 3, 6), (6, 3, 4, 5)]:
        quad = [previous[a], previous[b], previous[c], previous[d]]
        cage.face(foot_region, *(quad if outward else quad[::-1]))


def _head(cage: Cage, m: Measures, torso: list[list[int]]) -> None:
    neck = m.torso_section(np.array(1.0))
    jaw = m.head_section(np.array(0.10))
    balloon = m.head["neck_blend"]

    previous = torso[-1]
    top = m.head_y(0.10)
    for share, axial in ((0.62, 1.10),):
        y = m.neck_base + (m.chin - m.neck_base) * share
        ring = []
        for theta in THETA:
            sin, cos = np.sin(theta), np.cos(theta)
            depth = neck["front"] if cos > 0 else neck["back"]
            slim = 0.90
            p = np.array([neck["width"] * slim * sin, y + (0.16 * share * (top - m.neck_base)) * (1 - cos) / 2, neck["center"] + depth * slim * cos + 0.004 * m.unit * share])
            target = m.head_point(np.array(0.0), theta)
            p = p + (target - p) * [1, 0, 1] * balloon * share * 0.6
            ring.append(cage.add(p, axial=axial))
        cage.bridge(HEAD, previous, ring, True)
        previous = ring

    for h in HEAD_ROWS:
        points = m.head_point(h, THETA)
        ring = [cage.add(p, axial=1.2 + h) for p in points]
        cage.bridge(HEAD, previous, ring, True)
        previous = ring
    pole = cage.add([0, m.head_y(1.0), float(m.head_section(np.array(1.0))["center"])], axial=2.2)
    for k in range(COLUMNS):
        cage.face(HEAD, pole, previous[k], previous[(k + 1) % COLUMNS])


def _torso_bumps(m: Measures, skin: Mesh) -> np.ndarray:
    fade = smoothstep(1.0, 0.92, skin.attrs["axial"]) * smoothstep(-0.10, 0.02, skin.attrs["axial"]) * smoothstep(0.12, 0.0, np.maximum(skin.attrs["arm"], 0))
    return m.soft_shape(skin.verts) * fade[:, None]


def _signed_distances(m: Measures, skin: Mesh) -> None:
    """arm and leg continue with negative values on the torso, so cuts and weights can run smoothly over the joints."""
    x = np.abs(skin.verts[:, 0])
    on_torso = (skin.attrs["arm"] <= 0) & (skin.attrs["axial"] > -0.05)
    distance = np.linalg.norm(np.stack([x, skin.verts[:, 1], skin.verts[:, 2]], 1) - m.shoulder, axis=1)
    radius = float(m.arm_radius(np.array(0.02))) * 1.12
    skin.attrs["arm"] = np.where(on_torso, np.minimum(-(distance - radius) / m.arm_length, 0), skin.attrs["arm"])
    skin.attrs["arm"] = np.where(skin.attrs["axial"] <= -0.05, -1, skin.attrs["arm"])

    body = skin.attrs["axial"] >= 0
    skin.attrs["leg"] = np.where(body & (skin.attrs["leg"] <= 0), np.maximum(-skin.attrs["axial"] * m.torso / max(m.crotch, 1e-6), -1), skin.attrs["leg"])
