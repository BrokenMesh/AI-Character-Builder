"""Shoes are built around the foot of the figure, from sneakers to rubber boots."""

from __future__ import annotations

import numpy as np

from ..core.math3d import smoothstep, unit
from ..core.mesh import Mesh, merge, mirror, subdivide, tube
from ..core.registry import choice, color, flag, items, number, tool
from . import details
from .dresser import DETAIL, INSIDE, MAIN, METAL, SOLE, TRIM, Dresser, Piece

SIDES = 12


@tool(
    "clothes", "shoes",
    color=color("white", "upper"), sole_color=color("cream", "sole"), trim_color=color(None, "toe cap, heel and border"), detail_color=color("white", "laces"), lining=color(None, "inside"),
    height=number(0.25, 0, 1, "0 low shoe, 0.35 ankle boot, 0.7 boot, 1 up to the knee"),
    size=number(1.15, 0.9, 1.8, "size around the foot, 1.4 and more looks very cartoony"),
    toe=number(0.5, 0, 1, "0 pointed, 0.5 round, 1 broad and bulky"),
    sole=number(0.35, 0, 1.5, "thickness of the sole"),
    heel=number(0.0, 0, 1, "raised heel"),
    shaft=number(0.35, 0, 1.5, "width of the shaft"),
    laces=number(0, 0, 6, "rows of laces"),
    cap=flag(False, "separate toe cap in trim_color"),
    cuff=flag(False, "thick border on top in trim_color"),
    over=flag(False, "trousers are tucked into the boots"),
    open=choice("none", ["none", "slipper", "sandal"], "open shoes"),
    paint=items("list of patterns, see `describe paint`"),
)
def shoes(d: Dresser, s: dict, name: str) -> Piece:
    """Sneakers, boots, loafers, sandals."""
    left = _shoe(d, s)
    right = mirror(left)
    names = d.rig.names
    swap = [names.index(n.replace("Left", "Right") if n.startswith("Left") else n.replace("Right", "Left")) for n in names]
    right.attrs["w"] = right.attrs["w"][:, swap]
    piece = Piece(name, merge([left, right]), "shoe", {k: s[k] for k in ("color", "sole_color", "trim_color", "detail_color", "lining") if s[k]}, s["paint"])
    piece.look = {"shoe": True}
    if s["height"] > 0.1:
        _reserve(d, s)
    d.pieces.append(piece)
    if s["open"] == "none":
        leg = d.skin.attrs["leg"]
        d.covered = np.where(leg > 0.985, 1.0, d.covered)
    return piece


def _reserve(d: Dresser, s: dict) -> None:
    """Trousers that are put on later go over the shaft."""
    leg = d.skin.attrs["leg"]
    top = np.interp(s["height"] ** 1.3, [0, 1], [0.95, 0.52])
    ease = d.thick * 1.3 + 0.010 * d.u * s["shaft"] * 1.4 + d.thick * 1.2
    d.outer = np.where((leg > top - 0.04) & (leg <= 1.0), d.outer + ease, d.outer)


def _outline(d: Dresser, s: dict, forward: float, back: float, width: float, toe: float) -> np.ndarray:
    """Shape of the foot from above. Starts in front and runs over the outer side to the heel."""
    a = np.arange(SIDES) * 2 * np.pi / SIDES
    power = 0.95 - 0.33 * toe
    x = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** power
    z = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** power
    ball = np.where(z > 0, 1.0 + 0.08 * z, 0.80 + 0.14 * (1 + z))
    bend = np.where(x > 0, 1.08, 0.92)
    return np.stack([x * width * ball * bend, np.where(z > 0, z * forward, z * back)], 1)


def _shoe(d: Dresser, s: dict) -> Mesh:
    m, u = d.m, d.u
    ankle, size = m.ankle, s["size"]
    length = m.foot * size
    front, back = length * 0.80, length * 0.40
    width = length * 0.285 * m.body["foot_width"]
    sole = 0.022 * u * s["sole"] * 1.6 + 0.004 * u
    top = ankle[1] * 1.10 + sole * 0.4
    toe_height = top * (0.52 + 0.22 * s["toe"])
    shaft_top = top + s["height"] ** 1.3 * (m.leg_center(np.array(0.52))[1] - top)

    base = _outline(d, s, front, back, width, s["toe"])
    place = lambda flat, y: np.stack([flat[:, 0] + ankle[0], np.broadcast_to(y, len(flat)), flat[:, 1] + ankle[2]], 1)
    share = np.clip(base[:, 1] / front, -1, 1)
    raised = 0.030 * u * s["heel"] * 1.8
    lift = raised * smoothstep(0.35, -0.35, share)
    spring = 0.010 * u * smoothstep(0.5, 1.0, share)

    parts = []
    wall = [place(base * 0.93, 0.0 + spring), place(base * 1.03, sole * 0.35 + spring), place(base * 1.03, sole + lift * 1.0 + spring), place(base * 0.97, sole * 1.02 + lift + spring)]
    if s["heel"] > 0.02:
        wall[0] = place(base * np.where(share < 0.0, 0.80, 0.93)[:, None], spring)
    bottom = tube(wall, "cap", "open")
    bottom.face_attrs["zone"] = np.full(len(bottom.faces), SOLE)
    parts.append(bottom)

    at_leg = lambda y: float(np.interp(y, [ankle[1], m.leg_center(np.array(0.52))[1]], [1.0, 0.52]))
    worn = _worn_radius(d)
    leg_radius = lambda y: max(float(m.leg_radius(np.array(at_leg(y)))), worn(at_leg(y)))
    circle = lambda r, y, forward=0.0: np.stack([np.sin(np.arange(SIDES) * 2 * np.pi / SIDES) * r + ankle[0], np.full(SIDES, y), np.cos(np.arange(SIDES) * 2 * np.pi / SIDES) * r + ankle[2] + forward], 1)
    ease = d.thick * 1.3 + 0.010 * u * s["shaft"]

    foot_ring = place(base * 0.97, sole * 1.02 + lift + spring)
    y0 = sole + lift
    bulge = place(base * (1.0 + 0.03 * s["toe"]), y0 + (toe_height - sole) * 0.45 + spring)
    r_top = leg_radius(top) + ease
    instep = place(base * np.interp(share, [-1, 0, 0.55, 1], [0.94, 0.94, 0.86, 0.80])[:, None], y0 + np.interp(share, [-1, 0.0, 1], [0.80, 0.86, 0.72]) * (toe_height - sole) * 1.18)
    neck_flat = np.stack([np.sin(np.arange(SIDES) * 2 * np.pi / SIDES) * r_top * 1.02, np.cos(np.arange(SIDES) * 2 * np.pi / SIDES) * r_top * 1.08], 1)
    collar = place(neck_flat * np.where(neck_flat[:, 1:] > 0, [1, 1.28], [1, 1.05]), top * 0.98 + lift * 0.6 + np.where(neck_flat[:, 1] > 0, 0.004 * u, 0))
    vamp = instep * 0.42 + collar * 0.58
    vamp[:, 1] = instep[:, 1] * 0.35 + collar[:, 1] * 0.65

    rings = [foot_ring, bulge, instep]
    if s["open"] == "sandal":
        parts.append(_sandal(d, s, place, base, y0, toe_height))
        rings = []
    elif s["open"] == "slipper":
        rings += [vamp]
    else:
        rings += [vamp, collar]
        steps = int(np.ceil((shaft_top - top) / (0.06 * u))) if s["height"] > 0.02 else 0
        for i in range(1, steps + 1):
            y = top + (shaft_top - top) * i / steps
            rings.append(circle(leg_radius(y) * 1.02 + ease * (1 + 0.35 * i / steps), y, 0.0))
    if rings:
        rings[0] = foot_ring
        upper = subdivide(tube(rings), 1)
        zone = np.full(len(upper.faces), MAIN)
        center = upper.verts[upper.faces].mean(1)
        if s["cap"]:
            zone[(center[:, 2] - ankle[2] > front * 0.52)] = TRIM
        upper.face_attrs["zone"] = zone
        upper = d.sheet(upper)
        upper.attrs["w"] = np.zeros((len(upper.verts), len(d.rig.bones)))
        parts.append(d.finish(upper, d.thick * 1.6, 0.05 * u, only_top=True))
        rim = rings[-1]
        if s["cuff"]:
            n = unit((rim - rim.mean(0)) * [1, 0, 1])
            parts.append(d.ribbon(rim - [0, 0.010 * u, 0], n, np.zeros((SIDES, len(d.rig.bones))), 0.026 * u, d.thick * 1.5, True, TRIM))
        if s["laces"] >= 1:
            parts += _laces(d, s, instep, collar, rings)

    shoe = merge([p if "w" in p.attrs else _sheet(d, p) for p in parts])
    shoe.attrs["w"] = _weights(d, shoe.verts)
    return shoe


def _worn_radius(d: Dresser):
    """Radius of the leg including what is already worn there."""
    skin, m = d.skin, d.m
    leg = skin.attrs["leg"]
    use = (leg > 0.45) & (leg < 1.0) & (d.outer > 0)
    if not use.any():
        return lambda t: 0.0
    outside = (skin.verts + d.direction * d.outer[:, None])[use]
    center = m.leg_center(leg[use])
    radius = np.hypot(np.abs(outside[:, 0]) - center[:, 0], outside[:, 2] - center[:, 2])

    def lookup(t: float) -> float:
        near = np.abs(leg[use] - t) < 0.06
        return float(radius[near].max()) if near.any() else 0.0
    return lookup


def _sheet(d: Dresser, mesh: Mesh) -> Mesh:
    mesh.attrs["w"] = np.zeros((len(mesh.verts), len(d.rig.bones)))
    return d.sheet(mesh)


def _laces(d: Dresser, s: dict, instep, collar, rings) -> list[Mesh]:
    """Short bars across the front."""
    front = [r[0] for r in rings[2:]]
    path = np.array(front)
    count = int(s["laces"])
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if length[-1] < 1e-6:
        return []
    result = []
    for at in np.linspace(0.12, min(0.96, 0.12 + count * 0.17), count) * length[-1]:
        p = np.array([np.interp(at, length, path[:, k]) for k in range(3)])
        ahead = np.array([np.interp(min(at + length[-1] * 0.05, length[-1]), length, path[:, k]) for k in range(3)]) - np.array([np.interp(max(at - length[-1] * 0.05, 0), length, path[:, k]) for k in range(3)])
        n = unit(np.cross(unit(ahead), [1.0, 0, 0]))
        n = n if n[1] + n[2] > 0 else -n
        x = np.linspace(-1, 1, 5) * 0.022 * d.u
        points = p + np.outer(x, [1.0, 0, 0]) - np.outer(np.abs(x) ** 2 / (0.05 * d.u), n) + n * d.thick * 0.4
        result.append(d.ribbon(points, np.tile(n, (5, 1)), np.zeros((5, len(d.rig.bones))), 0.009 * d.u, d.thick * 0.8, zone=DETAIL))
    return result


def _sandal(d: Dresser, s: dict, place, base, y0, height) -> Mesh:
    m, bands, height, y0 = d.m, [], float(np.max(height)), float(np.max(y0))
    for z, tall in ((0.42, 0.86), (0.02, 1.15)):
        reach = m.foot * s["size"] * 0.80 * z
        a = np.linspace(-90, 90, 9)
        half = float(np.abs(base[:, 0]).max()) * 0.98
        points = np.stack([np.sin(np.radians(a)) * half + m.ankle[0], y0 * 0.7 + np.cos(np.radians(a)) * height * tall, np.full(len(a), reach + m.ankle[2])], 1)
        n = np.stack([np.sin(np.radians(a)), np.cos(np.radians(a)), np.zeros(9)], 1)
        bands.append(d.ribbon(points, n, np.zeros((9, len(d.rig.bones))), 0.032 * d.u, d.thick, zone=MAIN))
    return merge(bands)


def _weights(d: Dresser, verts: np.ndarray) -> np.ndarray:
    m, names = d.m, d.rig.names
    w = np.zeros((len(verts), len(names)))
    ball = m.ankle[2] + m.foot * 0.42
    toes = smoothstep(ball - 0.03 * d.u, ball + 0.03 * d.u, verts[:, 2]) * (verts[:, 1] < m.ankle[1] * 1.5)
    leg = smoothstep(m.ankle[1] * 0.95, m.ankle[1] * 1.5, verts[:, 1])
    w[:, names.index("LeftLowerLeg")] = leg
    w[:, names.index("LeftFoot")] = (1 - leg) * (1 - toes)
    w[:, names.index("LeftToes")] = (1 - leg) * toes
    return w


@tool(
    "clothes", "socks", color=color("white", "colour"), trim_color=color(None, "border on top"),
    height=number(0.35, 0.05, 1.4, "0.2 short, 0.5 calf, 1 knee, 1.3 over the knee"), paint=items("list of patterns, see `describe paint`"),
)
def socks(d: Dresser, s: dict, name: str) -> Piece:
    """Socks and stockings, worn under the shoes."""
    m, skin = d.m, d.skin
    leg = skin.attrs["leg"]
    start = 0.95 - 0.45 * s["height"]
    heights = d.outer + d.thick * 0.6
    mesh = d.shell(heights)
    mesh = d.trim(mesh, "waist", lambda g: (g.attrs["leg"] - start) * m.crotch)
    d.remember(heights, (leg - start) * m.crotch)
    piece = Piece(name, d.finish(mesh, d.thick * 0.8), "cloth", {k: s[k] for k in ("color", "trim_color") if s[k]}, s["paint"])
    piece.look = {"rib_top": True}
    d.pieces.append(piece)
    return piece
