"""Hats, glasses, masks, gloves, belts, bags, ties, jewellery and things in the hand."""

from __future__ import annotations

import numpy as np

from ..core.math3d import curve, interpolate, smoothstep, unit
from ..core.mesh import Mesh, cut, flip, grid, merge, solidify, subdivide, tube
from ..core.registry import choice, color, flag, number, tool
from . import details
from .dresser import COLLAR, DETAIL, FAR, INSIDE, MAIN, METAL, POCKET, TRIM, Dresser, Piece, _outward
from .tailor import PAINT, palette

COLORS = dict(
    color=color("brown", "main colour"),
    trim_color=color(None, "band, straps, frame"),
    detail_color=color(None, "small parts, lenses, buttons"),
    metal_color=color("brass", "buckles and other metal parts"),
)


def _piece(d: Dresser, name: str, s: dict, parts: list, kind: str = "gear", crease: float = 50, **look) -> Piece:
    colors = palette(s) | {k: s[k] for k in ("metal_color", "collar_color", "pocket_color", "detail_color", "trim_color") if s.get(k)}
    piece = Piece(name, merge([p for p in parts if p is not None]), kind, colors, s.get("paint") or [], crease=crease, look=look)
    d.pieces.append(piece)
    return piece


# hats ------------------------------------------------------------------------------------------------------------------

DOME = [(0, 1.0), (0.25, 1.0), (0.50, 0.94), (0.72, 0.79), (0.88, 0.55), (0.97, 0.27), (1.0, 0.0)]
HATS = {
    # base height on the forehead, extra height over the hair, profile (height, radius), brim (front, side, back) in heads, droop, curl of the sides, band
    "straw": dict(base=0.68, extra=0.10, profile=[(0, 1.0), (0.3, 0.98), (0.6, 0.93), (0.80, 0.82), (0.92, 0.62), (0.98, 0.32), (1.0, 0.0)], brim=(0.36, 0.40, 0.36), droop=0.22, curl=0.0, band=0.09, straw=True),
    "sun": dict(base=0.68, extra=0.06, profile=DOME, brim=(0.42, 0.46, 0.42), droop=0.45, curl=0.0, band=0.08),
    "cowboy": dict(base=0.70, extra=0.26, profile=[(0, 1.0), (0.4, 0.95), (0.75, 0.88), (0.93, 0.76), (1.0, 0.50), (0.93, 0.0)], brim=(0.34, 0.36, 0.34), droop=0.05, curl=0.9, band=0.07, pinch=0.35),
    "fedora": dict(base=0.70, extra=0.18, profile=[(0, 1.0), (0.4, 0.96), (0.78, 0.86), (0.95, 0.70), (1.0, 0.45), (0.92, 0.0)], brim=(0.19, 0.19, 0.17), droop=0.10, curl=0.35, band=0.10, pinch=0.30),
    "top": dict(base=0.72, extra=0.42, profile=[(0, 1.0), (0.3, 0.95), (0.7, 0.96), (0.97, 1.04), (1.0, 1.0), (1.0, 0.0)], brim=(0.15, 0.15, 0.15), droop=-0.05, curl=0.3, band=0.12),
    "bowler": dict(base=0.70, extra=0.08, profile=DOME, brim=(0.12, 0.13, 0.12), droop=-0.10, curl=0.3, band=0.09),
    "bucket": dict(base=0.66, extra=0.05, profile=[(0, 1.03), (0.4, 0.96), (0.75, 0.88), (0.93, 0.80), (1.0, 0.68), (1.0, 0.0)], brim=(0.17, 0.17, 0.17), droop=1.0, curl=0.0, band=0),
    "cap": dict(base=0.68, extra=0.04, profile=DOME, visor=0.34, band=0, knob=True),
    "trucker": dict(base=0.68, extra=0.09, profile=[(0, 1.0), (0.35, 1.0), (0.62, 0.93), (0.82, 0.76), (0.94, 0.48), (1.0, 0.0)], visor=0.34, band=0, knob=True, front=True),
    "police": dict(base=0.70, extra=0.13, profile=[(0, 1.0), (0.42, 1.0), (0.46, 1.03), (0.80, 1.22), (0.90, 1.18), (1.0, 0.75), (1.03, 0.0)], visor=0.22, band=0.13, badge=True),
    "beanie": dict(base=0.64, extra=0.07, profile=DOME, fold=0.15, band=0, rib=True),
    "beanie_pompom": dict(base=0.64, extra=0.07, profile=DOME, fold=0.15, band=0, rib=True, pompom=0.13),
    "slouch": dict(base=0.64, extra=0.20, profile=[(0, 1.0), (0.3, 1.05), (0.6, 1.02), (0.82, 0.82), (0.95, 0.48), (1.0, 0.0)], fold=0.12, band=0, rib=True, lean=-0.22),
    "beret": dict(base=0.70, extra=0.02, profile=[(0, 0.98), (0.12, 1.12), (0.45, 1.24), (0.80, 1.05), (0.97, 0.55), (1.0, 0.0)], band=0.05, lean_side=0.16, knob=True),
    "hard_hat": dict(base=0.66, extra=0.12, profile=DOME, brim=(0.17, 0.05, 0.05), droop=0.15, curl=0.0, band=0, ridge=True, shine=0.5),
    "helmet": dict(base=0.58, extra=0.12, profile=[(0, 1.10), (0.3, 1.08), (0.55, 0.98), (0.76, 0.80), (0.91, 0.52), (1.0, 0.0)], brim=(0.05, 0.03, 0.05), droop=0.5, curl=0.0, band=0, shine=0.3),
    "chef": dict(base=0.72, extra=0.50, profile=[(0, 1.0), (0.42, 0.98), (0.50, 1.18), (0.72, 1.32), (0.90, 1.12), (0.98, 0.6), (1.0, 0.0)], band=0, folds=0.05),
    "santa": dict(base=0.68, extra=0.75, profile=[(0, 1.0), (0.2, 0.96), (0.45, 0.66), (0.7, 0.38), (0.9, 0.18), (1.0, 0.0)], fold=0.13, band=0, pompom=0.12, bend=0.75),
    "wizard": dict(base=0.70, extra=1.05, profile=[(0, 1.0), (0.12, 0.88), (0.35, 0.58), (0.6, 0.33), (0.85, 0.13), (1.0, 0.0)], brim=(0.34, 0.36, 0.34), droop=0.2, curl=0.0, band=0.10, bend=0.25),
    "crown": dict(base=0.78, extra=0.12, profile=[(0, 0.96), (0.5, 1.0), (1.0, 1.06)], band=0.06, spikes=7, open_top=True, shine=0.8),
    "party": dict(base=0.84, extra=0.42, profile=[(0, 0.72), (0.5, 0.36), (1.0, 0.0)], band=0, pompom=0.09),
}


@tool(
    "clothes", "hat", **COLORS,
    brim_color=color(None, "brim or visor, if different"),
    shape=choice("cap", list(HATS), "kind of hat"),
    size=number(1.0, 0.8, 1.5, "size of the whole hat"),
    height=number(1.0, 0.5, 2.0, "height of the crown"),
    brim=number(1.0, 0, 1.8, "width of brim or visor"),
    low=number(0.0, -0.15, 0.25, "worn lower (+) or higher (-) on the forehead"),
    tilt=number(9, -25, 35, "pushed back in degrees"),
    side_tilt=number(0, -25, 25, "to the left (+) or right"),
    turn=number(0, -180, 180, "turned around, 180 puts the visor to the back"),
    **PAINT,
)
def hat(d: Dresser, s: dict, name: str) -> Piece:
    """All hats, caps and helmets. The hair under it is pressed down automatically."""
    m, hh, kind = d.m, d.m.head_height, HATS[s["shape"]]
    count = 36
    theta = np.arange(count) * 2 * np.pi / count
    base_h = kind["base"] - s["low"]
    gap = hh * (0.045 + 0.55 * (s["size"] - 1))
    foot = m.head_point(np.full(count, min(base_h, 0.72)), theta)
    middle = np.array([0, 0, (foot[:, 2].max() + foot[:, 2].min()) / 2])
    radius = np.hypot(foot[:, 0], foot[:, 2] - middle[2]) + gap
    radius = (radius + np.roll(radius, count // 2)) / 2
    out = np.stack([np.sin(theta), np.zeros(count), np.cos(theta)], 1)
    y0 = float(m.head_y(base_h))
    tall = hh * ((1.03 - base_h) + kind["extra"] * s["height"])

    def ring(share: float, factor, push: float = 0.0) -> np.ndarray:
        r = radius * factor + push
        p = middle + out * np.broadcast_to(r, count)[:, None] + [0, y0 + share * tall, 0]
        if kind.get("bend"):
            t = np.clip(share - 0.35, 0, 1) / 0.65
            p = p + np.array([0.55, -0.80, -0.25]) * tall * kind["bend"] * t ** 1.7
        p[:, 2] += kind.get("lean", 0) * hh * max(share, 0) ** 1.5
        p[:, 0] += kind.get("lean_side", 0) * hh * share
        return p

    if kind.get("profile"):
        rows, factors = np.array(kind["profile"]).T
    steps = np.unique(np.r_[np.linspace(0, len(rows) - 1, 13)])
    at_y, at_r = np.interp(steps, np.arange(len(rows)), rows), np.interp(steps, np.arange(len(rows)), factors)
    folds = 1 + kind.get("folds", 0) * np.sin(theta * 12)
    rings = []
    for y, r in zip(at_y, at_r):
        level = np.clip((y0 + y * tall - m.chin) / hh, 0, 0.995)
        safe = np.hypot(*(m.head_point(np.full(count, level), theta) - middle)[:, [0, 2]].T) + gap * 0.5
        shape = r * (folds if 0 < y < 0.95 else 1)
        if kind.get("pinch"):
            shape = shape * (1 - kind["pinch"] * smoothstep(0.55, 0.95, y) * np.exp(-((np.abs(theta - np.pi * 0 - (theta > np.pi) * 2 * np.pi) - 0.62) / 0.38) ** 2))
        if r > 0.02 and not kind.get("open_top") and s["shape"] not in ("party",):
            shape = np.maximum(shape, np.minimum(safe / radius, 1.0) * (r > 0.05) * smoothstep(1.02, 0.93, y))
        rings.append(ring(y, shape))

    parts = []
    if kind.get("open_top"):
        spikes = kind["spikes"]
        rings[-1][:, 1] -= tall * 0.42 * np.abs(((theta * spikes / (2 * np.pi)) % 1) * 2 - 1)
        body = grid(np.stack(rings), closed=True)
        body = _outward(body, np.tile(out, (len(rings), 1)))
        parts.append(d.sheet(solidify(body, hh * 0.018), MAIN, "Head"))
    else:
        crown = tube(rings[:-1], end="cap")
        crown.verts[-1] = rings[-1].mean(0)
        if np.einsum("ij,ij->i", crown.face_normals(), crown.verts[crown.faces[:, 0]] - np.array([0, y0, middle[2]])).sum() < 0:
            crown = flip(crown)
        crown.attrs["ring"] = np.append(np.repeat(at_y[:-1] * tall, count), tall)
        crown = d.sheet(crown, MAIN, "Head")
        if kind.get("front"):
            facing = np.abs((np.arctan2(*(crown.verts[crown.faces[:, 0]] - middle)[:, [0, 2]].T))) < 0.75
            crown.face_attrs["zone"] = np.where(facing, MAIN, COLLAR)
        parts.append(d.finish(crown, hh * 0.02, hh * 0.05))

    if kind.get("brim") and s["brim"] > 0:
        front, sides, back = np.array(kind["brim"]) * s["brim"] * hh
        c = np.cos(theta)
        wide = np.where(c > 0, sides + (front - sides) * c ** 2, sides + (back - sides) * c ** 2)
        share = np.array([0, 0.33, 0.66, 1.0])
        sheets = []
        for t in share:
            p = ring(0, 1.0, 0.0) + out * (wide * t)[:, None] * (1 - 0.35 * max(kind["droop"], 0) * t)
            p[:, 1] -= kind["droop"] * wide * t ** 1.4 * 0.75
            p[:, 1] += kind["curl"] * wide * np.sin(theta) ** 4 * t ** 2 * 0.8
            sheets.append(p)
        brim = grid(np.stack(sheets), closed=True)
        brim = _outward(brim, np.tile([0, 1.0, 0], (len(brim.verts), 1)))
        brim.attrs["ring"] = np.repeat(share, count) * wide.mean() + 0.003
        parts.append(d.sheet(solidify(brim, hh * 0.022), COLLAR, "Head"))

    if kind.get("visor") and s["brim"] > 0:
        a = np.linspace(-1, 1, 15)
        angle = a * np.radians(62)
        start = np.stack([np.interp(angle % (2 * np.pi), np.r_[theta, 2 * np.pi], np.r_[ring(0, 1.0)[:, k], ring(0, 1.0)[0, k]]) for k in range(3)], 1)
        reach = kind["visor"] * hh * s["brim"] * (1 - np.abs(a) ** 2.6)
        rows_ = []
        for t in (0, 0.35, 0.7, 1.0):
            p = start + np.array([0, 0, 1.0]) * (reach * t)[:, None]
            p[:, 1] -= hh * (0.015 + 0.16 * t * (1 - np.abs(a) ** 2.6)) * 0.45 + 0.085 * hh * a ** 2 * t * (1 - np.abs(a) ** 6) - 0.006 * hh
            rows_.append(p)
        visor = _outward(grid(np.stack(rows_)), np.tile([0, 1.0, 0], (60, 1)))
        parts.append(d.sheet(solidify(visor, hh * 0.022), COLLAR, "Head"))

    if kind.get("band"):
        top = kind["band"] * hh / tall
        push = [ring(y, np.interp(y, rows, factors), hh * 0.012) for y in (0.0, top)]
        parts.append(d.sheet(solidify(_outward(grid(np.stack(push), closed=True), np.tile(out, (2, 1))), hh * 0.012), TRIM, "Head"))
    if kind.get("fold"):
        size = kind["fold"] * hh / tall
        push = [ring(y, 1.0, hh * w) for y, w in ((-0.02, 0.012), (size * 0.12 - 0.02, 0.040), (size * 0.88, 0.040), (size, 0.012))]
        parts.append(d.sheet(solidify(_outward(grid(np.stack(push), closed=True), np.tile(out, (4, 1))), hh * 0.015), TRIM, "Head"))
    if kind.get("pompom"):
        parts.append(_blob(d, rings[-1].mean(0) + [0, hh * kind["pompom"] * 0.6, 0], hh * kind["pompom"], TRIM))
    if kind.get("knob"):
        parts.append(d.knob(rings[-1].mean(0), np.array([0, 1.0, 0]), _head_weight(d), hh * 0.032, hh * 0.022, MAIN))
    if kind.get("badge"):
        spot = ring(0.62, np.interp(0.62, rows, factors), hh * 0.01)[0]
        parts.append(d.knob(spot, unit(np.array([0, 0.15, 1.0])), _head_weight(d), hh * 0.065, hh * 0.02, METAL, 6))
    if kind.get("ridge"):
        for x in (-0.09, 0, 0.09):
            path = np.array([[x * hh, y0 + y * tall, middle[2] + z * np.interp(y, rows, factors) * radius[0] * np.sqrt(max(1 - (x * hh / radius[9]) ** 2, 0))] for y, z in [(0.25, 1), (0.5, 1), (0.72, 1), (0.88, 1), (0.97, 1), (1.0, 0), (0.97, -1), (0.88, -1), (0.72, -1), (0.5, -1)]])
            path = curve(path, np.linspace(0, 1, 16))
            n = unit(path - [0, y0, middle[2]])
            parts.append(d.ribbon(path, n, np.tile(_head_weight(d), (16, 1)), hh * 0.045, hh * 0.016))

    for part in parts:
        part.verts = _tilted(part.verts, m, s)

    _press_hair(d, lambda p: _under_hat(p, m, s, middle, y0, tall, radius, theta, rows, factors, bool(kind.get("open_top")), gap, max(kind.get("droop", 0), 0.15) * min(kind.get("brim", (0, 0.1 if "visor" in kind else 0))[1], 0.17) * s["brim"] * hh / tall), s["shape"] in ("crown", "party"))
    s = {**s, "collar_color": s["brim_color"] or (s["color"] if not kind.get("front") else s["trim_color"] or "white")}
    piece = _piece(d, name, s, parts, shine=kind.get("shine", 0), straw=kind.get("straw"), rib_hat=kind.get("rib"), hat=True)
    piece.shine = kind.get("shine", 0)
    if kind.get("straw"):
        piece.paint = [{"type": "weave", "on": "everything", "opacity": 1.0, "color": None, "size": 0.028 * hh}] + piece.paint
    return piece


def _turned(m, s: dict) -> tuple[np.ndarray, np.ndarray]:
    from ..core.math3d import euler
    return euler(-s["tilt"], 0, -s["side_tilt"]) @ euler(0, s["turn"], 0), m.head_center


def _tilted(p: np.ndarray, m, s: dict) -> np.ndarray:
    turn, center = _turned(m, s)
    return (p - center) @ turn.T + center


def _under_hat(p, m, s, middle, y0, tall, radius, theta, rows, factors, open_top, gap, drop):
    """Moves points to the inside of the hat. Returns new points and how deep they are under it."""
    turn, center, hh = *_turned(m, s), m.head_height
    q = (p - center) @ turn + center
    share = (q[:, 1] - y0) / tall
    a = np.mod(np.arctan2(q[:, 0], q[:, 2] - middle[2]), 2 * np.pi)
    limit = np.interp(a, np.r_[theta, 2 * np.pi], np.r_[radius, radius[0]]) * np.interp(np.clip(share, 0, 1), rows, factors) - gap * 0.55
    r = np.hypot(q[:, 0], q[:, 2] - middle[2])
    near = smoothstep(-0.16 * hh / tall - drop, 0.0 - drop * 0.4, share)
    scale = np.where(r > limit, 1 + (np.maximum(limit, 1e-6) / np.maximum(r, 1e-9) - 1) * near, 1)
    q[:, 0] *= scale
    q[:, 2] = middle[2] + (q[:, 2] - middle[2]) * scale
    if not open_top:
        q[:, 1] = np.where(share > 0.8, np.minimum(q[:, 1], y0 + tall * 0.8), q[:, 1])
    return (q - center) @ turn.T + center, share * tall


def _press_hair(d: Dresser, move, keep: bool = False) -> None:
    hh = d.m.head_height
    for piece in d.pieces:
        if piece.kind != "hair" or piece.look.get("beard"):
            continue
        piece.mesh.verts, depth = move(piece.mesh.verts)
        if not keep:
            hidden = depth > 0.10 * hh
            piece.mesh = piece.mesh.select(~_all_corners(piece.mesh, hidden))


def _all_corners(mesh: Mesh, flags: np.ndarray) -> np.ndarray:
    return np.where(mesh.faces >= 0, flags[mesh.faces], True).all(1)


def _head_weight(d: Dresser) -> np.ndarray:
    w = np.zeros(len(d.rig.bones))
    w[d.rig.index("Head")] = 1
    return w


def _blob(d: Dresser, center: np.ndarray, size: float, zone: int, bone: str = "Head", shape=(1, 1, 1), detail: int = 9) -> Mesh:
    from ..hair.barber import _ball
    ball = _ball(detail, 7)
    ball.verts = center + ball.verts * size * np.array(shape)
    return d.sheet(ball, zone, bone)


@tool(
    "clothes", "headband", **{**COLORS, "color": color("red", "main colour")},
    kind=choice("band", ["band", "bandana", "bow", "flower", "flowers", "headphones", "cat_ears", "bunny_ears", "horns", "halo", "goggles"], "what sits on the head"),
    height=number(0.80, 0.5, 1.0, "height on the head, for bands"),
    width=number(0.07, 0.02, 0.25, "width of the band in heads"),
    size=number(1.0, 0.5, 2.0, "size of bow, flower, ears or horns"),
    side=choice("left", ["left", "right", "middle"], "place of bow or flower"),
    **PAINT,
)
def headband(d: Dresser, s: dict, name: str) -> Piece:
    """Things in the hair: sweatband, bandana, bow, flowers, headphones, animal ears, horns, goggles on the forehead."""
    m, hh, kind, size = d.m, d.m.head_height, s["kind"], s["size"] * d.m.head_height
    parts, weight = [], _head_weight(d)
    theta = np.arange(32) * 2 * np.pi / 32

    if kind in ("band", "bandana", "flowers", "goggles"):
        tilt = {"flowers": 0.14}.get(kind, 0.06)
        h = s["height"] - tilt * np.cos(theta) * -1
        points, normals = _around_head(d, h, theta, 0.012)
        width = s["width"] * hh * (1.5 if kind == "bandana" else 0.4 if kind == "flowers" else 0.8 if kind == "goggles" else 1)
        parts.append(d.ribbon(points, normals, np.tile(weight, (32, 1)), width, hh * 0.018, True, TRIM if kind == "flowers" else MAIN))
        if kind == "bandana":
            knot, n = points[16], normals[16]
            parts.append(_blob(d, knot + n * hh * 0.03, hh * 0.05, MAIN))
            for turn in (-1, 1):
                path = curve(np.array([knot + n * hh * 0.03, knot + n * hh * 0.08 + [turn * hh * 0.05, -hh * 0.10, 0], knot + n * hh * 0.07 + [turn * hh * 0.09, -hh * 0.26, 0]]), np.linspace(0, 1, 7))
                parts.append(d.ribbon(path, np.tile(n, (7, 1)), np.tile(weight, (7, 1)), hh * 0.09, hh * 0.012, taper=np.linspace(0.5, 1.2, 7)))
        if kind == "flowers":
            for i in range(0, 32, 3):
                parts += _flower(d, points[i] + normals[i] * hh * 0.01, unit(normals[i] + [0, 0.4, 0]), size * 0.085)
        if kind == "goggles":
            for side in (1, -1):
                at, n = _around_head(d, np.array([s["height"] + 0.05]), np.array([side * 0.34]), 0.03)
                parts += _lens(d, at[0], n[0], size * 0.105, size * 0.085)
    elif kind in ("bow", "flower"):
        angle = {"left": 62, "right": -62, "middle": 0}[s["side"]]
        at, n = _around_head(d, np.array([0.90 if angle else 1.0]), np.array([np.radians(angle)]), 0.01)
        if kind == "flower":
            parts += _flower(d, at[0], n[0], size * 0.12)
        else:
            parts += _bow(d, at[0] + n[0] * hh * 0.02, n[0], size * 0.17, "Head")
    elif kind == "headphones":
        phi = np.linspace(-np.pi / 2, np.pi / 2, 17)
        top = max(getattr(d, "hair_top", 0), m.height) - m.head_center[1] + 0.03 * hh
        ear = float(m.head_y(0.42)) - m.head_center[1]
        wide = 0.5 * hh * m.head["width"] + 0.05 * hh
        wide = max(wide, _hair_reach(d, 0.45) * 0.95)
        path = np.stack([np.sin(phi) * wide, m.head_center[1] + ear + np.cos(phi) ** 0.8 * (top - ear), np.zeros(17)], 1)
        parts.append(d.ribbon(path, unit(np.stack([np.sin(phi), np.cos(phi) + 0.01, phi * 0], 1)), np.tile(weight, (17, 1)), hh * 0.07, hh * 0.02))
        for side in (1, -1):
            for push, r, zone in ((0.0, 0.135, TRIM), (0.045, 0.115, MAIN)):
                parts.append(d.knob(np.array([side * (wide - 0.03 * hh + push * hh), m.head_center[1] + ear, 0]), np.array([side, 0, 0.0]), weight, r * size, 0.06 * hh, zone, 14))
    elif kind in ("cat_ears", "bunny_ears", "horns"):
        for side in (1, -1):
            at, n = _around_head(d, np.array([0.97]), np.array([side * np.pi / 2 * 0.99]), -0.02, spread=0.85 if kind != "bunny_ears" else 0.55)
            up = unit(np.array([side * (0.30 if kind != "bunny_ears" else 0.12), 1.0, 0]))
            long, w, t = {"cat_ears": (0.34, 0.17, 0.06), "bunny_ears": (0.55, 0.10, 0.05), "horns": (0.28, 0.06, 0.06)}[kind]
            share = np.linspace(0, 1, 9)
            path = at[0] + np.outer(share * long * size, up)
            if kind == "horns":
                path += np.outer(np.sin(share * 1.9) * 0.10 * size, [side, 0, 0.3])
            width = {"cat_ears": 1 - share, "bunny_ears": 0.55 + 0.7 * np.sin(share * 2.6) - share ** 6 * 0.9, "horns": (1 - share) ** 0.8}[kind]
            for inner in ([0, 1] if kind != "horns" else [0]):
                a = np.arange(8) * 2 * np.pi / 8
                scale = np.maximum(width, 0.02) * (0.62 if inner else 1)
                rings = [p + np.outer(np.cos(a) * w * size * k, np.cross(up, [0, 0, 1.0])) + np.outer(np.sin(a) * t * size * k, [0, 0, 1.0]) + [0, 0, t * size * 0.55 * inner * k] for p, k in zip(path[:: 1], scale)]
                part = tube(rings, "cap", "cap")
                part = _outward_from(part, path.mean(0))
                parts.append(d.sheet(part, DETAIL if inner else MAIN, "Head"))
    else:
        a = np.arange(28) * 2 * np.pi / 28
        points = np.stack([np.sin(a) * 0.36 * size, np.full(28, max(getattr(d, "hair_top", 0), m.height) + 0.16 * hh), np.cos(a) * 0.36 * size], 1)
        parts.append(d.ribbon(points, np.stack([np.sin(a), a * 0, np.cos(a)], 1), np.tile(weight, (28, 1)), hh * 0.05, hh * 0.04, True))
    return _piece(d, name, {"detail_color": "yellow" if kind in ("flower", "flowers") else "pink pale" if "ears" in kind else "glass", **{k: v for k, v in s.items() if v is not None}}, parts)


def _outward_from(mesh: Mesh, center: np.ndarray) -> Mesh:
    return flip(mesh) if np.einsum("ij,ij->i", mesh.face_normals(), mesh.verts[mesh.faces[:, 0]] - center).sum() < 0 else mesh


def _hair_reach(d: Dresser, h: float) -> float:
    m, reach = d.m, 0.0
    for piece in d.pieces:
        if piece.kind == "hair":
            near = np.abs(piece.mesh.verts[:, 1] - m.head_y(h)) < 0.08 * m.head_height
            reach = max(reach, float(np.abs(piece.mesh.verts[near, 0]).max(initial=0)))
    return reach


def _around_head(d: Dresser, h: np.ndarray, theta: np.ndarray, gap: float, spread: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Points around the head outside of the hair."""
    m, hh = d.m, d.m.head_height
    h = np.broadcast_to(h, theta.shape)
    out = np.stack([np.sin(theta), np.zeros(len(theta)), np.cos(theta)], 1)
    center = np.array([0, 0, m.head_center[2]])
    points = m.head_point(np.minimum(h, 0.985), theta)
    reach = np.einsum("ij,ij->i", points - center, out) * spread
    clouds = [p.mesh.verts for p in d.pieces if p.kind == "hair" and not p.look.get("beard")]
    if clouds and spread == 1.0:
        cloud = np.concatenate(clouds)
        a = np.arctan2(cloud[:, 0], cloud[:, 2] - center[2])
        r = np.hypot(cloud[:, 0], cloud[:, 2] - center[2])
        for i in range(len(theta)):
            near = (np.abs(cloud[:, 1] - m.head_y(h[i])) < 0.07 * hh) & (np.abs(np.angle(np.exp(1j * (a - theta[i])))) < 0.22)
            reach[i] = max(reach[i], np.percentile(r[near], 80) if near.any() else 0)
        if len(theta) > 8:
            for _ in range(2):
                reach = np.maximum(reach, (np.roll(reach, 1) + reach * 2 + np.roll(reach, -1)) / 4)
    y = m.head_y(h)
    if spread < 1 or h.max() > 0.95:
        y = np.maximum(y, getattr(d, "hair_top", 0) - 0.10 * hh * (spread < 1))
    p = center + out * (reach + gap * hh)[:, None]
    p[:, 1] = y
    steep = np.interp(h, [0.5, 0.8, 1.0], [0, 0.35, 1.6])
    return p, unit(out + np.outer(steep, [0, 1.0, 0]))


def _flower(d: Dresser, center: np.ndarray, normal: np.ndarray, size: float) -> list[Mesh]:
    x = unit(np.cross([0.1, 1.0, 0.05], normal))
    y = np.cross(normal, x)
    a = np.arange(20) * 2 * np.pi / 20
    r = size * (0.72 + 0.28 * np.cos(a * 5))
    ring = lambda k, z: center + np.outer(np.cos(a) * r * k, x) + np.outer(np.sin(a) * r * k, y) + normal * z
    petals = _outward_from(tube([ring(0.75, 0), ring(1.0, size * 0.18), ring(0.45, size * 0.22)], end="cap"), center - normal * size)
    return [d.sheet(petals, MAIN, "Head"), d.knob(center + normal * size * 0.15, normal, _head_weight(d), size * 0.28, size * 0.22, DETAIL)]


def _bow(d: Dresser, center: np.ndarray, normal: np.ndarray, size: float, bone: str) -> list[Mesh]:
    x = unit(np.cross([0, 1.0, 0], normal))
    y = np.cross(normal, x)
    parts = []
    for side in (1, -1):
        rings = []
        for t, high, deep in ((0.05, 0.16, 0.12), (0.35, 0.34, 0.24), (0.75, 0.52, 0.26), (1.0, 0.46, 0.12)):
            a = np.arange(8) * 2 * np.pi / 8
            rings.append(center + x * side * t * size + np.outer(np.sin(a) * high * size, y) + np.outer(np.cos(a) * deep * size, normal))
        parts.append(d.sheet(_outward_from(tube(rings, "cap", "cap"), np.mean(rings, (0, 1))), MAIN, bone))
    parts.append(_blob(d, center, size * 0.20, TRIM, bone, (1, 1.1, 1.2)))
    return parts


# in front of the face --------------------------------------------------------------------------------------------------

LENSES = {
    "round": lambda a: (np.cos(a), np.sin(a)),
    "square": lambda a: (np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.45 * 1.08, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.45 * 0.78),
    "aviator": lambda a: (np.cos(a) * 1.10 + 0.10 * np.sin(a), np.sin(a) * np.where(np.sin(a) > 0, 0.72, 1.0)),
    "cat": lambda a: (np.cos(a) * 1.12, np.sin(a) * 0.76 + 0.28 * np.maximum(np.cos(a), 0) ** 3),
    "small": lambda a: (np.cos(a) * 0.80, np.sin(a) * 0.50 - 0.35),
    "visor": lambda a: (np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.4 * 1.42, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.5 * 0.62),
}


@tool(
    "clothes", "glasses", **{**COLORS, "color": color("black", "frame")},
    shape=choice("round", list(LENSES), "shape of the lenses"),
    lens=color(None, "colour of the lenses for sunglasses, nothing for clear glass"),
    size=number(1.0, 0.6, 1.8, "size"),
    thick=number(1.0, 0.3, 2.5, "thickness of the frame"),
    down=number(0.0, -0.1, 0.12, "slipped down the nose, in heads"),
)
def glasses(d: Dresser, s: dict, name: str) -> Piece:
    """Glasses and sunglasses that fit the eyes."""
    from ..body.face import eye_place
    m, hh = d.m, d.m.head_height
    ex, eh, hx, hy = eye_place(m, d.figure["eyes"])
    radius = max(0.128, hx * 1.18) * s["size"]
    radius = min(radius, ex * 0.93)
    h0, a = eh - s["down"] - 0.01, np.arange(22) * 2 * np.pi / 22
    weight, parts = _head_weight(d), []
    width = 0.020 * hh * s["thick"]
    corners = []
    for side in (1, -1):
        u, v = LENSES[s["shape"]](a)
        x, h = (ex + u * radius) * side, h0 + v * radius
        z = _face_front(d, x * hh, m.head_y(h))
        line = np.polyfit(np.abs(x), z, 1)
        z = np.polyval(line, np.abs(x))
        z = z + max(0, float((_face_front(d, x * hh, m.head_y(h)) - z).max())) + 0.022 * hh
        points = np.stack([x * hh, m.head_y(h), z], 1)
        n = unit(np.tile([-line[0] * side * 0 + side * 0.18, 0, 1.0], (22, 1)))
        parts.append(d.ribbon(points, n, np.tile(weight, (22, 1)), width, 0.012 * hh, True))
        if s["lens"]:
            fan = Mesh(np.r_[points, points.mean(0)[None] + [0, 0, 0.012 * hh]], [[22, i, (i + 1) % 22, -1] for i in range(22)])
            parts.append(d.sheet(_outward(fan, np.tile([0, 0, 1.0], (23, 1))), DETAIL, "Head"))
        corners.append((points[np.argmin(np.abs(x))], points[np.argmax(np.abs(x) + h * 0.3)]))
    lift = np.array([0, radius * hh * 0.25, 0])
    bridge = curve(np.array([corners[0][0] + lift, (corners[0][0] + corners[1][0]) / 2 + lift * 1.4 + [0, 0, 0.012 * hh], corners[1][0] + lift]), np.linspace(0, 1, 7))
    parts.append(d.ribbon(bridge, np.tile([0, 0, 1.0], (7, 1)), np.tile(weight, (7, 1)), width, 0.012 * hh))
    for side, (_, outer) in zip((1, -1), corners):
        ear = np.array([side * (0.5 * hh * m.head["width"] + 0.012 * hh), m.head_y(d.figure["ears"]["height"] + 0.075), m.head_center[2] - 0.03 * hh])
        middle = outer * 0.45 + ear * 0.55
        middle[0] = side * max(abs(middle[0]), abs(float(m.head_point(np.array(h0), np.arctan2(abs(outer[0]) * 1.1, middle[2]))[0])) + 0.02 * hh)
        path = curve(np.array([outer, middle, ear]), np.linspace(0, 1, 9))
        parts.append(d.ribbon(path, np.tile([side, 0, 0.0], (9, 1)), np.tile(weight, (9, 1)), width * 0.9, 0.008 * hh))
    return _piece(d, name, {**s, "detail_color": s["lens"] or "glass"}, parts, glasses=True)


def _face_front(d: Dresser, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Most forward point of skin, eyeballs and lids."""
    hh = d.m.head_height
    hit = d.project(np.stack([x, y, np.full(len(x), 3 * hh)], 1), np.tile([0, 0, -1.0], (len(x), 1)), "head")
    z = np.where(hit["hit"], hit["points"][:, 2], hit["points"][hit["hit"], 2].min() if hit["hit"].any() else 0)
    for piece in d.pieces:
        if piece.name in ("eyes", "eyelids"):
            v = piece.mesh.verts
            near = np.hypot(v[:, 0, None] - x, v[:, 1, None] - y) < 0.05 * hh
            z = np.maximum(z, np.where(near, v[:, 2, None], -9).max(0))
    return z


def _lens(d: Dresser, center: np.ndarray, normal: np.ndarray, wide: float, high: float) -> list[Mesh]:
    x = unit(np.cross([0, 1.0, 0], normal))
    y = np.cross(normal, x)
    a = np.arange(16) * 2 * np.pi / 16
    ring = lambda k, z: center + np.outer(np.cos(a) * wide * k, x) + np.outer(np.sin(a) * high * k, y) + normal * z
    frame = _outward_from(tube([ring(0.9, -high * 0.3), ring(1.0, high * 0.35), ring(0.8, high * 0.42)]), center)
    glass = _outward_from(tube([ring(0.82, high * 0.32), ring(0.5, high * 0.42)], end="cap"), center - normal * high)
    return [d.sheet(frame, TRIM, "Head"), d.sheet(glass, DETAIL, "Head")]


@tool(
    "clothes", "mask", **{**COLORS, "color": color("black", "main colour")},
    kind=choice("balaclava", ["balaclava", "bandana", "medical", "eye_patch", "robber"], "balaclava hides the whole head, bandana and medical hide mouth and nose, robber is a stripe around the eyes"),
    loose=number(0.3, 0, 1, "distance from the skin"),
    **PAINT,
)
def mask(d: Dresser, s: dict, name: str) -> Piece:
    """Masks for thieves, doctors and cowboys. They hide the nose and ears below them."""
    from ..body.face import eye_place
    m, hh, skin, kind = d.m, d.m.head_height, d.skin, s["kind"]
    ex, eh, hx, hy = eye_place(m, d.figure["eyes"])
    nose = d.figure["nose"]["height"]
    if kind == "eye_patch":
        z = _face_front(d, np.array([ex * hh]), np.array([m.head_y(eh)]))[0]
        center = np.array([ex * hh, m.head_y(eh), z + 0.015 * hh])
        n = unit(np.array([0.3, 0, 1.0]))
        a = np.arange(14) * 2 * np.pi / 14
        patch = [center + np.stack([np.cos(a) * r * hh * 1.1, np.sin(a) * r * hh, -np.cos(a) * r * hh * 0.35], 1) + n * z_ * hh for r, z_ in ((hx * 1.35, -0.01), (hx * 1.3, 0.02), (hx * 0.7, 0.04))]
        theta = np.arange(32) * 2 * np.pi / 32
        points, normals = _around_head(d, eh + 0.10 - 0.30 * np.sin(theta - 0.5) * 0.6, theta, 0.004)
        strap = d.ribbon(points, normals, np.tile(_head_weight(d), (32, 1)), 0.022 * hh, 0.008 * hh, True)
        return _piece(d, name, s, [d.sheet(_outward_from(tube(patch, end="cap"), center - n * hh * 0.1), MAIN, "Head"), strap])

    front = skin.verts[:, 2] - m.head_center[2]
    heights = d.base_heights() * 0 + hh * (0.016 + 0.05 * s["loose"] * (0.3 if kind == "balaclava" else 1))
    if kind in ("bandana", "medical", "balaclava"):
        x, h = skin.verts[:, 0] / hh, (skin.verts[:, 1] - m.chin) / hh
        reach = 0.055 if d.figure["nose"]["style"] in ("round", "wedge", "long") else 0.03 if d.figure["nose"]["style"] == "button" else 0.0
        heights = heights + hh * reach * np.exp(-(x / 0.13) ** 2 - ((h - nose) / 0.13) ** 2) * (front > 0)

    def keep(g: Mesh) -> np.ndarray:
        x, h, z = g.verts[:, 0] / hh, (g.verts[:, 1] - m.chin) / hh, (g.verts[:, 2] - m.head_center[2]) / hh
        down = (g.attrs["axial"] - 1.04) * 0.8
        if kind == "balaclava":
            qx, qh = np.maximum(np.abs(x) - ex * 1.02, 0), np.maximum(np.abs(h - eh) - hy * 0.25, 0)
            hole = np.where(z > 0, np.hypot(qx, qh) - hx * 1.05, 1)
            return np.minimum(down, hole) * hh
        if kind == "bandana":
            edge_ = nose + 0.045 + 0.05 * (1 - np.clip(np.abs(x) / 0.4, 0, 1)) - h
            return np.minimum(edge_ - 0.10 * np.clip(-z, 0, 1), np.where(z < 0.05, 0.24 - np.abs(h - 0.12) - 0.0 * z, 1)) * hh
        if kind == "medical":
            return np.minimum.reduce([nose + 0.05 - h, h - 0.0, 0.27 - np.abs(x), z * 1.0]) * hh
        eyes = np.hypot(np.abs(x) - ex, h - eh) - hx * 0.95
        return np.minimum.reduce([0.115 - np.abs(h - eh) + 0.02 * np.cos(x * 9), np.where(z > 0, eyes, 1)]) * hh

    mesh = d.shell(np.where(skin.attrs["axial"] > 0.98, heights, 0))
    mesh = mesh.select(_all_corners(mesh, mesh.attrs["axial"] > 0.99))
    mesh = d.trim(mesh, "hem", keep)
    covered = keep(_probe(skin))
    d.covered = np.maximum(d.covered, np.where(skin.attrs["axial"] > 0.98, covered, -FAR))
    parts = [d.finish(mesh, depth=0.02 * hh)]
    gone = {"balaclava": ("ears", "nose"), "bandana": ("nose",), "medical": ("nose",)}.get(kind, ())
    d.pieces = [p for p in d.pieces if p.name not in gone]
    if kind == "medical":
        for side in (1, -1):
            ear = np.array([side * 0.5 * hh * m.head["width"], m.head_y(d.figure["ears"]["height"]), m.head_center[2]])
            for up in (0.05, -0.05):
                at, _ = _around_head(d, np.array([nose - 0.06 + up]), np.array([side * 0.62]), 0.01)
                path = curve(np.array([at[0], (at[0] + ear) / 2 + [side * 0.05 * hh, 0, 0], ear + [0, up * hh * 1.2, 0]]), np.linspace(0, 1, 6))
                parts.append(d.ribbon(path, np.tile([side, 0, 0.3], (6, 1)), np.tile(_head_weight(d), (6, 1)), 0.012 * hh, 0.006 * hh, zone=TRIM))
    if kind == "balaclava":
        for piece in d.pieces:
            if piece.kind == "hair":
                piece.mesh = piece.mesh.select(np.zeros(len(piece.mesh.faces), bool))
        d.scalps = []
    piece = _piece(d, name, {**s, "trim_color": s["trim_color"]}, parts, kind="cloth")
    return piece


def _probe(skin: Mesh) -> Mesh:
    return skin


# hood ------------------------------------------------------------------------------------------------------------------


def hood_up(d: Dresser, neck: dict, size: float) -> Mesh:
    """A hood over the head, joined to the neckline."""
    m, hh = d.m, d.m.head_height
    from ..hair.barber import skull
    columns, rows = 26, 12
    depth = np.linspace(np.radians(58), np.radians(179.8), rows)
    gap = hh * (0.10 + 0.05 * size)
    points = np.zeros((rows, columns, 3))
    for r, angle in enumerate(depth):
        around = np.linspace(-1, 1, columns) * np.pi * np.interp(angle, np.radians([58, 95]), [0.86, 1.0])
        direction = np.stack([np.sin(around) * np.sin(angle), np.cos(around) * np.sin(angle), np.full(columns, np.cos(angle))], 1)
        p = skull(d, direction) + direction * gap * (1 + 0.25 * np.exp(-((angle - depth[0]) / 0.3) ** 2))[..., None]
        points[r] = p
    points[..., 2] += hh * 0.05 * smoothstep(np.radians(80), np.radians(58), depth)[:, None]
    neck_ring = neck["points"]
    a = np.arctan2(neck_ring[:, 0], neck_ring[:, 2])
    order = np.argsort(a)
    flat = points.reshape(-1, 3)
    theta = np.arctan2(flat[:, 0], flat[:, 2])
    target = np.stack([np.interp(theta, a[order], neck_ring[order, k], period=2 * np.pi) for k in range(3)], 1)
    low = smoothstep(m.head_y(0.16), m.head_y(-0.10), flat[:, 1])[:, None]
    target[:, 1] += 0.004 * d.u
    out = unit(target * [1, 0, 1])
    flat = flat * (1 - low) + (target + out * d.thick * 1.5) * low
    sheet = grid(flat.reshape(rows, columns, 3))
    sheet = _outward_from(sheet, m.head_center)
    names = d.rig.names
    w = np.zeros((len(flat), len(names)))
    share = smoothstep(m.neck_base, m.head_y(0.18), flat[:, 1])
    w[:, names.index("Head")], w[:, names.index("UpperChest")] = share, 1 - share
    sheet.attrs["w"] = w
    sheet.attrs["axial"] = np.full(len(flat), 1.5)
    sheet = d.sheet(subdivide(sheet, 1) if d.fine else sheet, COLLAR)
    return d.finish(sheet, hh * 0.030, hh * 0.06)


def pull_up_hood(d: Dresser) -> None:
    """Runs after the hair, which is tucked in first."""
    _tuck_hair(d)
    wearer = next(p for p in reversed(d.pieces) if p.look.get("hood_up"))
    wearer.mesh = merge([wearer.mesh, hood_up(d, d.hood["edge"], d.hood["size"])])


def _tuck_hair(d: Dresser) -> None:
    m, hh = d.m, d.m.head_height
    from ..hair.barber import skull

    def move(p: np.ndarray):
        offset = p - m.head_center
        length = np.linalg.norm(offset, axis=1)
        direction = offset / np.maximum(length, 1e-9)[:, None]
        limit = np.linalg.norm(skull(d, direction) - m.head_center, axis=1) + hh * 0.10
        angle = np.arccos(np.clip(direction[:, 2], -1, 1))
        inside = smoothstep(np.radians(40), np.radians(62), angle)
        scale = np.where(length > limit, 1 + (limit / np.maximum(length, 1e-9) - 1) * inside, 1)
        return m.head_center + offset * scale[:, None], (angle - np.radians(78)) * hh * 0.5
    _press_hair(d, move)
    d.pieces = [p for p in d.pieces if p.name != "ears"]


# body ------------------------------------------------------------------------------------------------------------------


@tool(
    "clothes", "gloves", **{**COLORS, "color": color("leather", "main colour")},
    length=number(0.92, 0.45, 1.0, "upper end on the arm: 1 wrist, 0.9 short, 0.6 long"),
    loose=number(0.3, 0, 1, "width, work gloves are wide"),
    fingerless=flag(False, "without finger tips"),
    hands=choice("both", ["both", "left", "right"], "which hand"),
    **PAINT,
)
def gloves(d: Dresser, s: dict, name: str) -> Piece:
    """Gloves from thin to work gloves, with or without fingers."""
    m, skin = d.m, d.skin
    arm = skin.attrs["arm"]
    wrist = np.exp(-((arm - 1.0) / 0.05) ** 2)
    heights = np.where(arm > 0.3, d.base_heights() * (arm < 0.98) + d.thick * (0.7 + 1.2 * s["loose"]) + 0.018 * d.u * s["loose"] * smoothstep(1.0, s["length"], arm) * (arm < 1.0) - wrist * 0, 0)
    side = {"both": 0, "left": 1, "right": -1}[s["hands"]]
    use = lambda g: np.where((g.verts[:, 0] * side >= 0) & (g.attrs["axial"] < 1.02), (g.attrs["arm"] - s["length"]) * m.arm_length, -FAR)
    distance = (lambda g: np.minimum(use(g), (1.33 - g.attrs["arm"]) * m.arm_length)) if s["fingerless"] else use
    mesh = d.trim(d.shell(heights), "sleeve", distance)
    d.remember(heights, distance(skin))
    piece = _piece(d, name, s, [d.finish(mesh, depth=0.012 * d.u)], kind="cloth")
    piece.detail = 0.8
    return piece


@tool(
    "clothes", "belt", **{**COLORS, "color": color("dark_brown", "main colour")},
    height=number(0.0, -0.2, 0.4, "0 sits on the waistband, + higher"),
    width=number(0.034, 0.012, 0.12, "width in metres"),
    buckle=choice("square", ["square", "round", "big", "none"], "buckle"),
    pouches=number(0, 0, 6, "small bags on the belt"),
    holster=flag(False, "tool bag on the right side"),
    sash=flag(False, "cloth belt with a knot and hanging ends"),
)
def belt(d: Dresser, s: dict, name: str) -> Piece:
    """Belt with buckle, tool belt with pouches, or a sash."""
    m, u = d.m, d.u
    y = getattr(d, "waist_y", float(m.torso_y(0.40))) + s["height"] * m.torso
    ring, hit = details.waist_ring(d, y, s["width"] * u, d.thick * 1.1, MAIN)
    parts, front = [ring], hit["points"][0] + [0, 0, d.thick * 1.1]
    weight = hit["weights"][0]
    x, up = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    if s["sash"]:
        spot = hit["points"][3] + hit["normals"][3] * d.thick * 1.5
        parts.append(_soft_blob(d, spot, 0.026 * u, hit["weights"][3]))
        for turn, long in ((0.5, 0.17), (-0.25, 0.13)):
            ys = np.linspace(spot[1], spot[1] - long * u, 7)
            path = np.stack([spot[0] + turn * 0.05 * u * np.linspace(0, 1, 7), ys, np.full(7, u)], 1)
            down = d.project(path, np.tile([0, 0, -1.0], (7, 1)), "body")
            z = np.where(down["hit"], down["points"][:, 2], spot[2])
            path[:, 2] = np.maximum(z, spot[2] - 0.02 * u) + d.thick
            parts.append(d.ribbon(path, np.tile([0, 0, 1.0], (7, 1)), np.tile(weight, (7, 1)), s["width"] * u * 0.9, d.thick, taper=np.linspace(0.6, 1.3, 7)))
    elif s["buckle"] != "none":
        size = s["width"] * u * (1.9 if s["buckle"] == "big" else 1.35)
        if s["buckle"] == "square":
            parts.append(details.box(d, front, x, up, (size * 1.15, size, d.thick * 1.6), weight, METAL))
            parts.append(details.box(d, front + [0, 0, d.thick * 0.6], x, up, (size * 0.75, size * 0.58, d.thick * 1.2), weight, MAIN))
        else:
            parts.append(d.knob(front, np.array([0, 0, 1.0]), weight, size * 0.62, d.thick * 1.6, METAL, 16))
    spots = [2.4, 28.6, 5.5, 25.5, 9, 23][: int(s["pouches"])]
    if s["holster"]:
        spots = [i for i in spots if abs(i - 24.5) > 2] + [24.5]
    for i in spots:
        k = int(round(i)) % 32
        n, big = hit["normals"][k], s["holster"] and i == 24.5
        size = (0.075 * u, 0.12 * u, 0.045 * u) if big else (0.060 * u, 0.066 * u, 0.036 * u)
        right = unit(np.cross(up, n))
        center = hit["points"][k] + n * size[2] * 0.55 - up * size[1] * 0.35
        parts.append(details.box(d, center, right, up, size, hit["weights"][k], POCKET, 0.35))
        parts.append(details.box(d, center + up * size[1] * 0.32 + n * size[2] * 0.12, right, up, (size[0] * 1.08, size[1] * 0.36, size[2] * 1.05), hit["weights"][k], MAIN, 0.3))
        parts.append(d.knob(center + up * size[1] * 0.22 + n * size[2] * 0.64, n, hit["weights"][k], 0.008 * u, d.thick * 0.7, METAL))
    return _piece(d, name, {**s, "pocket_color": s["trim_color"] or s["color"]}, parts)


def _soft_blob(d: Dresser, center: np.ndarray, size: float, weight: np.ndarray, zone: int = MAIN) -> Mesh:
    blob = _blob(d, center, size, zone)
    blob.attrs["w"] = np.tile(weight, (len(blob.verts), 1))
    return blob


@tool(
    "clothes", "scarf", **{**COLORS, "color": color("red", "main colour")},
    thick=number(1.0, 0.4, 2.0, "thickness"),
    ends=choice("front", ["front", "back", "none"], "hanging ends, none for a loop scarf"),
    length=number(0.5, 0.1, 1.2, "length of the ends"),
    **PAINT,
)
def scarf(d: Dresser, s: dict, name: str) -> Piece:
    """Scarf or loop around the neck."""
    m, u = d.m, d.u
    count, sides = 28, 9
    theta = np.arange(count) * 2 * np.pi / count
    y = m.neck_base + 0.012 * u
    neck = float(m.torso_section(np.array(1.0))["width"])
    fat = 0.030 * u * s["thick"] * (0.7 + 0.3 * m.girth)
    room = max((m.chin + 0.03 * m.head_height - y) / 2, fat * 0.8)
    rings = []
    for i, t in enumerate(theta):
        r = fat * (1 + 0.10 * np.sin(t * 5) + 0.18 * np.cos(t))
        out = np.array([np.sin(t), 0, np.cos(t)])
        center = out * (neck + fat * 0.75) + [0, y + fat * 0.35 - 0.012 * u * np.cos(t), float(m.torso_section(np.array(1.0))["center"])]
        a = np.arange(sides) * 2 * np.pi / sides
        rings.append(center + np.outer(np.cos(a) * r, out) + np.outer(np.sin(a) * np.minimum(r * 1.05, room), [0, 1.0, 0]))
    ring = grid(np.stack(rings).reshape(count, sides, 3), closed=True)
    base = (count - 1) * sides
    ring.add_faces(np.array([[base + k, base + (k + 1) % sides, (k + 1) % sides, k] for k in range(sides)]))
    ring = _outward(ring, np.stack([(r - r.mean(0)) for r in rings]).reshape(-1, 3))
    w = np.zeros((len(ring.verts), len(d.rig.bones)))
    w[:, d.rig.index("UpperChest")], w[:, d.rig.index("Neck")] = 0.6, 0.4
    ring.attrs["w"] = w
    parts = [d.sheet(ring)]
    if s["ends"] != "none":
        sign = 1 if s["ends"] == "front" else -1
        for x, long in ((0.030, s["length"]), (0.012, s["length"] * 0.8)):
            ys = np.linspace(y, y - long * m.torso, 10)
            path = np.stack([np.linspace(x, x * 1.6, 10) * u, ys, np.full(10, sign * u)], 1)
            hit = d.project(path, np.tile([0, 0, -float(sign)], (10, 1)), "body")
            points = hit["points"] + [0, 0, sign * d.thick * (1.6 if x < 0.02 else 0.6)]
            points[0, 2] = sign * (neck + fat)
            points[:, 2] = np.maximum(points[:, 2] * sign, np.linspace(neck + fat, 0, 10)) * sign
            parts.append(d.ribbon(points, np.tile([0, 0.1, float(sign)], (10, 1)), hit["weights"], 0.055 * u * s["thick"], d.thick * 1.6))
        parts.append(_soft_blob(d, np.array([0.022 * u, y - fat * 0.3, sign * (neck + fat * 1.4)]), fat * 1.05, w[0]))
    return _piece(d, name, s, parts)


@tool(
    "clothes", "tie", **{**COLORS, "color": color("dark_red", "main colour")},
    kind=choice("tie", ["tie", "bow", "loose", "neckerchief"], "long tie, bow tie, loosened tie or a small scarf"),
    length=number(0.60, 0.15, 0.9, "length on the torso"),
    width=number(1.0, 0.4, 2.0, "width"),
    **PAINT,
)
def tie(d: Dresser, s: dict, name: str) -> Piece:
    """Tie, bow tie or neckerchief. Put it after the shirt."""
    m, u = d.m, d.u
    y = m.neck_base - 0.012 * u - (0.035 * u if s["kind"] == "loose" else 0)
    spot = d.project(np.array([[0, y, u]]), np.array([[0, 0, -1.0]]), "body")
    center, n = spot["points"][0] + [0, 0, d.thick * 1.4], np.array([0, 0.15, 1.0])
    parts = []
    if s["kind"] == "bow":
        parts = _bow(d, center, unit(n), 0.050 * u * s["width"], "UpperChest")
    elif s["kind"] == "neckerchief":
        shape = lambda a, b: (a * smoothstep(-1.05, 1, b), b)
        parts.append(d.patch(shape, 0.12 * u * s["width"], 0.085 * u, center - [0, 0.045 * u, 0], np.array([0, 0, 1.0]), d.thick * 1.6, MAIN, rows=5, columns=7))
        parts.append(_soft_blob(d, center + [0, -0.004 * u, d.thick], 0.018 * u, spot["weights"][0]))
    else:
        ys = np.linspace(y, y - s["length"] * m.torso, 12)
        hit = d.project(np.stack([np.zeros(12), ys, np.full(12, u)], 1), np.tile([0, 0, -1.0], (12, 1)), "body")
        points = hit["points"] + [0, 0, d.thick * 1.2]
        for _ in range(2):
            points[1:-1, 2] = np.maximum(points[1:-1, 2], (points[:-2, 2] + points[2:, 2]) / 2)
        taper = np.interp(np.linspace(0, 1, 12), [0, 0.1, 0.85, 1], [0.45, 0.5, 1.0, 0.05])
        parts.append(d.ribbon(points, np.tile([0, 0, 1.0], (12, 1)), hit["weights"], 0.050 * u * s["width"], d.thick * 0.9, taper=taper))
        parts.append(details.box(d, center, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), (0.026 * u, 0.026 * u, 0.018 * u), spot["weights"][0], MAIN, 0.4))
    return _piece(d, name, s, parts)


@tool(
    "clothes", "bag", **{**COLORS, "color": color("olive", "main colour")},
    pocket_color=color(None, "outer pockets and flap"),
    kind=choice("backpack", ["backpack", "messenger", "small", "duffel"], "backpack, shoulder bag, small handbag or long sports bag on the back"),
    size=number(1.0, 0.5, 1.8, "size"),
    side=choice("left", ["left", "right"], "side of a shoulder bag"),
    **PAINT,
)
def bag(d: Dresser, s: dict, name: str) -> Piece:
    """Backpack or shoulder bag with straps."""
    m, u, size = d.m, d.u, s["size"] * d.u
    x, up = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    parts = []
    if s["kind"] in ("backpack", "duffel"):
        w, h, t = (0.150, 0.185, 0.085) if s["kind"] == "backpack" else (0.30, 0.10, 0.10)
        w, h, t = w * size * m.girth ** 0.5, h * size, t * size
        y = m.torso_y(0.86) - h / 2 if s["kind"] == "backpack" else m.torso_y(0.62)
        hit = d.project(np.array([[0, y + k * h * 0.4, -u] for k in (-1, 0, 1)]), np.tile([0, 0, 1.0], (3, 1)), "body")
        rear = hit["points"][:, 2].min()
        weight = np.zeros(len(d.rig.bones))
        weight[d.rig.index("UpperChest")], weight[d.rig.index("Chest")] = 0.6, 0.4
        center = np.array([0, y, rear - t * 0.48])
        parts.append(details.box(d, center, -x, up, (w, h, t), weight, MAIN, 0.55, 1))
        if s["kind"] == "backpack":
            parts.append(details.box(d, center + [0, -h * 0.20, -t * 0.42], -x, up, (w * 0.74, h * 0.42, t * 0.5), weight, POCKET, 0.5, 1))
            parts.append(details.box(d, center + [0, h * 0.34, -t * 0.10], -x, up, (w * 1.05, h * 0.40, t * 1.06), weight, POCKET, 0.5, 1))
            for side in (1, -1):
                parts.append(details.box(d, center + [side * w * 0.22, h * 0.10, -t * 0.62], -x, up, (0.018 * size, h * 0.42, 0.010 * size), weight, TRIM, 0.3))
                parts.append(details.shoulder_strap(d, side, (0.062 * u * m.girth, m.torso_y(0.42)), (0.055 * u * m.girth, m.torso_y(0.45)), 0.030 * u, d.thick * 1.3, TRIM, lift=d.thick * 0.3))
        else:
            parts.append(details.cross_strap(d, 1, 0.032 * u, d.thick * 1.1, 0.30, TRIM))
    else:
        side = 1 if s["side"] == "left" else -1
        w, h, t = (0.155, 0.115, 0.050) if s["kind"] == "messenger" else (0.090, 0.075, 0.040)
        w, h, t = w * size, h * size, t * size
        parts.append(details.cross_strap(d, side, (0.026 if s["kind"] == "messenger" else 0.014) * u, d.thick * 1.0, 0.10, TRIM))
        n = unit(np.array([side, 0, 0.12]))
        y = m.torso_y(0.06)
        reach = max(np.linalg.norm(d.project(np.array([n * u + [0, y + k * h * 0.4, 0]]), -n[None], p)["points"][0][[0, 2]]) for k in (-1, 0, 1) for p in ("body", "legs"))
        center = n * (reach + t * 0.5) + [0, y - h * 0.15, 0]
        right = unit(np.cross(up, n))
        weight = np.zeros(len(d.rig.bones))
        weight[d.rig.index("Hips")] = 1
        parts.append(details.box(d, center, right, up, (w, h, t), weight, MAIN, 0.4, 1))
        parts.append(details.box(d, center + up * h * 0.20 + n * t * 0.12, right, up, (w * 1.04, h * 0.64, t * 1.02), weight, POCKET, 0.35, 1))
        parts.append(d.knob(center + n * t * 0.62 - up * h * 0.02, n, weight, 0.011 * size, d.thick, METAL))
    return _piece(d, name, {**s, "trim_color": s["trim_color"] or "leather"}, parts)


@tool(
    "clothes", "jewelry", **{**COLORS, "color": color("gold", "main colour")},
    kind=choice("necklace", ["necklace", "chain", "pendant", "watch", "bracelet", "earrings", "hoops", "badge", "id_card"], "kind"),
    side=choice("left", ["left", "right", "both"], "side for watch and bracelet"),
    size=number(1.0, 0.4, 2.5, "size"),
)
def jewelry(d: Dresser, s: dict, name: str) -> Piece:
    """Necklace, watch, bracelet, earrings, badge."""
    m, u, kind, size = d.m, d.u, s["kind"], s["size"]
    sides = {"left": [1], "right": [-1], "both": [1, -1]}[s["side"]]
    parts = []
    if kind in ("necklace", "chain", "pendant", "id_card"):
        long = {"necklace": 0.10, "chain": 0.22, "pendant": 0.26, "id_card": 0.42}[kind]
        theta = np.arange(36) * 2 * np.pi / 36
        y = m.neck_base + 0.006 * u - long * m.torso * np.clip(np.cos(theta), 0, 1) ** 2.0
        hit = d.around(y, theta * 1.0)
        n = unit(hit["normals"] + [0, 0.3, 0])
        points = hit["points"] + n * d.thick * 0.4
        width = {"necklace": 0.009, "chain": 0.013, "pendant": 0.005, "id_card": 0.010}[kind] * size * u
        parts.append(d.ribbon(points, n, hit["weights"], width, width * 0.55, True))
        low = points[0] + [0, 0, d.thick]
        if kind == "pendant":
            parts.append(d.knob(low - [0, 0.014 * u * size, 0], np.array([0, 0, 1.0]), hit["weights"][0], 0.017 * u * size, d.thick, DETAIL if s["detail_color"] else MAIN, 12))
        if kind == "id_card":
            parts.append(details.box(d, low - [0, 0.030 * u * size, 0], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), (0.040 * u * size, 0.055 * u * size, 0.005 * u), hit["weights"][0], DETAIL, 0.2))
    elif kind in ("watch", "bracelet"):
        for side in sides:
            ring = details.limb_ring(d, "arm", side, 0.93)
            width = 0.017 * u * size
            parts.append(d.ribbon(ring["points"], ring["normals"], ring["weights"], width, d.thick * 0.9, True, MAIN))
            if kind == "watch":
                top = int(np.argmax(ring["normals"][:, 1]))
                at = ring["points"][top] + ring["normals"][top] * d.thick * 0.8
                parts.append(d.knob(at, ring["normals"][top], ring["weights"][top], 0.017 * u * size, d.thick * 1.3, METAL, 14))
                parts.append(d.knob(at + ring["normals"][top] * d.thick * 0.8, ring["normals"][top], ring["weights"][top], 0.013 * u * size, d.thick * 0.8, DETAIL, 14))
    elif kind in ("earrings", "hoops"):
        hh = m.head_height
        for side in (1, -1):
            at = np.array([side * (0.5 * hh * m.head["width"] + 0.035 * hh), m.head_y(d.figure["ears"]["height"] - 0.10 * d.figure["ears"]["size"]), m.head_center[2] - 0.02 * hh])
            if kind == "earrings":
                parts.append(_blob(d, at, 0.026 * hh * size, MAIN))
            else:
                a = np.arange(16) * 2 * np.pi / 16
                points = at + np.stack([a * 0, np.cos(a) - 1, np.sin(a)], 1) * 0.055 * hh * size
                parts.append(d.ribbon(points, np.stack([a * 0, np.cos(a), np.sin(a)], 1), np.tile(_head_weight(d), (16, 1)), 0.012 * hh, 0.012 * hh, True))
    else:
        hit = d.project(np.array([[0.05 * u * m.girth, m.torso_y(0.76), u]]), np.array([[0, 0, -1.0]]))
        parts.append(d.knob(hit["points"][0], hit["normals"][0], hit["weights"][0], 0.024 * u * size, d.thick * 1.4, MAIN, 6))
        parts.append(d.knob(hit["points"][0] + hit["normals"][0] * d.thick, hit["normals"][0], hit["weights"][0], 0.012 * u * size, d.thick, DETAIL, 10))
    return _piece(d, name, {"detail_color": "white", **{k: v for k, v in s.items() if v is not None}}, parts)


# cloth that hangs free ---------------------------------------------------------------------------------------------------


def _drape(d: Dresser, theta: np.ndarray, y: np.ndarray, flare: float, gap: float) -> tuple[np.ndarray, np.ndarray]:
    """A sheet that hangs around everything that is worn. Returns points (rows, columns) and weights."""
    m = d.m
    cloud = np.concatenate([d.skin.verts[(d.skin.attrs["arm"] < 0.02) & (d.skin.attrs["axial"] < 1.02)]] + [p.mesh.verts[p.mesh.attrs["arm"] < 0.02] for p in d.pieces if p.kind == "cloth"])
    center = np.array([0, 0, float(m.torso_section(np.array(0.3))["center"])])
    r = np.stack([d._support(cloud, theta, value, center, 0.03 * d.u) for value in y]) + gap
    for i in range(1, len(y)):
        r[i] = np.maximum(r[i], r[i - 1] + (y[i - 1] - y[i]) * flare)
    points = center + np.stack([np.sin(theta) * r, np.broadcast_to(y[:, None], r.shape), np.cos(theta) * r], -1)
    flat = points.reshape(-1, 3)
    upper = d.around(np.maximum(flat[:, 1], m.torso_y(0.12)), np.tile(theta, len(y)))["weights"]
    low = smoothstep(m.torso_y(0.20), m.torso_y(0.0), flat[:, 1])[:, None]
    return points, upper * (1 - low) + d._leg_weights(flat) * low


@tool(
    "clothes", "apron", **{**COLORS, "color": color("white", "main colour")},
    pocket_color=color(None, "pocket"),
    length=number(1.8, 1.1, 2.9, "lower end: 1 crotch, 2 knee"),
    bib=number(0.8, 0, 1, "height of the upper part, 0 for a waist apron"),
    pocket=flag(True, "large pocket"),
    **PAINT,
)
def apron(d: Dresser, s: dict, name: str) -> Piece:
    """Apron for cooks, sellers and craftsmen."""
    m, u = d.m, d.u
    waist = m.torso_y(0.46)
    top = waist + (m.torso_y(0.82) - waist) * s["bib"]
    rows = np.r_[np.linspace(top, waist, 5)[:-1] if s["bib"] else [], np.linspace(waist, d.height_of(s["length"]), 8)]
    share = np.linspace(-1, 1, 15)
    points, weights = _drape(d, share * np.radians(82), rows, 0.10, d.thick * 0.8)
    if s["bib"]:
        for i, y in enumerate(rows):
            narrow = 1 - 0.55 * smoothstep(waist, waist + (top - waist) * 0.6, y)
            limit = np.interp(share * narrow, share, np.arange(15))
            points[i] = np.stack([np.interp(limit, np.arange(15), points[i, :, k]) for k in range(3)], 1)
    corner = smoothstep(rows[-1] + 0.05 * u, rows[-1], rows)
    points[..., 1] += np.outer(corner, np.abs(share) ** 6) * 0.03 * u
    sheet = grid(points)
    sheet.attrs["w"] = weights
    n = np.tile(np.stack([np.sin(share), share * 0, np.cos(share)], 1), (len(rows), 1))
    parts = [d.sheet(solidify(_outward(sheet, n), d.thick * 0.9))]
    ring, _ = details.waist_ring(d, waist, 0.018 * u, d.thick * 1.1, TRIM)
    parts.append(ring)
    if s["bib"]:
        half = abs(points[0, -1, 0]) * 0.9
        for side in (1, -1):
            parts.append(details.shoulder_strap(d, side, (half, top - 0.01 * u), (half * 0.7, m.torso_y(0.90)), 0.016 * u, d.thick * 0.7, TRIM))
    if s["pocket"]:
        piece = Piece("apron_base", parts[0], "cloth")
        d.pieces.append(piece)
        parts.append(d.patch(lambda a, b: (a, b), 0.12 * u * m.girth, 0.075 * u, (0, m.torso_y(0.16), 0), np.array([0, 0, 1.0]), d.thick * 0.9, rows=4, columns=7))
        d.pieces.pop()
    return _piece(d, name, s, parts, kind="cloth")


@tool(
    "clothes", "cape", **{**COLORS, "color": color("dark_red", "main colour")},
    length=number(2.3, 0, 3.1, "lower end: 1 crotch, 2 knee, 3 ankle"),
    flare=number(0.35, 0, 1.2, "gets wider towards the bottom"),
    around=number(0.5, 0.25, 0.92, "how much of the body it covers, 0.5 back only, 0.9 closed in front"),
    folds=number(0.5, 0, 1, "depth of the folds"),
    **PAINT,
)
def cape(d: Dresser, s: dict, name: str) -> Piece:
    """Cape or poncho that hangs from the shoulders."""
    m, u = d.m, d.u
    share = np.linspace(-1, 1, 33)
    theta = np.pi + share * np.pi * s["around"]
    rows = np.linspace(m.torso_y(0.97), d.height_of(s["length"]), 12)
    points, weights = _drape(d, theta, rows, s["flare"] * 0.5, d.thick * 1.5)
    shoulder = smoothstep(m.torso_y(0.75), m.torso_y(0.98), rows)[:, None]
    neck = float(m.torso_section(np.array(1.0))["width"]) + 0.015 * u
    out = np.stack([np.sin(theta), theta * 0, np.cos(theta)], 1)
    depth = np.linspace(0, 1, 12) ** 1.1
    points = points + out * (np.outer(depth, np.cos(share * 9 * np.pi)) * s["folds"] * 0.020 * u)[..., None]
    collar = np.stack([out * neck + [0, m.neck_base + 0.006 * u, 0], out * (neck + 0.030 * u) + [0, m.neck_base - 0.006 * u, 0]])
    edge = d.around(np.full(33, m.torso_y(0.96)), theta)
    points = np.concatenate([collar, points])
    points[2:, :, :] = points[2:, :, :] * 1.0
    sheet = grid(points)
    sheet.attrs["w"] = np.concatenate([edge["weights"], edge["weights"], weights])
    sheet = _outward(sheet, np.tile(out, (len(points), 1)))
    front = d.project(np.array([[0, m.neck_base - 0.012 * u, u]]), np.array([[0, 0, -1.0]]))
    parts = [d.sheet(solidify(sheet, d.thick))]
    if s["around"] < 0.9:
        parts.append(details.cuff_neck(d, neck + 0.008 * u, m.neck_base, 0.014 * u) if hasattr(details, "cuff_neck") else None)
        parts.append(d.knob(front["points"][0] + [0, 0.004 * u, d.thick], np.array([0, 0, 1.0]), front["weights"][0], 0.017 * u, d.thick * 1.6, METAL, 10))
    return _piece(d, name, s, parts, kind="cloth", crease=70)


# things in the hand ------------------------------------------------------------------------------------------------------

ROD, BOX, BALL = "rod", "box", "ball"
W, M, D, T = MAIN, METAL, DETAIL, TRIM
PROPS = {
    # along the stick (z, + is the thumb side), sizes relative to the body height unit. rod: from, to, radius from, radius to. box: center (side, out, z), size (side, out, z)
    "hoe": [(ROD, -0.62, 0.55, 0.013, 0.012, W), (BOX, (0, 0.045, 0.55), (0.10, 0.10, 0.012), M), (BOX, (0, 0, 0.545), (0.03, 0.03, 0.045), M)],
    "shovel": [(ROD, -0.50, 0.42, 0.013, 0.012, W), (BOX, (0, 0, 0.53), (0.13, 0.018, 0.19), M), (ROD, 0.38, 0.47, 0.017, 0.017, M)],
    "pitchfork": [(ROD, -0.55, 0.45, 0.013, 0.012, W), (BOX, (0, 0, 0.46), (0.12, 0.016, 0.016), M)] + [(BOX, (x, 0, 0.55), (0.010, 0.012, 0.18), M) for x in (-0.055, -0.018, 0.018, 0.055)],
    "rake": [(ROD, -0.60, 0.52, 0.012, 0.012, W), (BOX, (0, 0, 0.53), (0.19, 0.016, 0.018), M)] + [(BOX, (x, 0.028, 0.53), (0.009, 0.05, 0.009), M) for x in np.linspace(-0.085, 0.085, 7)],
    "broom": [(ROD, -0.55, 0.42, 0.011, 0.011, W), (ROD, 0.40, 0.46, 0.022, 0.034, T), (ROD, 0.46, 0.60, 0.036, 0.062, D)],
    "axe": [(ROD, -0.14, 0.30, 0.014, 0.012, W), (BOX, (0, 0.045, 0.27), (0.018, 0.12, 0.085), M)],
    "hammer": [(ROD, -0.08, 0.17, 0.013, 0.011, W), (BOX, (0, 0.012, 0.185), (0.036, 0.11, 0.036), M)],
    "wrench": [(BOX, (0, 0, 0.05), (0.014, 0.028, 0.24), M), (BOX, (0, 0.022, 0.19), (0.018, 0.026, 0.05), M), (BOX, (0, -0.022, 0.19), (0.018, 0.026, 0.05), M), (BOX, (0, 0, 0.165), (0.018, 0.06, 0.03), M)],
    "crowbar": [(ROD, -0.10, 0.30, 0.010, 0.010, W), (BOX, (0, 0.022, 0.305), (0.020, 0.062, 0.018), W), (BOX, (0, 0.050, 0.285), (0.026, 0.016, 0.042), W), (BOX, (0, 0, -0.12), (0.028, 0.012, 0.05), W)],
    "bat": [(ROD, -0.09, 0.05, 0.012, 0.013, T), (ROD, 0.05, 0.40, 0.013, 0.032, W), (ROD, -0.105, -0.09, 0.020, 0.020, W)],
    "sword": [(ROD, -0.06, 0.05, 0.013, 0.013, T), (BOX, (0, 0, 0.06), (0.022, 0.13, 0.020), M), (BOX, (0, 0, 0.29), (0.012, 0.045, 0.46), D), (BALL, (0, 0, -0.07), 0.021, M)],
    "flashlight": [(ROD, -0.06, 0.09, 0.019, 0.019, W), (ROD, 0.09, 0.14, 0.019, 0.034, W), (ROD, 0.14, 0.145, 0.030, 0.028, D)],
    "lollipop": [(ROD, -0.05, 0.10, 0.005, 0.005, D), (BALL, (0, 0, 0.14), 0.045, W)],
    "umbrella": [(ROD, -0.12, 0.62, 0.008, 0.008, T), (ROD, 0.42, 0.52, 0.34, 0.22, W), (ROD, 0.52, 0.58, 0.22, 0.02, W)],
    "book": [(BOX, (0, 0.045, 0.02), (0.034, 0.115, 0.155), W), (BOX, (0, 0.050, 0.02), (0.026, 0.112, 0.145), D)],
    "phone": [(BOX, (0, 0.02, 0.05), (0.010, 0.058, 0.115), W), (BOX, (-0.004, 0.02, 0.05), (0.006, 0.048, 0.098), D)],
    "cup": [(ROD, -0.045, 0.055, 0.030, 0.038, W), (ROD, 0.055, 0.060, 0.033, 0.030, D)],
    "bottle": [(ROD, -0.07, 0.07, 0.030, 0.030, W), (ROD, 0.07, 0.11, 0.030, 0.012, W), (ROD, 0.11, 0.145, 0.012, 0.012, W), (ROD, -0.03, 0.035, 0.0315, 0.0315, D), (ROD, 0.145, 0.158, 0.015, 0.015, M)],
    "spray_can": [(ROD, -0.075, 0.07, 0.028, 0.028, W), (ROD, 0.07, 0.085, 0.028, 0.016, M), (ROD, 0.085, 0.105, 0.012, 0.012, D)],
    "magnifier": [(ROD, -0.08, 0.06, 0.012, 0.011, W), (BALL, (0, 0, 0.115), (0.010, 0.056, 0.056), M), (BALL, (0, 0, 0.115), (0.013, 0.046, 0.046), D)],
    "key": [(ROD, -0.02, 0.09, 0.006, 0.006, W), (BALL, (0, 0, -0.045), (0.008, 0.028, 0.028), W), (BOX, (0, 0.014, 0.08), (0.008, 0.024, 0.012), W), (BOX, (0, 0.012, 0.058), (0.008, 0.018, 0.010), W)],
    "money": [(BOX, (0, 0.02, 0.02), (0.028, 0.060, 0.125), W), (BOX, (0, 0.02, 0.02), (0.031, 0.062, 0.028), D)],
}
HANGING = {
    # hangs down from the closed hand: (side, out, z) with out pointing down
    "skateboard": [(BOX, (0.034, 0.055, 0), (0.016, 0.130, 0.420), W), (BOX, (0.046, 0.055, 0), (0.008, 0.126, 0.412), T)]
    + [(BOX, (0.014, 0.055, z), (0.026, 0.080, 0.022), M) for z in (-0.13, 0.13)] + [(BALL, (0.002, y, z), 0.021, D) for y in (0.008, 0.102) for z in (-0.13, 0.13)],
    "briefcase": [(BOX, (0, 0.105, 0), (0.060, 0.155, 0.225), W), (BOX, (0, 0.012, 0), (0.016, 0.016, 0.080), T), (BOX, (0, 0.026, 0.036), (0.014, 0.034, 0.012), T), (BOX, (0, 0.026, -0.036), (0.014, 0.034, 0.012), T), (BOX, (0.032, 0.060, 0.06), (0.008, 0.022, 0.026), M), (BOX, (0.032, 0.060, -0.06), (0.008, 0.022, 0.026), M)],
    "toolbox": [(BOX, (0, 0.115, 0), (0.105, 0.110, 0.225), W), (BOX, (0, 0.066, 0), (0.110, 0.030, 0.232), D), (BOX, (0, 0.012, 0), (0.018, 0.018, 0.110), T), (BOX, (0, 0.034, 0.050), (0.014, 0.050, 0.014), T), (BOX, (0, 0.034, -0.050), (0.014, 0.050, 0.014), T)],
    "shopping_bag": [(BOX, (0, 0.150, 0), (0.080, 0.190, 0.140), W), (BOX, (0, 0.034, 0.030), (0.006, 0.060, 0.008), T), (BOX, (0, 0.034, -0.030), (0.006, 0.060, 0.008), T), (BOX, (0, 0.006, 0), (0.006, 0.010, 0.068), T)],
    "bucket": [("cone", 0.075, 0.205, 0.075, 0.056, W), ("cone", 0.068, 0.082, 0.080, 0.080, T), (BOX, (0, 0.006, 0), (0.010, 0.012, 0.060), M), (BOX, (0, 0.042, 0.052), (0.007, 0.080, 0.007), M), (BOX, (0, 0.042, -0.052), (0.007, 0.080, 0.007), M)],
    "lantern": [("cone", 0.050, 0.066, 0.030, 0.050, W), ("cone", 0.066, 0.150, 0.042, 0.042, D), ("cone", 0.150, 0.172, 0.052, 0.052, W), (BOX, (0, 0.006, 0), (0.008, 0.010, 0.045), M), (BOX, (0, 0.030, 0.022), (0.006, 0.050, 0.006), M), (BOX, (0, 0.030, -0.022), (0.006, 0.050, 0.006), M)],
    "basket": [("cone", 0.105, 0.190, 0.105, 0.080, W), ("cone", 0.098, 0.114, 0.112, 0.112, T), (BOX, (0, 0.006, 0), (0.016, 0.014, 0.080), T), (BOX, (0, 0.055, 0.062), (0.014, 0.105, 0.012), T), (BOX, (0, 0.055, -0.062), (0.014, 0.105, 0.012), T)],
}
PROP_COLORS = {
    "skateboard": ("orange", "charcoal", "steel", "white"),
    "hoe": ("camel", None, "steel", "steel"), "shovel": ("camel", None, "steel", "steel"), "pitchfork": ("camel", None, "steel", "steel"), "rake": ("camel", None, "steel", "steel"), "broom": ("camel", "red", "steel", "straw"),
    "axe": ("camel", None, "steel", "steel"), "hammer": ("camel", None, "steel", "steel"), "wrench": ("steel", None, "steel", "steel"), "crowbar": ("dark_red", None, "steel", "steel"), "bat": ("camel", "charcoal", "steel", "steel"),
    "sword": ("brown", "leather", "brass", "silver"), "flashlight": ("charcoal", None, "steel", "yellow light"), "lollipop": ("hot_pink", None, "steel", "white"), "umbrella": ("red", "charcoal", "steel", "white"),
    "book": ("dark_red", None, "brass", "cream"), "phone": ("charcoal", None, "steel", "sky"), "cup": ("white", None, "steel", "dark_brown"), "bottle": ("dark_green", None, "brass", "cream"), "spray_can": ("teal", None, "steel", "white"),
    "magnifier": ("brown", None, "brass", "glass"), "key": ("gold", None, "gold", "gold"), "money": ("sage", None, "gold", "cream"),
    "briefcase": ("brown", "dark_brown", "brass", "brass"), "toolbox": ("red", "charcoal", "steel", "dark_red"), "shopping_bag": ("tan", "brown", "steel", "white"), "bucket": ("steel", "silver", "dark_gray", "steel"),
    "lantern": ("charcoal", "charcoal", "steel", "yellow light"), "basket": ("tan", "camel", "tan", "tan"),
}


@tool(
    "clothes", "held", **{**COLORS, "color": color(None, "main colour, nothing takes the usual colour"), "metal_color": color(None, "metal parts")},
    item=choice("hoe", [*PROPS, *HANGING], "what is held"),
    hand=choice("right", ["right", "left"], "which hand of the figure"),
    size=number(1.0, 0.4, 2.0, "size"),
    slide=number(0.0, -0.5, 0.5, "moves a stick through the hand"),
)
def held(d: Dresser, s: dict, name: str) -> Piece:
    """Tools and things in the hand. The fingers close around it and the pose `hold` fits."""
    m, u, item = d.m, d.u * s["size"], s["item"]
    side = 1 if s["hand"] == "left" else -1
    label = "Left" if side == 1 else "Right"
    axis, front = m.arm_direction * [side, 1, 1], np.array([0, 0, 1.0])
    palm = np.array([axis[1] * side, -axis[0] * side, 0.0]) if side == 1 else np.array([axis[1] * -1, axis[0] * 1, 0.0])
    palm = palm if palm[1] < 0 else -palm
    wrist = m.arm_center(np.array(1.0)) * [side, 1, 1]
    grip = wrist + axis * m.hand * 0.60 + palm * m.hand * 0.26
    hanging = item in HANGING
    d.grips = {**getattr(d, "grips", {}), s["hand"]: "hanging" if hanging else "stick"}

    bone = f"{label}Prop"
    if bone not in d.rig.names:
        d.add_bone(bone, f"{label}Hand", grip, grip + front * 0.1 * d.u)
    place = lambda p: grip + palm * p[0] * u + axis * p[1] * u + front * (p[2] + (0 if hanging else s["slide"])) * u

    parts = []
    for shape in (HANGING if hanging else PROPS)[item]:
        kind, zone = shape[0], shape[-1]
        if kind in (ROD, "cone"):
            a0, a1, r0, r1 = shape[1:5]
            a = np.arange(10) * 2 * np.pi / 10
            along = np.linspace(a0, a1, max(2, int(abs(a1 - a0) / 0.12) + 2))
            if kind == ROD:
                rings = [place((0, 0, t)) + (np.outer(np.cos(a), palm) + np.outer(np.sin(a), axis)) * np.interp(t, [a0, a1], [r0, r1]) * u for t in along]
            else:
                rings = [place((0, t, 0)) + (np.outer(np.cos(a), palm) + np.outer(np.sin(a), front)) * np.interp(t, [a0, a1], [r0, r1]) * u for t in along]
            part = d.sheet(_outward_from(tube(rings, "cap", "cap"), np.mean(rings, (0, 1))), zone, bone)
        elif kind == BOX:
            size = np.array(shape[2]) * u
            w = np.zeros(len(d.rig.bones))
            w[d.rig.index(bone)] = 1
            part = details.box(d, place(shape[1]), palm, axis, (size[0], size[1], size[2]), w, zone, 0.3)
            part = _outward_from(part, place(shape[1]))
        else:
            size = np.array(shape[2]) * u * np.ones(3)
            part = _blob(d, np.zeros(3), 1.0, zone, bone, detail=12)
            part.verts = place(shape[1]) + part.verts @ np.stack([palm * size[0], axis * size[1], front * size[2]])
            part = _outward_from(part, place(shape[1]))
        parts.append(part)
    usual = dict(zip(("color", "trim_color", "metal_color", "detail_color"), PROP_COLORS[item]))
    return _piece(d, name, {**s, **{k: s.get(k) or v for k, v in usual.items()}}, parts, kind="prop")
