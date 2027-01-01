"""Main garments: tops, trousers, skirts. Dresses, coats, hoodies and overalls are settings of these."""

from __future__ import annotations

import numpy as np

from ..core.math3d import smoothstep, unit
from ..core.mesh import merge
from ..core.registry import choice, color, flag, items, number, tool
from . import details
from .dresser import COLLAR, DETAIL, FAR, MAIN, METAL, PELVIS, POCKET, TRIM, Dresser, Piece

COLORS = dict(
    color=color("white", "main colour"),
    sleeve_color=color(None, "sleeves, if different"),
    trim_color=color(None, "cuffs, hem and neck border"),
    collar_color=color(None, "collar, lapels, hood"),
    detail_color=color(None, "buttons, cords, zip"),
    pocket_color=color(None, "pockets"),
    lining=color(None, "inside"),
)
PAINT = dict(paint=items("list of patterns and prints on top, see `describe paint`"))


def palette(s: dict) -> dict:
    return {k: s.get(k) for k in COLORS if s.get(k)}


@tool(
    "clothes", "top", **COLORS,
    length=number(0.85, -1, 3.2, "lower end: -1 under the chest, 0 waist, 1 crotch, 2 knee, 3 ankle"),
    fit=number(0.45, 0, 1, "0 tight like sportswear, 0.4 normal, 1 baggy and straight"),
    flare=number(0.0, 0, 1.2, "gets wider towards the bottom, A-line or bell"),
    flare_from=number(0.55, 0.1, 0.8, "height on the torso where the flare begins"),
    waist=number(0.0, 0, 1, "pulled in at the waist"),
    gather=number(0.0, 0, 1, "elastic hem with cloth bulging above, for hoodies and bombers"),
    pleats=number(0, 0, 24, "number of folds in the lower part"),
    pleat_depth=number(0.5, 0, 1, "depth of these folds"),
    sleeves=number(0.42, 0, 1, "0 none, 0.4 short, 0.5 elbow, 1 to the wrist"),
    sleeve_fit=number(0.4, 0, 1.5, "width of the sleeves"),
    sleeve_flare=number(0.0, 0, 1.5, "sleeves open towards the end"),
    puff=number(0.0, 0, 1, "puffed shoulders"),
    cuff=choice("none", ["none", "rib", "rolled", "band"], "end of the sleeves"),
    neck=choice("crew", ["crew", "v", "scoop", "wide", "high", "tank", "strapless"], "shape of the neckline"),
    neck_depth=number(0.35, 0, 1, "how low the neckline goes"),
    collar=choice("none", ["none", "shirt", "stand", "lapel", "hood", "hood_up"], "collar"),
    collar_size=number(1.0, 0.4, 2.2, "size of the collar or hood"),
    open=number(0.0, 0, 1, "open front: 0 closed, 0.2 slightly, 1 wide open"),
    close=choice("none", ["none", "buttons", "zip"], "visible closing on the front"),
    buttons=number(5, 1, 9, "number of buttons"),
    pocket=choice("none", ["none", "chest", "two_chest", "kangaroo", "hips"], "pockets"),
    cords=flag(False, "strings at the neck"),
    tucked=flag(False, "worn inside the trousers or skirt"),
    **PAINT,
)
def top(d: Dresser, s: dict, name: str) -> Piece:
    """Everything for the upper body: shirt, sweater, hoodie, jacket, coat, vest, dress."""
    m, u = d.m, d.u
    skin = d.skin
    axial, arm = skin.attrs["axial"], skin.attrs["arm"]
    end = d.height_of(s["length"])
    if s["tucked"]:
        end = max(end, m.torso_y(PELVIS + 0.02))
    hem_axial = (end - m.crotch) / m.torso
    base = d.base_heights()
    open_front = s["open"] > 0

    torso = d.hang(base, s["fit"], s["flare"], s["flare_from"], s["waist"], hem_axial if s["gather"] else None, s["gather"])
    ease = 0.020 * u * s["sleeve_fit"] * d.m.girth
    along = np.clip(arm, 0, 1.1)
    stop = max(s["sleeves"] * 0.95, 0.02)
    sleeve = base + d.thick + ease * smoothstep(-0.05, 0.12, arm) + 0.055 * u * s["sleeve_flare"] * smoothstep(0.1 * stop, stop, along)
    sleeve += 0.040 * u * s["puff"] * np.exp(-((along - 0.10) / 0.11) ** 2)
    if s["cuff"] == "rib":
        before = (stop - along) * m.arm_length / (0.06 * u)
        sleeve += 0.012 * u * np.exp(-((before - 1.0) / 0.6) ** 2)
        sleeve = np.where(along > 0, sleeve * (1 - 0.72 * np.exp(-(np.maximum(before, 0) / 0.5) ** 2)) + (base + d.thick) * 0.72 * np.exp(-(np.maximum(before, 0) / 0.5) ** 2), sleeve)
    share = smoothstep(-0.13, 0.05, arm)
    armpit = 1 - 0.55 * np.exp(-((arm + 0.02) / 0.09) ** 2) * (axial < 0.75)
    heights = torso * (1 - share) * (armpit + (1 - armpit) * 0.4) + sleeve * share
    collar_zone = smoothstep(0.86, 0.97, axial) * (arm <= 0)
    heights = heights * (1 - collar_zone) + (base + d.thick) * collar_zone
    heights = np.maximum(d.smooth_heights(heights, 1), base + d.thick)

    mesh = d.shell(heights, base + d.thick * 0.8)
    heights = mesh.attrs["height"].copy()
    down = max(hem_axial, PELVIS)
    mesh = d.trim(mesh, "hem", lambda g: (g.attrs["axial"] - down) * m.torso)
    mesh = d.trim(mesh, "neck", lambda g: _neckline(d, g, s))
    if hem_axial < PELVIS:
        mesh = d.extend(mesh, end, s["flare"], int(s["pleats"]), s["pleat_depth"], narrow=0.35 * s["gather"] + 0.10 * (1 - s["fit"]))
        mesh.attrs["to_hem"] = np.where(mesh.attrs["arm"] <= 0.02, np.maximum(mesh.verts[:, 1] - end, 0), FAR)
    if s["neck"] == "strapless":
        mesh = d.trim(mesh, "sleeve", lambda g: (-0.02 - g.attrs["arm"]) * m.arm_length)
    elif s["sleeves"] < 0.03 or s["neck"] == "tank":
        inset, reach = (0.024, 0.80) if s["neck"] == "tank" else (0.004, 0.93)
        mesh = d.trim(mesh, "sleeve", lambda g: _armhole(d, g, inset, reach))
    else:
        mesh = d.trim(mesh, "sleeve", lambda g: (stop - g.attrs["arm"]) * m.arm_length)
    if open_front:
        mesh = d.trim(mesh, "front", lambda g: _opening(d, g, s, end), snap=0.0)

    legs = skin.attrs["leg"] > 0
    sleeve_line = _armhole(d, skin, inset, reach) if s["neck"] != "strapless" and (s["sleeves"] < 0.03 or s["neck"] == "tank") else (stop - arm) * m.arm_length
    d.remember(heights, np.minimum.reduce([np.where(legs, -FAR, (axial - down) * m.torso + (0.06 * u if hem_axial < PELVIS else 0)), _neckline(d, skin, s), sleeve_line, _opening(d, skin, s, end) if open_front else np.full(len(axial), FAR)]))
    if hem_axial < PELVIS and not open_front:
        d.hide_legs(end)
    raw = mesh.copy()
    piece = Piece(name, d.finish(mesh), "cloth", palette(s), s["paint"])
    piece.look = {"hood_up": s["collar"] == "hood_up", "rib_hem": s["gather"] > 0, "rib_cuff": s["cuff"] == "rib", "band_cuff": s["cuff"] == "band", "close": s["close"], "open": open_front, "buttons": int(s["buttons"])}
    d.pieces.append(piece)

    parts = [piece.mesh, *_details(d, raw, s, end)]
    piece.mesh = merge(parts)
    return piece


def _neckline(d: Dresser, g, s: dict) -> np.ndarray:
    m, u = d.m, d.u
    axial, x, y, z = g.attrs["axial"], g.verts[:, 0], g.verts[:, 1], g.verts[:, 2]
    if s["neck"] == "high":
        return (1.10 - axial) * m.torso
    if s["neck"] == "strapless":
        return (0.74 - axial) * m.torso
    theta = d.angle(g.verts)
    front = np.maximum(np.cos(theta), 0)
    deep = s["neck_depth"]
    drop = {"crew": 0.12 * deep, "v": 0.02, "scoop": 0.06 + 0.42 * deep, "wide": 0.05 + 0.10 * deep, "tank": 0.10 + 0.38 * deep}[s["neck"]]
    side = {"crew": -0.035, "v": -0.015, "scoop": 0.020, "wide": 0.050, "tank": -0.020}[s["neck"]]
    back = {"crew": -0.030, "v": -0.015, "scoop": 0.04, "wide": 0.04, "tank": 0.09}[s["neck"]]
    power = {"crew": 2.0, "tank": 3.2}.get(s["neck"], 1.6)
    border = 0.985 - side - np.where(np.cos(theta) > 0, (drop - side) * front ** power, (back - side) * np.maximum(-np.cos(theta), 0) ** 2)
    distance = (border - axial) * m.torso
    if s["neck"] == "v":
        low = m.torso_y(0.93 - 0.42 * deep)
        slope = 0.40 + 0.12 * (1 - deep)
        cut_v = (np.abs(x) - slope * (y - low)) * 0.9
        distance = np.where((z > 0) & (axial > 0.4) & (g.attrs["arm"] <= 0.0), np.minimum(distance, cut_v), distance)
    return distance


def _armhole(d: Dresser, g, inset: float, reach: float) -> np.ndarray:
    """Distance to the edge of a sleeveless garment. Over the shoulder it runs at a fixed width, below it follows the arm."""
    m = d.m
    below = (-inset - g.attrs["arm"]) * m.arm_length
    above = m.shoulder[0] * reach - np.abs(g.verts[:, 0])
    share = smoothstep(0.62, 0.90, g.attrs["axial"]) * smoothstep(0.24, 0.02, g.attrs["arm"])
    return below * (1 - share) + above * share


def _opening(d: Dresser, g, s: dict, end: float) -> np.ndarray:
    m, u = d.m, d.u
    x, y, z = g.verts.T
    top_y = m.torso_y(0.98)
    height = np.clip((y - end) / (top_y - end), 0, 1)
    if s["collar"] == "lapel":
        button = np.clip((y - m.torso_y(0.46)) / (top_y - m.torso_y(0.46)), 0, 1)
        below = np.clip((m.torso_y(0.46) - y) / max(m.torso_y(0.46) - end, 1e-6), 0, 1)
        gap = 0.003 + 0.055 * button * (0.5 + s["open"]) + 0.045 * s["open"] * below
    else:
        gap = 0.004 + s["open"] * (0.075 + 0.020 * np.cos(height * np.pi * 2))
    return np.where((z > 0) & (g.attrs["axial"] < 1.05), np.abs(x) - gap * u, FAR)


def _details(d: Dresser, raw, s: dict, end: float) -> list:
    m, u, parts = d.m, d.u, []
    size = s["collar_size"]
    if s["collar"] == "shirt":
        parts.append(details.shirt_collar(d, raw, size, 0.25 if s["neck"] in ("v", "scoop") else 1.0))
    if s["collar"] == "stand":
        parts.append(details.stand_collar(d, raw, size))
    if s["collar"] == "lapel":
        parts.append(details.shirt_collar(d, raw, size * 1.15, 0.2, 1.5))
        parts += details.lapels(d, raw, size, m.torso_y(0.47))
    if s["collar"] == "hood":
        parts.append(details.hood_down(d, raw, size))
    if s["collar"] == "hood_up":
        d.hood = {"edge": details.border(d, raw, "neck"), "size": size}
    if s["neck"] == "high":
        theta = np.arange(20) * 2 * np.pi / 20
        ring = d.around(m.neck_base + (m.chin - m.neck_base) * 0.42, theta)
        parts.append(d.ribbon(ring["points"], ring["normals"], ring["weights"], 0.030 * u, d.thick * 1.3, True, COLLAR))
    if s["cords"]:
        parts += details.cords(d, raw, 1.0)
    if s["cuff"] == "rolled" and s["sleeves"] > 0.05:
        for side in (1, -1):
            parts.append(details.cuff(d, "arm", side, s["sleeves"] * 0.95 - 0.035, 0.030 * u, d.thick * 1.3))

    neck_low = d.height_of(-1.6) if s["neck"] not in ("v", "scoop", "tank") else m.torso_y(0.86 - 0.40 * s["neck_depth"])
    if s["close"] == "buttons" and s["open"] == 0:
        parts += details.buttons(d, int(s["buttons"]), min(neck_low, m.torso_y(0.86)), max(end + 0.03 * u, m.torso_y(-0.3)))
    if s["close"] == "buttons" and s["open"] > 0:
        side_x = (0.004 + s["open"] * 0.075 + 0.018) * u if s["collar"] != "lapel" else 0.0
        parts += details.buttons(d, int(s["buttons"]) if s["collar"] != "lapel" else 1, m.torso_y(0.80 if s["collar"] != "lapel" else 0.44), max(end + 0.04 * u, m.torso_y(0.05)), side_x)

    forward = np.array([0, 0, 1.0])
    pocket_shape = lambda a, b: (a, b - 0.18 * np.where(b < 0, 1 - np.abs(a), 0))
    chest = 0.052 * u * m.body["chest"] * m.girth
    if s["pocket"] in ("chest", "two_chest"):
        for x in ([chest] if s["pocket"] == "chest" else [chest, -chest]):
            parts.append(d.patch(pocket_shape, 0.050 * u, 0.052 * u, (x, m.torso_y(0.72), 0), forward, d.thick * 0.7))
    if s["pocket"] == "kangaroo":
        shape = lambda a, b: (a * (1 - 0.32 * smoothstep(-0.2, 1, b)), b)
        parts.append(d.patch(shape, 0.150 * u * m.girth, 0.085 * u, (0, max(end + 0.075 * u, m.torso_y(0.24)), 0), forward, d.thick * 0.9, rows=5, columns=7))
    if s["pocket"] == "hips":
        for side in (1, -1):
            parts.append(d.patch(pocket_shape, 0.058 * u, 0.056 * u, (side * 0.062 * u * m.girth, max(end + 0.055 * u, m.torso_y(0.20)), 0), unit(np.array([side * 0.45, 0, 1.0])), d.thick * 0.8))
    return [p for p in parts if p is not None]


@tool(
    "clothes", "bottom", **COLORS,
    length=number(3.0, 1.05, 3.2, "1.3 hot pants, 1.8 shorts, 2.4 capri, 3 to the ankle"),
    rise=number(0.40, 0.2, 0.62, "height of the waistband on the torso, 0.3 low, 0.5 high"),
    width=number(0.35, 0, 1.4, "0 leggings, 0.35 normal, 1 baggy"),
    knee=number(0.35, 0, 1.4, "width at the knee"),
    hem_width=number(0.35, 0, 2.4, "width at the lower end, 1.5 and more for flared trousers"),
    cuff=choice("none", ["none", "rib", "rolled", "band"], "end of the legs"),
    waistband=choice("band", ["band", "elastic", "none"], "waistband"),
    pocket=choice("none", ["none", "cargo", "patch"], "pockets on the legs"),
    bib=number(0.0, 0, 1, "height of a bib for overalls, 0 none"),
    straps=choice("none", ["none", "straight", "crossed"], "straps over the shoulders"),
    crease_line=flag(False, "ironed fold on the front, for suits"),
    **PAINT,
)
def bottom(d: Dresser, s: dict, name: str) -> Piece:
    """Everything with two legs: jeans, shorts, leggings, joggers, suit trousers, overalls."""
    m, u, skin = d.m, d.u, d.skin
    axial, leg = skin.attrs["axial"], skin.attrs["leg"]
    end = d.height_of(s["length"])
    top_y, bottom_y = float(m.leg_center(np.array(0.0))[1]), float(m.ankle[1])
    stop = min((top_y - end) / (top_y - bottom_y), 0.95)
    base = d.base_heights()

    along = np.clip(leg, 0, 1.1)
    ease = np.interp(along, [0, 0.18, 0.52, max(stop, 0.6)], [s["width"], s["width"], s["knee"], s["hem_width"]] if stop > 0.55 else [s["width"], s["width"], s["hem_width"], s["hem_width"]])
    heights = base + d.thick + ease * 0.026 * u * m.girth ** 0.5 * smoothstep(-0.22, 0.06, leg)
    if s["cuff"] == "rib":
        before = (stop - along) * (top_y - bottom_y) / (0.06 * u)
        tight = 0.85 * np.exp(-(np.maximum(before, 0) / 0.55) ** 2)
        heights = np.where(leg > 0, (heights + 0.012 * u * np.exp(-((before - 1.1) / 0.7) ** 2)) * (1 - tight) + (base + d.thick) * tight, heights)
    heights = np.where(axial > 0, np.maximum(heights, d.hang(base, 0.12 + 0.2 * min(s["width"], 1), 0, 0.2)), heights) if s["width"] > 0.15 else heights
    heights = np.where(axial > s["rise"] + 0.25, base, heights)
    at_waist = smoothstep(s["rise"] - 0.10, s["rise"] - 0.01, axial) * (axial > 0)
    heights = heights * (1 - at_waist) + (base + d.thick) * at_waist

    mesh = d.shell(heights)
    mesh.attrs["seam"] = mesh.attrs["leg"].copy()
    mesh = d.trim(mesh, "waist", lambda g: np.where(g.attrs["arm"] > -0.02, -1, (s["rise"] - g.attrs["axial"]) * m.torso))
    mesh = d.trim(mesh, "hem", lambda g: np.where(g.attrs["leg"] > 0, (stop - g.attrs["leg"]) * (top_y - bottom_y), FAR))
    d.remember(heights, np.minimum((s["rise"] - axial) * m.torso, np.where(leg > 0, (stop - leg) * (top_y - bottom_y), FAR)))

    d.waist_y = float(m.torso_y(s["rise"])) - 0.016 * u
    piece = Piece(name, d.finish(mesh), "cloth", palette(s), s["paint"])
    piece.look = {"rib_hem": s["cuff"] == "rib", "band_hem": s["cuff"] == "band", "waistband": s["waistband"], "crease_line": s["crease_line"], "trousers": True}
    d.pieces.append(piece)

    parts = [piece.mesh]
    if s["cuff"] == "rolled":
        parts += [details.cuff(d, "leg", side, stop - 0.045, 0.036 * u, d.thick * 1.5) for side in (1, -1)]
    pocket_shape = lambda a, b: (a, b - 0.15 * np.where(b < 0, 1 - np.abs(a), 0))
    if s["pocket"] == "cargo" and stop > 0.4:
        for side in (1, -1):
            center = m.leg_center(np.array(0.36)) * [side, 1, 1]
            pocket = d.patch(pocket_shape, 0.062 * u, 0.072 * u, center, np.array([side, 0, 0.15]), d.thick * 1.6, parts="legs")
            lid = d.patch(lambda a, b: (a, b), 0.068 * u, 0.020 * u, center + [0, 0.034 * u, 0], np.array([side, 0, 0.15]), d.thick * 2.4, parts="legs", rows=2)
            parts += [pocket, lid]
    if s["pocket"] == "patch":
        for side in (1, -1):
            parts.append(d.patch(pocket_shape, 0.056 * u, 0.058 * u, (side * 0.055 * u * m.girth, m.torso_y(0.17), 0), np.array([side * 0.5, 0, 1.0]), d.thick * 0.7))
    piece.mesh = merge(parts)
    if s["bib"] > 0 or s["straps"] != "none":
        parts += _bib(d, s, piece)
        piece.mesh = merge(parts)
    return piece


def _bib(d: Dresser, s: dict, piece: Piece) -> list:
    m, u, parts = d.m, d.u, []
    low = m.torso_y(s["rise"] - 0.03)
    high = m.torso_y(s["rise"] + 0.06 + (0.80 - s["rise"]) * s["bib"]) if s["bib"] else low
    half = 0.070 * u * m.body["chest"] * m.girth ** 0.5
    forward = np.array([0, 0, 1.0])
    if s["bib"]:
        shape = lambda a, b: (a * (1 + 0.30 * (1 - b) / 2 * smoothstep(1, -1, b)), b)
        parts.append(d.patch(shape, half * 2, high - low, (0, (high + low) / 2, 0), forward, d.thick * 1.1, MAIN, rows=7, columns=7))
        parts.append(d.patch(lambda a, b: (a, b - 0.15 * np.where(b < 0, 1 - np.abs(a), 0)), half * 0.95, half * 0.85, (0, low + (high - low) * 0.62, 0), forward, d.thick * 2.0))
        rear = low + (high - low) * 0.45
        parts.append(d.patch(lambda a, b: (a * (1.0 - 0.22 * b), b), half * 1.6, rear - low, (0, (rear + low) / 2, 0), -forward, d.thick * 1.1, MAIN, rows=5, columns=7))
    back_y = low + (high - low) * 0.35 if s["bib"] else low
    if s["straps"] != "none":
        for side in (1, -1):
            back_x = half * 0.55 if s["straps"] == "straight" else -half * 0.45
            strap = details.shoulder_strap(d, side, (half * 0.78, high - 0.012 * u), (back_x, back_y), 0.026 * u, d.thick * 0.9, lift=d.thick * 0.5)
            parts.append(strap)
            if s["bib"]:
                hit = d.project(np.array([[side * half * 0.78, high - 0.012 * u, u]]), np.array([[0, 0, -1.0]]))
                parts.append(d.knob(hit["points"][0] + [0, 0, d.thick * 2.2], hit["normals"][0], hit["weights"][0], 0.011 * u, d.thick, METAL))
    return [p for p in parts if p is not None]


@tool(
    "clothes", "skirt", **COLORS,
    length=number(1.7, 1.1, 3.2, "1.3 mini, 2 knee, 3 ankle"),
    rise=number(0.46, 0.2, 0.62, "height of the waistband on the torso"),
    fit=number(0.3, 0, 1, "0 tight at the hips, 1 wide from the waist"),
    flare=number(0.5, 0, 1.6, "0 pencil skirt, 0.5 A-line, 1.2 circle skirt"),
    pleats=number(0, 0, 24, "number of folds"),
    pleat_depth=number(0.6, 0, 1, "depth of the folds"),
    waistband=choice("band", ["band", "elastic", "none"], "waistband"),
    **PAINT,
)
def skirt(d: Dresser, s: dict, name: str) -> Piece:
    """A skirt or kilt."""
    m, skin = d.m, d.skin
    d.waist_y = float(m.torso_y(s["rise"])) - 0.016 * d.u
    axial = skin.attrs["axial"]
    base = d.base_heights()
    heights = np.where(axial < s["rise"] + 0.2, d.hang(base, s["fit"] * 0.6, s["flare"], s["rise"] - 0.03), base)
    end = d.height_of(s["length"])

    mesh = d.shell(heights)
    mesh = d.trim(mesh, "waist", lambda g: np.where(g.attrs["arm"] > -0.02, -1, (s["rise"] - g.attrs["axial"]) * m.torso))
    mesh = d.trim(mesh, "hem", lambda g: (g.attrs["axial"] - PELVIS) * m.torso)
    mesh = d.extend(mesh, end, s["flare"], int(s["pleats"]), s["pleat_depth"], wave=0.5 if s["flare"] > 0.4 and not s["pleats"] else 0)
    mesh.attrs["to_hem"] = np.maximum(mesh.verts[:, 1] - end, 0)
    d.hide_legs(end)
    d.remember(heights, np.minimum((s["rise"] - axial) * m.torso, (axial + 0.02) * m.torso))

    piece = Piece(name, d.finish(mesh), "cloth", palette(s), s["paint"])
    piece.look = {"waistband": s["waistband"]}
    d.pieces.append(piece)
    return piece
