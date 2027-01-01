"""Sewn details that work on every garment: collars, lapels, hoods, pockets, cuffs, straps, belts, buttons."""

from __future__ import annotations

import numpy as np

from ..core.math3d import curve, smoothstep, unit
from ..core.mesh import Mesh, grid, merge, solidify, tube
from .dresser import COLLAR, DETAIL, MAIN, TRIM, Dresser, _outward


def border(d: Dresser, mesh: Mesh, name: str, count: int | None = None) -> dict | None:
    """The open edge that was cut with trim(name), sorted from the front over the left side to the back and around."""
    value = np.abs(mesh.attrs[f"to_{name}"])
    normals = mesh.normals()
    for loop in mesh.boundary_loops():
        on = value[loop] < 1e-6
        if on.sum() < 3:
            continue
        if not on.all():
            start = int(np.argmax(on & ~np.roll(on, 1)))
            loop = np.roll(loop, -start)
            loop = loop[: int(np.argmin(on[np.roll(np.arange(len(on)), -start)])) or len(loop)]
        points = mesh.verts[loop]
        away = _away(mesh, loop, normals)
        data = {"points": points, "normals": normals[loop], "away": away, "weights": mesh.attrs["w"][loop], "closed": bool(on.all())}
        if data["closed"]:
            theta = np.mod(d.angle(points), 2 * np.pi)
            data = {k: v[np.argsort(theta)] if isinstance(v, np.ndarray) else v for k, v in data.items()}
        elif d.angle(points[:1])[0] < d.angle(points[-1:])[0]:
            data = {k: v[::-1] if isinstance(v, np.ndarray) else v for k, v in data.items()}
        if not count:
            return data
        data = resample(data, count)
        return _even(data) if data["closed"] else data
    return None


def _even(data: dict) -> dict:
    """Same on both sides and without small bends, so collars lie calmly."""
    for name in ("points", "normals", "away"):
        v = data[name]
        v = (v + v[::-1] * [-1, 1, 1]) / 2
        for _ in range(1 if name == "points" else 3):
            v[1:-1] = v[1:-1] * 0.5 + (v[:-2] + v[2:]) * 0.25
        data[name] = v if name == "points" else unit(v)
    return data


def _away(mesh: Mesh, loop: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Direction along the cloth, away from the opening."""
    e = mesh.edges()
    total = np.zeros((len(mesh.verts), 3))
    np.add.at(total, e[:, 0], mesh.verts[e[:, 1]] - mesh.verts[e[:, 0]])
    np.add.at(total, e[:, 1], mesh.verts[e[:, 0]] - mesh.verts[e[:, 1]])
    position = mesh.verts[loop]
    along = unit(np.roll(position, -1, 0) - np.roll(position, 1, 0))
    n = normals[loop]
    side = unit(np.cross(n, along))
    sign = np.sign(np.einsum("ij,ij->i", side, total[loop]).sum()) or 1
    return side * sign


def resample(data: dict, count: int) -> dict:
    points = data["points"]
    if data["closed"]:
        data = {k: np.concatenate([v, v[:1]]) if isinstance(v, np.ndarray) else v for k, v in data.items()}
        points = data["points"]
    length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = np.linspace(0, length[-1], count)
    result = {k: np.stack([np.interp(at, length, v[:, i]) for i in range(v.shape[1])], 1) if isinstance(v, np.ndarray) else v for k, v in data.items()}
    result["normals"], result["away"] = unit(result["normals"]), unit(result["away"])
    result["share"] = at / length[-1]
    return result


def flap(d: Dresser, edge: dict, width: np.ndarray, stand: np.ndarray | float, zone: int = COLLAR, tip: np.ndarray | None = None) -> Mesh:
    """Cloth folded over an edge: shirt collars and lapels. width per point, stand is the height before it folds."""
    p, n, away, th = edge["points"], edge["normals"], edge["away"], d.thick
    width = np.broadcast_to(width, len(p))[:, None]
    stand = np.broadcast_to(stand, len(p))[:, None]
    up = unit(n * 0.35 + np.array([0, 1.0, 0]) - away * 0.12)
    crest = p + up * stand
    edge_point = p + away * width + (0 if tip is None else tip)
    lifted = edge_point + n * 0.05 * d.u
    hit = d.project(lifted, -n, "body")
    edge_point = np.where(hit["hit"][:, None] & (np.linalg.norm(hit["points"] - edge_point, axis=1) < 0.05 * d.u)[:, None], hit["points"], edge_point) + n * th * 2.2
    middle = (crest + edge_point) / 2 + n * (th * 1.6 + stand * 0.28) + np.array([0, 1, 0]) * stand * 0.10
    rows = np.stack([p - away * th * 0.5 + n * th * 0.2, crest - away * th * 0.6, crest + away * th * 1.6 + up * th * 0.8, middle, edge_point])
    sheet = grid(rows)
    sheet.attrs["w"] = np.tile(edge["weights"], (len(rows), 1))
    sheet = _outward(sheet, np.tile(unit(n + away * 0.3), (len(rows), 1)))
    return d.sheet(solidify(sheet, th * 0.9), zone)


def shirt_collar(d: Dresser, mesh: Mesh, size: float, points: float = 1.0, stand: float = 1.0) -> Mesh | None:
    edge = border(d, mesh, "neck", 26)
    if edge is None:
        return None
    s = edge["share"]
    front = np.minimum(s, 1 - s)
    width = size * 0.035 * d.u * (1 + 0.55 * points * smoothstep(0.16, 0.0, front))
    tip = np.zeros((len(s), 3))
    tip[:, 0] = np.sign(0.5 - s) * smoothstep(0.10, 0.0, front) * 0.020 * d.u * size
    tip[:, 1] = -smoothstep(0.12, 0.0, front) * 0.012 * d.u * size * points
    return flap(d, edge, width, 0.017 * stand * d.u * size * (1 - 0.35 * smoothstep(0.1, 0, front)), tip=tip)


def stand_collar(d: Dresser, mesh: Mesh, size: float) -> Mesh | None:
    edge = border(d, mesh, "neck", 26)
    if edge is None:
        return None
    p, n, th = edge["points"], edge["normals"], d.thick
    height = 0.050 * d.u * size
    up = unit(np.array([0, 1.0, 0]) + n * 0.25)
    rows = np.stack([p + n * th * 0.2, p + up * height * 0.5 + n * th * 0.5, p + up * height + n * th * 0.6])
    sheet = grid(rows)
    sheet.attrs["w"] = np.tile(edge["weights"], (3, 1))
    sheet = _outward(sheet, np.tile(n * [1, 0, 1], (3, 1)))
    return d.sheet(solidify(sheet, th * 1.3), COLLAR)


def lapels(d: Dresser, mesh: Mesh, size: float, bottom: float) -> list[Mesh]:
    """Folded fronts of a jacket or coat, from the button up to the neck."""
    result = []
    normals = mesh.normals()
    for loop in mesh.boundary_loops():
        for side in (1, -1):
            on = (np.abs(mesh.attrs["to_front"][loop]) < 1e-6) & (mesh.verts[loop, 0] * side > 0) & (mesh.verts[loop, 1] > bottom)
            if on.sum() < 3:
                continue
            chosen = loop[on]
            order = np.argsort(mesh.verts[chosen, 1])
            chosen = chosen[order]
            points = mesh.verts[chosen]
            away = np.tile([side, 0.10, 0], (len(chosen), 1)).astype(float)
            away = unit(away - normals[chosen] * np.einsum("ij,ij->i", away, normals[chosen])[:, None])
            edge = resample({"points": points, "normals": normals[chosen], "away": away, "weights": mesh.attrs["w"][chosen], "closed": False}, 9)
            s = edge["share"]
            width = size * 0.062 * d.u * np.interp(s, [0, 0.66, 0.78, 0.80, 1], [0.05, 1.0, 1.05, 0.72, 0.62])
            result.append(flap(d, edge, width, 0.004 * d.u))
    return result


def hood_down(d: Dresser, mesh: Mesh, size: float) -> Mesh | None:
    """A hood that lies on the back."""
    edge = border(d, mesh, "neck", 19)
    if edge is None:
        return None
    s = edge["share"]
    back = np.sin(np.pi * s)
    radius = d.u * size * (0.012 + 0.030 * back ** 1.5)
    p, n = edge["points"], edge["normals"]
    outward = unit(p * [1, 0, 1] - np.array([0, 0, p[:, 2].mean()]))
    center = p + outward * radius[:, None] * 0.75 + np.array([0, 1, 0]) * (radius * 0.45)[:, None]
    behind = smoothstep(0.72, 1.0, back)
    sides, rings = 8, []
    for k in range(sides):
        a = 2 * np.pi * k / sides
        drop = np.array([0, -1, 0]) * (behind * max(-np.sin(a), 0) * 0.075 * d.u * size)[:, None]
        rings.append(center + outward * (np.cos(a) * radius)[:, None] + np.array([0, 1, 0]) * (np.sin(a) * radius * 0.85)[:, None] + drop)
    body = np.stack(rings, 1)
    hood = tube(list(body), "cap", "cap")
    hood.attrs["w"] = np.concatenate([np.repeat(edge["weights"], sides, 0), edge["weights"][:1], edge["weights"][-1:]])
    fn, center3 = hood.face_normals(), np.concatenate([np.repeat(center, sides, 0), center[:1], center[-1:]])
    if np.einsum("ij,ij->i", fn, hood.verts[hood.faces[:, 0]] - center3[hood.faces[:, 0]]).sum() < 0:
        from ..core.mesh import flip
        hood = flip(hood)
    return d.sheet(hood, COLLAR)


def cords(d: Dresser, mesh: Mesh, length: float) -> list[Mesh]:
    """Two strings at the neck of a hoodie."""
    result = []
    edge = border(d, mesh, "neck")
    if edge is None:
        return result
    low = edge["points"][np.argmin(edge["points"][:, 1])]
    for side in (1, -1):
        y = np.linspace(low[1] - 0.004 * d.u, low[1] - length * 0.12 * d.u, 6)
        x = side * (0.017 + 0.004 * np.sin(np.linspace(0, 2.5, 6))) * d.u
        hit = d.project(np.stack([x, y, np.full(6, d.u)], 1), np.tile([0, 0, -1.0], (6, 1)))
        result.append(d.ribbon(hit["points"] + hit["normals"] * d.thick * 0.3, hit["normals"], hit["weights"], 0.007 * d.u, d.thick * 0.9, zone=DETAIL))
    return result


def limb_ring(d: Dresser, limb: str, side: int, t: float, count: int = 14) -> dict:
    """Closed ring on the outer surface of an arm or leg."""
    m = d.m
    a = np.arange(count) * 2 * np.pi / count
    if limb == "arm":
        axis = m.arm_direction
        center = m.arm_center(np.array(t))
        x, y = np.array([0, 0, 1.0]), np.array([-axis[1], axis[0], 0])
    else:
        center, x, y = m.leg_center(np.array(t)), np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    out = (np.outer(np.cos(a), x) + np.outer(np.sin(a), y)) * [side, 1, 1]
    center = center * [side, 1, 1]
    reach = np.full((count, 1), (0.5 if limb == "arm" else 1.0) * d.u)
    if limb == "leg":
        inward = -out[:, 0] * side
        reach = np.where(inward > 0.05, np.minimum(reach[:, 0], abs(center[0]) / np.maximum(inward, 0.05)), reach[:, 0])[:, None]
    hit = d.project(center + out * reach, -out, "arms" if limb == "arm" else "legs")
    distance = np.linalg.norm(hit["points"] - center, axis=1)
    wrong = distance > np.median(distance) * 1.8
    hit["points"][wrong] = center + out[wrong] * np.median(distance)
    good = np.nonzero(~wrong)[0]
    hit["weights"][wrong] = hit["weights"][good[np.argmin(np.abs(np.nonzero(wrong)[0][:, None] - good[None]), 1)]]
    hit["normals"] = out
    return hit


def cuff(d: Dresser, limb: str, side: int, t: float, width: float, thickness: float, zone: int = TRIM) -> Mesh:
    ring = limb_ring(d, limb, side, t)
    return d.ribbon(ring["points"], ring["normals"], ring["weights"], width, thickness, True, zone)


def waist_ring(d: Dresser, y: float, width: float, thickness: float, zone: int = TRIM, count: int = 32) -> tuple[Mesh, dict]:
    theta = np.arange(count) * 2 * np.pi / count
    hits = [d.around(y + step * width, theta) for step in (-0.4, 0, 0.4)]
    distance = np.max([np.linalg.norm(h["points"][:, [0, 2]], axis=1) for h in hits], 0)
    middle = hits[1]
    flat = middle["points"] * [1, 0, 1]
    middle["points"] = flat / np.maximum(np.linalg.norm(flat, axis=1), 1e-9)[:, None] * distance[:, None] + [0, y, 0]
    middle["normals"] = np.stack([np.sin(theta), np.zeros(count), np.cos(theta)], 1)
    return d.ribbon(middle["points"], middle["normals"], middle["weights"], width, thickness, True, zone), middle


def buttons(d: Dresser, count: int, top: float, bottom: float, x: float = 0.0, radius: float = 0.0085, zone: int = DETAIL) -> list[Mesh]:
    result = []
    for y in np.linspace(top, bottom, count):
        hit = d.project(np.array([[x, y, d.u]]), np.array([[0, 0, -1.0]]))
        result.append(d.knob(hit["points"][0], unit(hit["normals"][0]), hit["weights"][0], radius * d.u, d.thick * 0.8, zone))
    return result


def shoulder_strap(d: Dresser, side: int, front: tuple, back: tuple, width: float, thickness: float, zone: int = MAIN, count: int = 22, lift: float = 0.0) -> Mesh | None:
    """A strap over the shoulder. front and back are (x, y) of the ends."""
    center_y = d.m.torso_y(0.62)
    phi = np.radians(np.linspace(-75, 255, 90))
    share = np.linspace(0, 1, 90)
    neck = float(d.m.torso_section(np.array(1.0))["width"])
    over = max(front[0], (neck * 1.1 + d.m.shoulder[0] * 0.9) / 2)
    x = np.interp(np.degrees(phi), [0, 80, 110, 200], [front[0], over, over, back[0]]) * side
    out = np.stack([np.zeros(90), np.sin(phi), np.cos(phi)], 1)
    center = np.stack([x, np.full(90, center_y), np.zeros(90)], 1)
    hit = d.project(center + out * 0.7 * d.u, -out)
    y, before = hit["points"][:, 1], np.arange(90) < 45
    keep = np.where(before, (y >= front[1]) & (hit["points"][:, 2] > -0.02 * d.u) | (out[:, 1] > 0.8), (y >= back[1]) | (out[:, 1] > 0.8))
    index = np.nonzero(keep)[0]
    if len(index) < 6:
        return None
    index = np.arange(index.min(), index.max() + 1)
    data = {"points": hit["points"][index], "normals": hit["normals"][index], "away": hit["normals"][index], "weights": hit["weights"][index], "closed": False}
    data = resample(data, count)
    normals = unit(data["normals"] * 0.5 + out[index][np.linspace(0, len(index) - 1, count).astype(int)] * 0.5)
    normals[:, 0] *= 0.6
    points = data["points"] + unit(normals) * lift
    return d.ribbon(points, unit(normals), data["weights"], width, thickness, zone=zone)


def cross_strap(d: Dresser, side: int, width: float, thickness: float, low: float = 0.12, zone: int = MAIN, count: int = 40) -> Mesh:
    """A strap from one shoulder to the opposite hip, all around the body."""
    m = d.m
    top = np.array([-side * m.shoulder[0] * 0.62, m.torso_y(0.97), 0])
    bottom = np.array([side * float(m.torso_section(np.array(low))["width"]), m.torso_y(low), 0])
    center, axis = (top + bottom) / 2, unit(top - bottom)
    phi = np.arange(count) * 2 * np.pi / count
    out = np.outer(np.cos(phi), axis) + np.outer(np.sin(phi), [0, 0, 1.0])
    hit = d.project(center + out * 0.8 * d.u, -out)
    points = hit["points"]
    for _ in range(3):
        points = points * 0.5 + (np.roll(points, 1, 0) + np.roll(points, -1, 0)) * 0.25
    lifted = d.project(points + out * 0.3 * d.u, -out)
    higher = np.einsum("ij,ij->i", lifted["points"] - points, out)
    points = points + out * np.maximum(higher, 0)[:, None]
    return d.ribbon(points, unit(out * 0.6 + hit["normals"] * 0.4), hit["weights"], width, thickness, True, zone)


def box(d: Dresser, center: np.ndarray, right: np.ndarray, up: np.ndarray, size: tuple, weights: np.ndarray, zone: int, bevel: float = 0.25, smooth: int = 0) -> Mesh:
    """Rounded box, for buckles, bags and phones."""
    forward = np.cross(right, up)
    w, h, t = np.array(size) / 2
    b = min(w, h, t) * bevel * 2
    outline = [(-w + b, -h), (w - b, -h), (w, -h + b), (w, h - b), (w - b, h), (-w + b, h), (-w, h - b), (-w, -h + b)]
    shrink = lambda s, z: np.array([center + right * x * s[0] + up * y * s[1] + forward * z for x, y in outline])
    inner = (max(w - b, 1e-6) / w, max(h - b, 1e-6) / h)
    mesh = tube([shrink(inner, -t), shrink((1, 1), -t + b), shrink((1, 1), t - b), shrink(inner, t)], "cap", "cap")
    if smooth:
        from ..core.mesh import subdivide
        mesh = subdivide(mesh, smooth)
    mesh.attrs["w"] = np.tile(weights, (len(mesh.verts), 1))
    return d.sheet(mesh, zone)
