"""Paints skin and face: eyes, brows, mouth, cheeks, freckles, wrinkles."""

from __future__ import annotations

import numpy as np

from ..body.face import eye_place
from ..body.skin import FOOT_L, FOOT_R, HAND_L, HAND_R, HEAD
from ..core.colors import color as to_color
from ..core.colors import mix, shift
from ..core.math3d import smoothstep
from .atlas import Canvas
from .brush import edge, lay
from .noise import layered, noise


def paint_skin(c: Canvas, face: dict, scalps: list) -> None:
    s, base = face["skin"], to_color(face["skin"]["color"])
    red = np.clip(base * [1.02, 0.70, 0.66], 0, 1)
    p, n, m = c.p, c.n, c.m

    limbs = np.maximum.reduce([np.exp(-((c.attr("arm") - 0.5) / 0.05) ** 2), np.exp(-((c.attr("leg") - 0.51) / 0.05) ** 2) * (n[:, 2] > 0), smoothstep(1.25, 1.5, c.attr("arm")) * 0.8]) if "arm" in c.surface.piece.mesh.attrs else 0
    lay(c, limbs, red, 0.30 * s["blush"] ** 0.5)
    if "ear" in c.surface.piece.mesh.attrs:
        lay(c, c.attr("ear"), np.clip(base * [0.92, 0.62, 0.56], 0, 1), 0.55)
    if c.surface.piece.name == "nose":
        lay(c, smoothstep(0.9, 0.2, c.attr("blend")), red, 0.75 * face["nose"]["red"])
        return
    if c.surface.piece.name != "body":
        return

    hh = m.head_height
    x, h = p[:, 0] / hh, (p[:, 1] - m.chin) / hh
    front = (c.region == HEAD) & (p[:, 2] > m.head_center[2]) & (h > -0.05)
    soft = c.soft / hh
    f = Front(c, x, h, front, soft)

    eye_x, eye_h, half_x, half_y = eye_place(m, face["eyes"])
    mouth_h = face["mouth"]["height"]
    cheek = np.exp(-(((np.abs(x) - eye_x * 1.35) / 0.085) ** 2 + ((h - (eye_h - half_y - 0.075)) / 0.055) ** 2))
    f.lay(cheek, red, 0.75 * s["blush"])
    if s["freckles"]:
        spots = noise(np.stack([x * 48, h * 48, x * 0], 1), 3)
        area = np.exp(-(((np.abs(x) - eye_x * 0.9) / 0.13) ** 2 + ((h - (eye_h - half_y - 0.055)) / 0.045) ** 2))
        f.lay(smoothstep(0.62, 0.72, spots) * smoothstep(0.25, 0.6, area), np.clip(base * [0.72, 0.52, 0.42], 0, 1), 0.8 * s["freckles"])
    if s["stubble"]:
        jaw = np.minimum(smoothstep(mouth_h + 0.10, mouth_h + 0.03, h + np.abs(x) ** 2 * -0.5), smoothstep(-0.06, 0.0, h)) * (1 - np.exp(-((x / 0.11) ** 2 + ((h - mouth_h) / 0.035) ** 2)))
        grain = 0.75 + 0.5 * noise(np.stack([x * 90, h * 90, x * 0], 1), 8)
        tone = mix(face["hair_color"], base, 0.35)
        f.lay(np.clip(jaw * grain, 0, 1), tone, 0.55 * s["stubble"])
        lay(c, (c.region == HEAD) * ~front * smoothstep(mouth_h + 0.16, mouth_h + 0.10, h) * smoothstep(-0.06, 0.02, h) * smoothstep(-0.30, -0.12, (p[:, 2] - m.head_center[2]) / hh), tone, 0.55 * s["stubble"])
    if s["tired"]:
        ring = np.exp(-(((np.abs(x) - eye_x) / (half_x * 0.95)) ** 4 + ((h - (eye_h - half_y * 1.05)) / 0.035) ** 2))
        f.lay(ring, np.clip(base * [0.66, 0.50, 0.58], 0, 1), 0.75 * s["tired"])
    if s["wrinkles"]:
        _wrinkles(f, s["wrinkles"], base, eye_x, eye_h, half_x, half_y, mouth_h)

    _nose(f, face["nose"], base)
    if face["eyes"]["style"] != "ball":
        _eyes(f, face["eyes"], base, eye_x, eye_h, half_x, half_y)
    _brows(f, face["brows"], face, eye_x, eye_h, half_y)
    _mouth(f, face["mouth"], base, mouth_h)
    if s["dirt"]:
        lay(c, smoothstep(0.52, 0.72, layered(p / (hh * 0.22), 3, 5)), to_color("#54412f"), 0.55 * s["dirt"])

    head = c.region == HEAD
    theta = np.arctan2(p[:, 0], p[:, 2] - m.head_center[2])
    for scalp in scalps:
        limit = np.interp(np.abs(theta), scalp["theta"], scalp["ends"])
        mask = smoothstep(limit - scalp["soft"], limit + scalp["soft"], h) * smoothstep(scalp["upper"] + 0.02, scalp["upper"] - 0.02, h) * head
        grain = 1.0 if scalp["strength"] >= 1 else 0.8 + 0.4 * noise(p / hh * 85, 12)
        lay(c, np.clip(mask * grain, 0, 1), scalp["color"], min(scalp["strength"], 1))


class Front:
    """The face as a flat drawing area. Unit is one head."""

    def __init__(self, c: Canvas, x, h, mask, soft):
        self.c, self.x, self.h, self.mask, self.soft = c, x, h, mask, soft

    def lay(self, amount, rgb, opacity: float = 1.0) -> None:
        lay(self.c, amount * self.mask, rgb, opacity)

    def fill(self, distance, rgb, opacity: float = 1.0) -> None:
        self.lay(edge(distance, self.soft), rgb, opacity)

    def line(self, points, width, rgb, opacity: float = 1.0) -> None:
        """Brush stroke through points, width per point."""
        from ..core.math3d import curve
        t = np.linspace(0, 1, 24)
        path = curve(np.array(points, float), t)
        wide = np.interp(t, np.linspace(0, 1, len(np.atleast_1d(width))), np.atleast_1d(width))
        near = self.mask & (self.x > path[:, 0].min() - 0.06) & (self.x < path[:, 0].max() + 0.06) & (self.h > path[:, 1].min() - 0.06) & (self.h < path[:, 1].max() + 0.06)
        if not near.any():
            return
        q = np.stack([self.x[near], self.h[near]], 1)
        best = np.full(len(q), 9.0)
        for a, b, wa, wb in zip(path[:-1], path[1:], wide[:-1], wide[1:]):
            d = b - a
            s = np.clip(((q - a) @ d) / max(d @ d, 1e-12), 0, 1)
            best = np.minimum(best, np.linalg.norm(q - a - s[:, None] * d, axis=1) - (wa + (wb - wa) * s) / 2)
        amount = np.zeros(len(self.x))
        amount[near] = edge(best, self.soft)
        self.lay(amount, rgb, opacity)


def _eyes(f: Front, s: dict, base, ex, eh, hx, hy) -> None:
    dark, white, iris = np.array([0.10, 0.08, 0.10]), np.array([0.97, 0.97, 0.98]), to_color(s["color"])
    for side in (1, -1):
        turn = np.radians(s["tilt"]) * side
        x0, h0 = f.x - ex * side, f.h - eh
        x = (x0 * np.cos(turn) + h0 * np.sin(turn)) / hx * side
        y = (-x0 * np.sin(turn) + h0 * np.cos(turn)) / hy
        px = f.soft / hx
        near = Front(f.c, f.x, f.h, f.mask & (np.abs(x) < 2.0) & (np.abs(y) < 2.4), f.soft)
        near.soft = px * 1.2
        gaze = s["look"] * 0.35 * side
        back = lambda points: [(ex * side + (u * side * hx * np.cos(turn) - v * hy * np.sin(turn)), eh + (u * side * hx * np.sin(turn) + v * hy * np.cos(turn))) for u, v in points]
        stroke = Front(f.c, f.x, f.h, f.mask, f.soft)

        if s["style"] in ("closed", "happy"):
            arc = 0.55 if s["style"] == "happy" else -0.45
            stroke.line(back([(-0.95, -arc * 0.5), (-0.5, arc * 0.35), (0, arc * 0.62), (0.5, arc * 0.35), (0.95, -arc * 0.5)]), np.array([0.3, 0.9, 1.0, 0.9, 0.4]) * 0.026 * s["size"], dark)
            continue

        if s["style"] == "dot":
            near.fill(np.hypot(x / 0.44, y / 0.62) * 0.5 - 0.5, dark)
            near.fill(np.hypot((x + 0.12) / 0.15, (y - 0.24) / 0.17) * 0.16 - 0.16, white)
        elif s["style"] == "oval":
            near.fill(np.hypot(x / 0.66, y / 1.0) - 1.0, white)
            near.fill(np.hypot((x - gaze) / (0.44 * s["iris"]), (y + 0.04) / (0.80 * s["iris"])) * 0.5 - 0.5, dark)
            near.fill(np.hypot((x - gaze) / (0.34 * s["iris"]), (y + 0.42) / (0.30 * s["iris"])) * 0.4 - 0.4, mix(dark, iris, 0.6))
            near.fill(np.hypot((x - gaze + 0.12) / 0.16, (y - 0.32) / 0.22) * 0.18 - 0.18, white)
        else:
            closed = 1 - 2 * s["lid"]
            if s["style"] == "round":
                upper, lower = np.sqrt(np.clip(1 - x ** 2, 0, 1)), -np.sqrt(np.clip(1 - x ** 2, 0, 1))
                scale = 0.90
            else:
                outer = np.clip(x, -1, 1)
                upper = 0.80 * np.clip(1 - np.abs(outer - 0.05) ** 2.3, 0, 1) ** 0.62 + 0.10 * outer
                lower = -0.78 * np.clip(1 - np.abs(outer) ** 2.8, 0, 1) ** 0.75 + 0.10 * outer * (outer > 0)
                scale = 1.0
            top = np.minimum(upper, closed * 0.92 + (0.10 * x if s["style"] == "anime" else -0.30 * x ** 2 * (s["lid"] < 0.35)))
            bottom = np.maximum(lower, -1 + 2 * s["lower_lid"] * 0.9)
            open_ = np.maximum.reduce([y / scale - top, bottom - y / scale, np.abs(x) - 1.0])
            inside = edge(open_, near.soft)

            near.lay(inside, white)
            near.lay(inside * smoothstep(0.30, 0.0, top - y / scale), np.array([0.70, 0.73, 0.82]), 0.8)
            size = (0.56 if s["style"] == "anime" else 0.40) * s["iris"]
            tall = 1.42 if s["style"] == "anime" else 1.0
            ix, iy = (x - gaze) / size, (y + 0.02) / (size * tall)
            r = np.hypot(ix, iy)
            disc = edge(r - 1, near.soft / size) * inside
            near.lay(disc, shift(iris, value=0.42))
            near.lay(edge(r - 0.90, near.soft / size) * inside, mix(shift(iris, value=0.70), iris, 0.5))
            near.lay(edge(r - 0.90, near.soft / size) * inside * smoothstep(0.35, -0.9, iy), mix(iris, "#ffffff", 0.42), 0.9)
            near.lay(edge(r - 0.90, near.soft / size) * inside * smoothstep(0.1, 0.9, iy), shift(iris, value=0.32), 0.85)
            if s["style"] == "anime":
                flecks = np.sin(np.arctan2(ix, -iy) * 13) > 0.35
                near.lay(edge(np.abs(r - 0.68) - 0.09, near.soft / size) * flecks * (iy < -0.05) * inside, mix(iris, "#ffffff", 0.72), 0.7)
            near.lay(edge(np.hypot(ix, iy * 0.95) - 0.46, near.soft / size) * inside, np.array([0.05, 0.05, 0.09]))
            near.lay(edge(np.hypot((ix + 0.34 * side) / 0.30, (iy - 0.40) / 0.26) - 1, near.soft / size * 3) * inside, white)
            near.lay(edge(np.hypot((ix - 0.36 * side) / 0.15, (iy + 0.42) / 0.12) - 1, near.soft / size * 6) * inside, white, 0.85)

            if s["lid_color"]:
                skin_part = np.maximum(y / scale - upper * 1.12, top - y / scale)
                near.lay(edge(np.maximum(skin_part, np.abs(x) - 1.02), near.soft), to_color(s["lid_color"]), 0.9)
            u = np.linspace(-1, 1, 9)
            if s["style"] == "anime":
                line = np.minimum(0.80 * np.clip(1 - np.abs(u - 0.05) ** 2.3, 0, 1) ** 0.62 + 0.10 * u, closed * 0.92 + 0.10 * u)
                lash = 0.020 * s["size"] * (0.75 + 0.8 * s["lashes"])
                stroke.line(back(list(zip(u, line)) + [(1.20, 0.22 + 0.32 * s["lashes"])]), np.array([0.25, 0.7, 1.0, 1.15, 1.25, 1.3, 1.35, 1.35, 1.1, 0.12]) * lash, dark)
                stroke.line(back([(0.35, -0.74), (0.75, -0.52), (1.0, 0.05)]), np.array([0.15, 0.55, 0.7]) * 0.012 * s["size"], dark)
                stroke.line(back([(-0.55, line[2] + 0.26), (0.1, line[4] + 0.24), (0.8, line[7] + 0.24)]), np.array([0.2, 0.8, 0.3]) * 0.007 * s["size"], np.clip(base * [0.62, 0.40, 0.36], 0, 1))
            else:
                line = np.minimum(np.sqrt(np.clip(1 - u ** 2, 0, 1)), closed * 0.92 - 0.30 * u ** 2 * (s["lid"] < 0.35)) * scale
                stroke.line(back(list(zip(u, line))), 0.011 * s["size"] * (1 + s["lashes"]), dark)
            if s["lashes"] > 0.5:
                for k, spot in enumerate((0.55, 0.85, 1.05)):
                    foot = np.interp(spot, u, line) if spot < 1 else line[-1] + 0.1
                    stroke.line(back([(spot, foot), (spot + 0.22 * s["lashes"], foot + 0.34 * s["lashes"])]), np.array([1.0, 0.1]) * 0.014 * s["size"], dark)


def _brows(f: Front, s: dict, face: dict, ex, eh, hy) -> None:
    if s["style"] == "none":
        return
    rgb = to_color(s["color"]) if s["color"] else shift(to_color(face["hair_color"]), hue=-0.025, value=0.58)
    width = {"soft": 0.026, "line": 0.013, "block": 0.044}[s["style"]] * s["size"]
    profile = {"soft": [0.7, 1.0, 0.8, 0.15], "line": [0.6, 1.0, 0.9, 0.3], "block": [1.0, 1.0, 0.95, 0.8]}[s["style"]]
    for side in (1, -1):
        middle = eh + hy * 1.25 + 0.045 + s["height"] + (s["raise_left"] if side == 1 else 0)
        half = 0.098 * s["length"]
        slope = np.tan(np.radians(s["angle"]))
        points = [(side * (ex + u * half), middle + slope * u * half + s["bend"] * 0.030 * (1 - u ** 2)) for u in (-1, -0.33, 0.33, 1)]
        f.line(points, np.array(profile) * width, rgb)


def _nose(f: Front, s: dict, base) -> None:
    shadow = np.clip(base * [0.80, 0.55, 0.48], 0, 1)
    size, h = s["size"], s["height"]
    if s["style"] == "dot":
        f.fill(np.hypot(f.x, f.h - h) - 0.008 * size, shift(shadow, value=0.45))
    elif s["style"] == "line":
        f.line([(0.012 * size, h + 0.05 * size), (-0.022 * size, h), (0.010 * size, h - 0.012 * size)], np.array([0.2, 1, 0.8]) * 0.011, shift(shadow, value=0.75))
    elif s["style"] != "none":
        f.lay(np.exp(-((f.x / (0.075 * size)) ** 2 + ((f.h - h + 0.035 * size) / (0.030 * size)) ** 2)), shadow, 0.35)


def _mouth(f: Front, s: dict, base, h) -> None:
    if s["style"] == "none":
        return
    w, dark = 0.095 * s["width"], np.array([0.20, 0.07, 0.08])
    lip = to_color(s["color"]) if s["color"] else np.clip(base * [0.86, 0.52, 0.50], 0, 1)
    t = 0.011 * s["thick"]
    arcs = {"smile": 0.030, "neutral": 0.0, "frown": -0.028, "small": 0.010, "smirk": 0.012}
    if s["color"] and s["style"] in arcs:
        f.lay(edge(np.maximum(np.hypot(f.x / (w * 0.78), (f.h - h + 0.006) / 0.026) - 1, -9) * 0.026, f.soft), lip, 0.9)
    if s["style"] in arcs:
        k, w = arcs[s["style"]], w * (0.45 if s["style"] == "small" else 1)
        tilt = 0.022 if s["style"] == "smirk" else 0
        points = [(u * w, h + k * (u * u - 0.5) * 1.5 + tilt * max(u, 0) ** 1.5 * 1.4) for u in (-1, -0.5, 0, 0.5, 1)]
        f.line(points, np.array([0.45, 0.9, 1, 0.9, 0.45]) * t, dark)
        f.lay(np.exp(-((f.x / (w * 0.6 + 0.02)) ** 2 + ((f.h - h + 0.045) / 0.012) ** 2)), np.clip(base * [0.86, 0.66, 0.60], 0, 1), 0.45)
    elif s["style"] == "cat":
        f.line([(-w * 0.8, h + 0.018), (-w * 0.45, h - 0.012), (0, h + 0.014), (w * 0.45, h - 0.012), (w * 0.8, h + 0.018)], t, dark)
    elif s["style"] == "lips":
        bow = 0.020 * (1 - np.abs(f.x / w) ** 1.7) - 0.008 * np.exp(-(f.x / 0.016) ** 2)
        low = -0.026 * np.clip(1 - np.abs(f.x / w) ** 2.2, 0, 1)
        f.fill(np.maximum.reduce([f.h - h - bow, low - (f.h - h), np.abs(f.x) - w]), lip)
        f.lay(np.exp(-((f.x / 0.03) ** 2 + ((f.h - h + 0.013) / 0.006) ** 2)), mix(lip, "#ffffff", 0.5), 0.6)
        f.line([(-w, h), (0, h - 0.003), (w, h)], np.array([0.5, 0.9, 0.5]) * t * 0.7, shift(lip, value=0.45))
    else:
        teeth = s["style"] == "grin"
        deep = 0.075 if not teeth else 0.048
        top = 0.014 * (f.x / w) ** 2 * 1.4
        bottom = -deep * np.clip(1 - np.abs(f.x / w) ** 2.2, 0, 1) ** 0.6 + 0.014
        y = f.h - h
        inside = np.maximum.reduce([y - top - 0.012, bottom - y, np.abs(f.x) - w])
        f.fill(inside - 0.007, dark)
        if teeth:
            f.fill(np.maximum(inside + 0.004, -9), np.array([0.96, 0.95, 0.91]))
            f.lay(edge(np.abs(y - (top + 0.012 + bottom) / 2) - 0.0015, f.soft) * edge(inside + 0.004, f.soft), np.array([0.70, 0.68, 0.66]), 0.6)
        else:
            f.fill(np.maximum(inside + 0.003, top - 0.008 - y), np.array([0.96, 0.95, 0.91]))
            f.fill(np.maximum(inside + 0.003, np.hypot(f.x / (w * 0.62), (y + deep * 0.82) / 0.032) * 0.03 - 0.03), np.array([0.84, 0.36, 0.36]))


def _wrinkles(f: Front, amount, base, ex, eh, hx, hy, mouth) -> None:
    rgb = np.clip(base * [0.72, 0.52, 0.46], 0, 1)
    for i, h in enumerate((eh + hy + 0.150, eh + hy + 0.190)):
        f.line([(-0.13 + i * 0.02, h), (0, h + 0.008), (0.13 - i * 0.02, h)], np.array([0.1, 1, 0.1]) * 0.009, rgb, 0.7 * amount)
    for side in (1, -1):
        f.line([(side * 0.065, mouth + 0.105), (side * 0.115, mouth + 0.055), (side * 0.130, mouth - 0.01)], np.array([0.3, 1, 0.1]) * 0.012, rgb, 0.8 * amount)
        for k in (-1, 0, 1):
            f.line([(side * (ex + hx * 1.12), eh + k * 0.018), (side * (ex + hx * 1.42), eh + k * 0.038)], np.array([1, 0.1]) * 0.008, rgb, 0.65 * amount)
        f.line([(side * (ex - hx * 0.6), eh - hy * 1.18), (side * ex, eh - hy * 1.38), (side * (ex + hx * 0.7), eh - hy * 1.15)], np.array([0.1, 1, 0.1]) * 0.009, rgb, 0.7 * amount)


def paint_eyeball(c: Canvas, s: dict) -> None:
    c.color[:] = [0.95, 0.94, 0.92]
    gaze = c.attr("gaze")
    r = np.hypot(gaze[:, 0], gaze[:, 1])
    front = gaze[:, 2] > -0.9
    soft = 0.05
    iris = to_color(s["color"])
    size = 0.40 * s["iris"]
    lay(c, edge(r - size, soft) * front, shift(iris, value=0.55))
    lay(c, edge(r - size * 0.86, soft) * front, iris)
    lay(c, edge(r - size * 0.55, soft) * front, np.array([0.05, 0.05, 0.07]))
    lay(c, edge(np.hypot(gaze[:, 0] + size * 0.35, gaze[:, 1] - size * 0.40) - size * 0.24, soft) * front, np.ones(3))
