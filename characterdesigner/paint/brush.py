"""Patterns, prints and sewing details for clothes. Every function changes the colours of the pixels it is given."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..body.skin import ARM_L, ARM_R, LEG_L, LEG_R, TORSO
from ..clothes.dresser import DETAIL, INSIDE, MAIN, SLEEVE, ZONES
from ..core.colors import color as to_color
from ..core.colors import mix, shift
from ..core.math3d import smoothstep
from ..core.registry import choice, color, flag, number, tool, words
from .atlas import Canvas
from .noise import layered, noise

WHERE = dict(
    on=choice("cloth", ["cloth", "main", "sleeve", "trim", "collar", "pocket", "detail", "sole", "everything"], "which parts, cloth means everything but buttons and inside"),
    opacity=number(1.0, 0, 1, "strength"),
)


def zone_mask(c: Canvas, s: dict) -> np.ndarray:
    zone = c.zone
    if s["on"] == "cloth":
        return ~np.isin(zone, [INSIDE, DETAIL, ZONES["metal"], ZONES["sole"]])
    if s["on"] == "everything":
        return zone != INSIDE
    return zone == ZONES[s["on"]]


def lay(c: Canvas, mask: np.ndarray, rgb, opacity: float = 1.0) -> None:
    """Paint a colour where the mask is 1."""
    if opacity <= 0:
        return
    use = np.nonzero(mask > 0)[0]
    a = np.minimum(np.asarray(mask, float)[use], 1)[:, None] * opacity
    c.color[use] = c.color[use] * (1 - a) + np.asarray(rgb) * a


def edge(distance: np.ndarray, soft: float) -> np.ndarray:
    """1 inside (negative distance), 0 outside, with a soft border."""
    return np.clip(0.5 - distance / soft, 0, 1)


def cloth_position(c: Canvas) -> np.ndarray:
    """Position on the cloth in metres: x around the body or limb, y along it."""
    if "cloth" not in c.cache:
        flat, p, region = c.flat, c.p, c.region
        loose = ~np.isin(region, [TORSO, ARM_L, ARM_R, LEG_L, LEG_R])
        c.cache["cloth"] = np.where(loose[:, None], np.stack([p[:, 0], p[:, 1]], 1), flat)
    return c.cache["cloth"]


def _stripe(value: np.ndarray, period: float, width: float, soft: float) -> np.ndarray:
    phase = np.abs((value / period + 0.5) % 1 - 0.5) * period
    return edge(phase - width / 2, soft)


@tool("paint", "stripes", **WHERE, color=color("white", "stripe colour"), direction=choice("horizontal", ["horizontal", "vertical", "diagonal"], "direction"),
      width=number(0.03, 0.002, 0.3, "width of one stripe in metres"), gap=number(0.03, 0.002, 0.5, "space between two stripes"), shift=number(0, -1, 1, "moves the pattern"))
def stripes(c: Canvas, s: dict) -> None:
    """Even stripes."""
    q = cloth_position(c)
    value = {"horizontal": q[:, 1], "vertical": q[:, 0], "diagonal": (q[:, 0] + q[:, 1]) * 0.707}[s["direction"]]
    lay(c, _stripe(value + s["shift"] * (s["width"] + s["gap"]), s["width"] + s["gap"], s["width"], c.soft) * zone_mask(c, s), to_color(s["color"]), s["opacity"])


@tool("paint", "plaid", **WHERE, color=color("white", "colour of the bands"), color2=color(None, "thin lines"), size=number(0.05, 0.01, 0.3, "size of one square in metres"))
def plaid(c: Canvas, s: dict) -> None:
    """Checked shirt pattern of crossing bands."""
    q, size, mask = cloth_position(c), s["size"], zone_mask(c, s)
    for axis in (0, 1):
        lay(c, _stripe(q[:, axis], size, size * 0.5, c.soft) * mask, to_color(s["color"]), 0.5 * s["opacity"])
    if s["color2"]:
        for axis in (0, 1):
            lay(c, _stripe(q[:, axis] + size * 0.5, size, size * 0.07, c.soft) * mask, to_color(s["color2"]), 0.8 * s["opacity"])


@tool("paint", "checks", **WHERE, color=color("white", "second colour"), size=number(0.04, 0.008, 0.4, "size of a square in metres"), diamond=flag(False, "turned by 45 degrees"))
def checks(c: Canvas, s: dict) -> None:
    """Chess board, or diamonds."""
    q = cloth_position(c) / s["size"]
    if s["diamond"]:
        q = np.stack([q[:, 0] + q[:, 1] * 0.6, q[:, 0] - q[:, 1] * 0.6], 1)
    wave = np.sin(q[:, 0] * np.pi) * np.sin(q[:, 1] * np.pi)
    lay(c, np.clip(wave * s["size"] / c.soft * 0.3 + 0.5, 0, 1) * zone_mask(c, s), to_color(s["color"]), s["opacity"])


@tool("paint", "dots", **WHERE, color=color("white", "dot colour"), size=number(0.018, 0.003, 0.2, "diameter in metres"), gap=number(0.05, 0.01, 0.4, "distance between dots"),
      shape=choice("dot", ["dot", "flower", "star", "heart"], "shape"), random=number(0.0, 0, 1, "irregular"))
def dots(c: Canvas, s: dict) -> None:
    """Dots, small flowers, stars or hearts spread over the cloth."""
    q = cloth_position(c) / s["gap"]
    row = np.floor(q[:, 1])
    x = q[:, 0] + 0.5 * (row % 2)
    cell = np.stack([np.floor(x), row, np.zeros(len(q))], 1)
    from .noise import _hash
    jitter = np.stack([_hash(cell.astype(int), 3), _hash(cell.astype(int), 4)], 1) - 0.5
    local = (np.stack([x - np.floor(x), q[:, 1] - row], 1) - 0.5 - jitter * s["random"] * 0.6) * s["gap"]
    lay(c, edge(_shape(local, s["shape"], s["size"] / 2), c.soft) * zone_mask(c, s), to_color(s["color"]), s["opacity"])


@tool("paint", "camo", **WHERE, colors=words("olive, tan, dark_brown", "colours separated by commas"), size=number(0.09, 0.02, 0.5, "size of the spots"))
def camo(c: Canvas, s: dict) -> None:
    """Camouflage."""
    names = [n.strip() for n in s["colors"].split(",")]
    for i, name in enumerate(names):
        value = layered(c.p / s["size"] + i * 7.3, 2, 20 + i)
        lay(c, np.clip((value - 0.56) * s["size"] / c.soft * 1.5 + 0.5, 0, 1) * zone_mask(c, s), to_color(name), s["opacity"])


@tool("paint", "gradient", **WHERE, color=color("white", "colour at the end"), direction=choice("down", ["down", "up"], "towards"), start=number(0.3, 0, 1, "where it begins"), end=number(1.0, 0, 1, "where it is complete"))
def gradient(c: Canvas, s: dict) -> None:
    """Soft change to another colour, dip dye."""
    mask = zone_mask(c, s)
    if not mask.any():
        return
    y = c.p[:, 1]
    low, high = y[mask].min(), y[mask].max()
    t = (high - y) / max(high - low, 1e-6)
    t = 1 - t if s["direction"] == "up" else t
    lay(c, smoothstep(s["start"], max(s["end"], s["start"] + 0.01), t) * mask, to_color(s["color"]), s["opacity"])


@tool("paint", "block", **WHERE, color=color("white", "colour of the area"), area=choice("top", ["top", "bottom", "left", "right", "middle", "sides", "shoulders", "band"], "which part"),
      at=number(0.5, 0, 1, "position of the border, 0 at the bottom, 1 at the top"), width=number(0.08, 0.005, 0.6, "width in metres for middle, sides and band"))
def block(c: Canvas, s: dict) -> None:
    """A large area in another colour: colour blocking, chest band, side panels, raglan shoulders."""
    mask = zone_mask(c, s)
    if not mask.any():
        return
    p = c.p
    low, high = p[mask][:, 1].min(), p[mask][:, 1].max()
    y = low + (high - low) * s["at"]
    distance = {"top": y - p[:, 1], "bottom": p[:, 1] - y, "left": -p[:, 0], "right": p[:, 0], "middle": np.abs(p[:, 0]) - s["width"] / 2, "sides": 0.35 * s["width"] - (np.abs(p[:, 0]) - np.abs(p[:, 2]) * 1.2),
                "shoulders": y - p[:, 1] - np.abs(p[:, 0]) * 0.8 + 0.06, "band": np.abs(p[:, 1] - y) - s["width"] / 2}[s["area"]]
    if s["area"] == "band":
        mask = mask & (c.zone != SLEEVE)
    lay(c, edge(distance, c.soft) * mask, to_color(s["color"]), s["opacity"])


@tool("paint", "border", **WHERE, color=color("white", "colour"), at=choice("hem", ["hem", "sleeve", "neck", "front", "waist", "all"], "which edge"), width=number(0.02, 0.002, 0.3, "width in metres"),
      inset=number(0.0, 0, 0.3, "distance from the edge"), count=number(1, 1, 5, "number of lines"))
def border(c: Canvas, s: dict) -> None:
    """Coloured edge or rings along hem, sleeves, neck, front or waist. inset moves it inwards, for sport stripes."""
    names = ["hem", "sleeve", "neck", "front", "waist"] if s["at"] == "all" else [s["at"]]
    mask = zone_mask(c, s)
    for name in names:
        distance = c.attr(f"to_{name}")
        for i in range(int(s["count"])):
            middle = s["inset"] + s["width"] * (0.5 + i * 1.8)
            lay(c, edge(np.abs(distance - middle) - s["width"] / 2, c.soft) * mask, to_color(s["color"]), s["opacity"])


@tool("paint", "side_stripe", **WHERE, color=color("white", "colour"), width=number(0.02, 0.003, 0.15, "width in metres"), count=number(1, 1, 4, "number of stripes"))
def side_stripe(c: Canvas, s: dict) -> None:
    """Stripes down the outside of trousers and sleeves, as on tracksuits."""
    p, m, region = np.abs(c.p[:, 0]), c.m, c.region
    mask = zone_mask(c, s)
    legs, arms = np.isin(region, [LEG_L, LEG_R]) | ((region == TORSO) & c.trousers), np.isin(region, [ARM_L, ARM_R])
    z = c.p[:, 2]
    outer = np.where(legs, p > m.leg_center(np.clip((m.crotch - c.p[:, 1]) / m.crotch, 0, 1))[:, 0], c.n[:, 1] > 0)
    line = np.full(len(p), 9.0)
    for i in range(int(s["count"])):
        line = np.minimum(line, np.abs(z - (i - (s["count"] - 1) / 2) * s["width"] * 1.7) - s["width"] / 2)
    lay(c, edge(line, c.soft) * mask * outer * (legs | arms), to_color(s["color"]), s["opacity"])


@tool("paint", "print", **WHERE, shape=choice("star", ["star", "heart", "circle", "ring", "bolt", "skull", "smile", "flower", "tree", "mountain", "cat", "text"], "picture"), text=words(None, "letters or number for the shape text"),
      color=color("white", "colour"), color2=color(None, "second colour"), size=number(0.14, 0.01, 0.6, "size in metres"), x=number(0, -0.5, 0.5, "to the left of the figure (+)"), y=number(0.62, -0.5, 1.2, "height, 0 crotch, 1 neck"),
      side=choice("front", ["front", "back"], "side"), image=words(None, "path of a picture file instead of a shape"))
def print_(c: Canvas, s: dict) -> None:
    """A picture, logo, word or number on the chest or back."""
    m, sign = c.m, 1 if s["side"] == "front" else -1
    x = (c.p[:, 0] - s["x"]) * sign
    y = c.p[:, 1] - m.torso_y(s["y"])
    facing = (c.p[:, 2] * sign > -0.02) & (c.n[:, 2] * sign > 0.15) & (np.abs(c.p[:, 0]) < m.shoulder[0] * 1.6)
    mask = zone_mask(c, s) * facing
    if s["image"] or s["shape"] == "text":
        picture = Image.open(Path(c.folder) / s["image"]).convert("RGBA") if s["image"] else _letters(s["text"] or "?", to_color(s["color"]), to_color(s["color2"]) if s["color2"] else None)
        w, h = picture.size
        scale = s["size"] / max(w, h)
        px, py = x / scale + w / 2, h / 2 - y / scale
        inside = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1) & (mask > 0)
        data = np.asarray(picture, float) / 255
        sample = data[np.clip(py, 0, h - 1).astype(int), np.clip(px, 0, w - 1).astype(int)]
        a = (sample[:, 3] * inside * s["opacity"])[:, None]
        c.color = c.color * (1 - a) + sample[:, :3] * a
        return
    q = np.stack([x, y], 1)
    if s["color2"]:
        lay(c, edge(_shape(q, s["shape"], s["size"] / 2) - s["size"] * 0.05, c.soft) * mask, to_color(s["color2"]), s["opacity"])
    lay(c, edge(_shape(q, s["shape"], s["size"] / 2), c.soft) * mask, to_color(s["color"]), s["opacity"])


def _shape(q: np.ndarray, name: str, r: float) -> np.ndarray:
    """Signed distance (roughly) of simple pictures with radius r."""
    x, y = q[:, 0] / r, q[:, 1] / r
    d = np.hypot(x, y)
    a = np.arctan2(x, y)
    if name in ("dot", "circle"):
        v = d - 1
    elif name == "ring":
        v = np.abs(d - 0.8) - 0.2
    elif name == "star":
        k = np.abs((a / (2 * np.pi / 5) + 0.5) % 1 - 0.5) * 2 * np.pi / 5
        v = (d * np.cos(k) * 0.32 + d * np.sin(k) * 0.95 * 0.98) - 0.32
        v = v * 1.6
    elif name == "heart":
        hx, hy = x * 1.22, y * 1.22 + 0.12
        v = (hx ** 2 + hy ** 2 - 1 - np.cbrt(hx ** 2 * hy ** 3)) * 0.6
    elif name == "flower":
        v = np.minimum(np.where(d > 0.22, d - (0.62 + 0.36 * np.cos(a * 5)), 1), 1)
    elif name == "bolt":
        v = np.minimum(np.maximum.reduce([np.abs(x - 0.10 - y * 0.35) - 0.24, -y - 0.05, y - 0.95]), np.maximum.reduce([np.abs(x + 0.02 - y * 0.35) - 0.20 * (y + 1.0).clip(0, 1) - 0.03, y - 0.15, -y - 0.98]))
    elif name == "skull":
        head = np.minimum(np.hypot(x, (y - 0.18) * 1.1) - 0.78, np.maximum(np.abs(x) - 0.42, np.abs(y + 0.62) - 0.30))
        holes = np.minimum.reduce([np.hypot(np.abs(x) - 0.32, y - 0.12) - 0.22, np.maximum(np.abs(x) * 1.6 + (y + 0.22) - 0.05, -(y + 0.36)), np.maximum(np.abs(np.abs(x) - 0.14) - 0.035, np.abs(y + 0.74) - 0.18)])
        v = np.maximum(head, -holes)
    elif name == "smile":
        eyes = np.hypot(np.abs(x) - 0.32, (y - 0.25) * 0.7) - 0.12
        mouth = np.maximum(np.abs(d - 0.55) - 0.07, y + 0.12)
        v = np.maximum(d - 1, -np.minimum(eyes, mouth))
    elif name == "tree":
        v = np.minimum.reduce([np.maximum(np.abs(x) * 1.2 + (y - 0.95 + i * 0.45) * 0.75, -(y - 0.30 + i * 0.45)) for i in range(3)] + [np.maximum(np.abs(x) - 0.12, np.abs(y + 0.80) - 0.2)])
    elif name == "mountain":
        big, small = np.maximum(np.abs(x + 0.2) * 0.9 + y - 0.65, -(y + 0.6)), np.maximum(np.abs(x - 0.5) * 0.9 + y - 0.15, -(y + 0.6))
        v = np.minimum(big, small)
    else:
        ears = np.maximum(np.abs(np.abs(x) - 0.55) * 1.5 + (y - 0.95) * 0.75, -(y - 0.2))
        face = np.hypot(x * 0.95, (y + 0.12) * 1.15) - 0.85
        holes = np.minimum(np.hypot(np.abs(x) - 0.34, (y + 0.02) * 0.8) - 0.12, np.maximum(np.abs(x) * 1.2 - (y + 0.42), y + 0.30))
        v = np.maximum(np.minimum(ears, face), -holes)
    return v * r


def _letters(text: str, rgb: np.ndarray, outline: np.ndarray | None) -> Image.Image:
    try:
        font = ImageFont.truetype("arialbd.ttf", 200)
    except OSError:
        font = ImageFont.load_default(200)
    box = font.getbbox(text, stroke_width=14)
    image = Image.new("RGBA", (int(box[2] - box[0]) + 8, int(box[3] - box[1]) + 8), tuple(int(v * 255) for v in rgb) + (0,))
    as_int = lambda v: tuple(int(x * 255) for x in v)
    ImageDraw.Draw(image).text((4 - box[0], 4 - box[1]), text, font=font, fill=as_int(rgb), stroke_width=14 if outline is not None else 0, stroke_fill=as_int(outline) if outline is not None else None)
    return image


@tool("paint", "patches", **WHERE, color=color("denim light", "colour of the patches"), count=number(2, 1, 8, "number"), size=number(0.06, 0.02, 0.2, "size in metres"), seed=number(1, 0, 999, "other places"))
def patches(c: Canvas, s: dict) -> None:
    """Sewn-on repair patches with visible stitches."""
    rng, mask = np.random.default_rng(int(s["seed"])), zone_mask(c, s)
    front = np.nonzero(mask & (np.abs(c.n[:, 2]) > 0.75))[0]
    q = c.p[:, :2]
    for i in range(int(s["count"])):
        if not len(front):
            return
        chosen = front[rng.integers(len(front))]
        turn, half = rng.uniform(-0.3, 0.3), s["size"] / 2 * rng.uniform(0.8, 1.2)
        local = (q - q[chosen]) @ np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        box = np.maximum(np.abs(local[:, 0]) - half, np.abs(local[:, 1]) - half * 0.9)
        same = (np.sign(c.n[:, 2]) == np.sign(c.n[chosen, 2])) & (np.abs(c.p[:, 2] - c.p[chosen, 2]) < s["size"])
        lay(c, edge(box, c.soft) * mask * same, to_color(s["color"]), s["opacity"])
        stitch = edge(np.abs(box + half * 0.16) - half * 0.05, c.soft) * (np.sin((local[:, 0] + local[:, 1]) / half * 14) > -0.2)
        lay(c, stitch * mask * same, mix(s["color"], "#ffffff", 0.55), 0.8 * s["opacity"])


@tool("paint", "dirt", **WHERE, color=color("#4a3b2c", "colour of the dirt"), amount=number(0.4, 0, 1, "how much"), low=flag(True, "mostly near the ground and hems"), seed=number(1, 0, 999, "other places"))
def dirt(c: Canvas, s: dict) -> None:
    """Stains and dust, for workers, thieves and homeless people."""
    value = layered(c.p / 0.09, 4, int(s["seed"]))
    level_ = 0.72 - 0.30 * s["amount"]
    if s["low"]:
        level_ = level_ + 0.20 * np.clip(c.p[:, 1] / c.m.height * 1.8, 0, 1)
    lay(c, smoothstep(level_, level_ + 0.14, value) * zone_mask(c, s), to_color(s["color"]), 0.65 * s["opacity"])


@tool("paint", "splatter", **WHERE, color=color("white", "colour"), amount=number(0.3, 0, 1, "how much"), size=number(0.02, 0.004, 0.1, "size of the drops"), seed=number(1, 0, 999, "other places"))
def splatter(c: Canvas, s: dict) -> None:
    """Drops of paint."""
    value = noise(c.p / s["size"], int(s["seed"])) * 0.75 + noise(c.p / s["size"] / 4, int(s["seed"]) + 9) * 0.25
    level_ = 0.93 - 0.28 * s["amount"]
    lay(c, np.clip((value - level_) * s["size"] / c.soft * 2 + 0.5, 0, 1) * (value > level_ - 0.05) * zone_mask(c, s), to_color(s["color"]), s["opacity"])


@tool("paint", "knit", **WHERE, size=number(0.014, 0.004, 0.05, "size of one stitch"), strength=number(0.5, 0, 1, "contrast"))
def knit(c: Canvas, s: dict) -> None:
    """Coarse knitting."""
    q = cloth_position(c) / s["size"]
    v = np.abs((q[:, 0] % 1) - 0.5)
    wave = np.sin((q[:, 1] * 1.6 + v * 1.6) * 2 * np.pi)
    dark = np.clip(0.35 + 0.35 * wave, 0, 1) * 0.6 + smoothstep(0.36, 0.5, v) * 0.5
    lay(c, np.clip(dark, 0, 1) * zone_mask(c, s), shift(c.base, value=0.62), 0.55 * s["strength"] * s["opacity"])


@tool("paint", "weave", **WHERE, color=color(None, "colour of the gaps, nothing takes a darker tone"), size=number(0.010, 0.002, 0.05, "width of one strand in metres"))
def weave(c: Canvas, s: dict) -> None:
    """Woven straw or wicker, for hats and baskets."""
    ring = c.attr("ring") if "ring" in c.surface.piece.mesh.attrs else c.p[:, 1]
    q = np.where(ring > 0, ring, c.p[:, 1]) / s["size"]
    around = np.arctan2(c.p[:, 0], c.p[:, 2] + 1e-6) * 30
    strand = np.abs((q % 1) - 0.5) * 2
    across = np.sin(around + np.floor(q) * np.pi)
    gap = to_color(s["color"]) if s["color"] else shift(c.base, value=0.70)
    mask = zone_mask(c, s) & (c.zone != ZONES["trim"])
    lay(c, smoothstep(0.62, 1.0, strand) * mask, gap, 0.75 * s["opacity"])
    lay(c, smoothstep(0.55, 1.0, across) * (1 - strand) * mask, gap, 0.45 * s["opacity"])
    lay(c, smoothstep(0.4, 1.0, -across) * (1 - strand) * mask, mix(c.base, "#ffffff", 0.45), 0.5 * s["opacity"])


@tool("paint", "denim", **WHERE, fade=number(0.5, 0, 1, "washed out on thighs, knees and seat"), texture=number(0.4, 0, 1, "visible threads"))
def denim(c: Canvas, s: dict) -> None:
    """Jeans look: faded thighs and fine threads."""
    m, p, mask = c.m, c.p, zone_mask(c, s)
    t = np.clip((m.crotch - p[:, 1]) / m.crotch, -0.3, 1)
    center = m.leg_center(np.clip(t, 0, 1))[:, 0]
    middle = np.exp(-((np.abs(p[:, 0]) - center) / (0.045 * m.unit * m.girth)) ** 2)
    where = middle * (np.exp(-((t - 0.24) / 0.17) ** 2) + 0.7 * np.exp(-((t - 0.52) / 0.08) ** 2)) * (np.abs(c.n[:, 2]) > 0.2)
    lay(c, np.clip(where * (0.7 + 0.5 * layered(p / 0.03, 2, 4)), 0, 1) * mask, mix(c.base, "#eef3f8", 0.55), 0.75 * s["fade"] * s["opacity"])
    q = cloth_position(c) / 0.004
    threads = noise(np.stack([q[:, 0] * 1.5, q[:, 1] * 0.12, q[:, 0] * 0], 1), 6)
    lay(c, threads * mask, mix(c.base, "#ffffff", 0.5), 0.22 * s["texture"] * s["opacity"])
