"""Paints the whole figure into one texture: colours, patterns, seams, folds and soft baked shadows."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..body.measures import Measures
from ..body.skin import ARM_L, ARM_R, LEG_L, LEG_R, TORSO
from ..clothes.dresser import COLLAR, DETAIL, INSIDE, MAIN, METAL, POCKET, SLEEVE, SOLE, TRIM, Piece
from ..body.skin import HEAD
from ..core.colors import color as to_color
from ..body.skin import HEAD
from ..core.colors import mix, shift
from ..core.math3d import smoothstep
from ..core.registry import TOOLS
from .atlas import Canvas, Surface, ambient_light, bleed, layout
from .brush import cloth_position, edge, lay
from .face import paint_eyeball, paint_skin
from .noise import layered, noise


def paint(m: Measures, pieces: list[Piece], face: dict, scalps: list, size: int, folder: str) -> tuple[list[Surface], Image.Image]:
    surfaces, canvases, ids = layout(m, pieces, size)
    ambient_light(surfaces)
    picture = np.full((size * size, 3), 0.5)

    for canvas in canvases:
        piece = canvas.surface.piece
        if not len(canvas.index):
            continue
        canvas.m, canvas.folder, canvas.size = m, folder, size
        canvas.soft = _pixel_size(canvas)
        canvas.trousers = piece.look.get("trousers", False)
        canvas.base = to_color(piece.colors["color"])
        canvas.color = np.tile(canvas.base, (len(canvas.index), 1))

        strength = face["skin"]["shading"]
        if piece.kind == "skin":
            paint_skin(canvas, face, scalps)
            _shade(canvas, strength * np.where(canvas.region == HEAD, 0.38, 0.70), np.array([0.90, 0.58, 0.48]))
        elif piece.kind == "eye":
            paint_eyeball(canvas, face["eyes"])
            _shade(canvas, strength * 0.7, np.array([0.55, 0.50, 0.58]))
        elif piece.kind == "hair":
            _hair(canvas, piece, strength)
        else:
            _cloth(canvas, piece, strength)
        picture[canvas.index] = canvas.color

    image = bleed(np.clip(picture, 0, 1), ids, size)
    return surfaces, Image.fromarray((image * 255 + 0.5).astype("u1"))


def _pixel_size(c: Canvas) -> float:
    """About one and a half pixels in metres."""
    s = c.surface
    a, b = s.metric[s.tris[:, 0]] - s.metric[s.tris[:, 1]], s.uv[s.tris[:, 0]] - s.uv[s.tris[:, 1]]
    length = np.linalg.norm(b, axis=1)
    ok = length > 1e-5
    return float(np.median(np.linalg.norm(a, axis=1)[ok] / length[ok])) * 1.5 / c.size


def _shade(c: Canvas, strength: float | np.ndarray, tint: np.ndarray) -> None:
    """Soft shadows in creases with a warm colour instead of grey, a little light from above."""
    light = np.clip(c.light, 0, 1)
    dark = np.clip((0.90 - light) / 0.75, 0, 1) ** 1.25
    c.color = c.color * (1 - (dark * 0.80 * strength)[:, None] * (1 - tint))
    up = c.n[:, 1]
    c.color = c.color * (1 + strength * (0.05 * np.clip(up, 0, 1) - 0.09 * np.clip(-up, 0, 1)))[:, None]


def _hair(c: Canvas, piece: Piece, strength: float) -> None:
    m, base, attrs = c.m, c.base, piece.mesh.attrs
    dark, light = shift(base, hue=-0.012, saturation=1.10, value=0.58), mix(shift(base, hue=0.012, value=1.16), "#fff1dd", 0.12)
    y, hh = c.p[:, 1], m.head_height
    height = (y - m.chin) / hh

    if "strand" in attrs:
        q = np.abs(np.clip(c.attr("strand"), -1, 1))
        lay(c, 1 - smoothstep(0.0, 0.75, q), light, 0.38 * strength)
        lay(c, smoothstep(0.62, 1.0, q), dark, 0.62 * strength)
    if "u" in attrs and not piece.look.get("bumps"):
        u = c.attr("u") * 260 if not piece.look.get("beard") else c.attr("u") * 420
        fine = noise(np.stack([u, c.attr("v") * 4, np.zeros(len(u))], 1), 5)
        lay(c, smoothstep(0.55, 0.80, fine), dark, 0.30 * strength)
        lay(c, smoothstep(0.60, 0.85, 1 - fine), light, 0.22 * strength)
    if piece.look.get("bumps"):
        curls = noise(c.p / (hh * 0.055), 3)
        lay(c, smoothstep(0.6, 0.15, curls), dark, 0.34 * strength)
        lay(c, smoothstep(0.62, 0.85, curls), light, 0.40 * strength)
    if "braid" in attrs:
        t = c.attr("braid")
        cross = np.abs(((t + c.attr("strand") * 0.35) % 1) - 0.5)
        lay(c, smoothstep(0.38, 0.5, cross), dark, 0.8 * strength)

    if not piece.look.get("beard"):
        wobble = 0.030 * np.sin(np.arctan2(c.p[:, 0], c.p[:, 2]) * 11) + 0.008 * np.sin(np.arctan2(c.p[:, 0], c.p[:, 2]) * 37)
        ring = np.exp(-((height + wobble - 0.86) / 0.028) ** 2) * (np.abs(c.n[:, 1]) < 0.95)
        lay(c, ring, mix(light, "#ffffff", 0.35), 0.50 * strength)
        lay(c, smoothstep(1.0, 1.12, height), dark, 0.25 * strength)
    if piece.colors.get("tip_color"):
        v = c.attr("v") if "v" in attrs else np.zeros(len(y))
        lay(c, smoothstep(0.45, 0.85, v + 0.10 * noise(c.p / (hh * 0.08), 4)), to_color(piece.colors["tip_color"]), 0.95)
    zone = c.zone
    lay(c, (zone == INSIDE) * 1.0, shift(base, value=0.66), 1.0)
    if piece.colors.get("detail_color"):
        lay(c, (zone == DETAIL) * 1.0, to_color(piece.colors["detail_color"]), 1.0)
    _shade(c, strength * 0.7, np.array([0.56, 0.42, 0.44]))


def _cloth(c: Canvas, piece: Piece, strength: float) -> None:
    base, colors, zone = c.base, piece.colors, c.zone
    given = lambda name, otherwise: to_color(colors[name]) if colors.get(name) else otherwise
    trim = given("trim_color", shift(base, value=0.88))
    lay(c, (zone == SLEEVE) * 1.0, given("sleeve_color", base))
    lay(c, (zone == COLLAR) * 1.0, given("collar_color", given("trim_color", mix(base, "#ffffff", 0.05))))
    lay(c, (zone == TRIM) * 1.0, trim)
    lay(c, (zone == POCKET) * 1.0, given("pocket_color", shift(base, value=0.95)))
    lay(c, (zone == SOLE) * 1.0, given("sole_color", base))
    if piece.look.get("rib_hat"):
        ribs = np.sin(np.arctan2(c.p[:, 0], c.p[:, 2] - c.m.head_center[2]) * 44) * 0.5 + 0.5
        c.color = c.color * (1 - 0.24 * strength * ribs * np.isin(zone, [MAIN, TRIM]))[:, None]

    for item in piece.paint:
        TOOLS["paint"][item["type"]].build(c, item)

    if "to_hem" in piece.mesh.attrs and piece.kind == "cloth":
        _sewing(c, piece, trim, base)
        _folds(c, piece, strength)
    lay(c, (zone == DETAIL) * 1.0, given("detail_color", mix(base, "#ffffff", 0.45) if base.mean() < 0.35 else shift(base, value=0.42)))
    lay(c, (zone == METAL) * 1.0, given("metal_color", to_color("brass")))
    lay(c, (zone == INSIDE) * 1.0, given("lining", shift(base, value=0.50)))
    cloth_grain = layered(c.p / (0.10 * c.m.unit), 2, 11)
    c.color = c.color * (1 + 0.10 * strength * (cloth_grain - 0.5))[:, None]
    _shade(c, strength, np.array([0.40, 0.36, 0.46]))


def _sewing(c: Canvas, piece: Piece, trim: np.ndarray, base: np.ndarray) -> None:
    """Seams, ribbed cuffs, waistbands, zips. They show what kind of garment it is."""
    look, u, soft = piece.look, c.m.unit, c.soft
    hem, sleeve, neck, front, waist = (c.attr(f"to_{n}") for n in ("hem", "sleeve", "neck", "front", "waist"))
    own = np.isin(c.zone, [MAIN, SLEEVE])
    dark, light = shift(base, value=0.72), mix(base, "#ffffff", 0.20)

    def rib(distance, width):
        band = (distance < width) & own
        lay(c, band * 1.0, trim)
        q = cloth_position(c)[:, 0]
        lay(c, band * (np.sin(q / (0.011 * u) * 2 * np.pi) * 0.5 + 0.5), shift(trim, value=0.74), 0.75)
        lay(c, edge(np.abs(distance - width) - 0.0025 * u, soft) * own, shift(trim, value=0.55), 0.8)

    def band(distance, width, rgb):
        lay(c, edge(distance - width, soft) * own, rgb)
        lay(c, edge(np.abs(distance - width) - 0.0022 * u, soft) * own, shift(rgb, value=0.62), 0.8)

    def stitch(distance, at):
        lay(c, edge(np.abs(distance - at) - 0.0016 * u, soft) * own, dark, 0.55)

    if look.get("rib_hat"):
        return
    if look.get("rib_hem"):
        rib(hem, 0.040 * u)
    if look.get("rib_cuff"):
        rib(sleeve, 0.036 * u)
    if look.get("rib_top"):
        rib(waist, 0.030 * u)
    if look.get("band_cuff"):
        band(sleeve, 0.030 * u, trim)
    if look.get("band_hem"):
        band(hem, 0.030 * u, trim)
    if piece.colors.get("trim_color") and not look.get("trousers"):
        band(neck, 0.016 * u, trim)
        if not look.get("rib_cuff") and not look.get("band_cuff"):
            band(sleeve, 0.014 * u, trim)
        if not look.get("rib_hem"):
            band(hem, 0.014 * u, trim)
    else:
        for distance in (hem, sleeve):
            stitch(distance, 0.016 * u)
        stitch(neck, 0.012 * u)

    if look.get("waistband") in ("band", "elastic"):
        width = 0.032 * u
        band(waist, width, trim if piece.colors.get("trim_color") else shift(base, value=0.90))
        if look["waistband"] == "elastic":
            lay(c, (waist < width) * own * (np.sin(cloth_position(c)[:, 0] / (0.012 * u) * 2 * np.pi) * 0.5 + 0.5), shift(base, value=0.62), 0.6)
        elif look.get("trousers"):
            theta = np.arctan2(c.p[:, 0], c.p[:, 2])
            loops = np.min([np.abs(np.abs(theta) - a) for a in (0.62, 1.75, 2.7)], 0) * 0.1 * u
            lay(c, edge(loops - 0.0045 * u, soft) * (waist < width * 1.1) * own, shift(base, value=0.68), 0.9)

    x, y, z = c.p.T
    if look.get("trousers"):
        m = c.m
        fly = (z > 0) & (y > m.torso_y(0.02)) & own & (waist > 0.032 * u)
        lay(c, edge(np.abs(x - 0.016 * u * smoothstep(m.torso_y(0.0), m.torso_y(0.12), y)) - 0.0018 * u, soft) * fly, dark, 0.8)
        lay(c, edge(np.abs(x) - 0.0018 * u, soft) * (z < 0) * (y > m.crotch) * own, dark, 0.7)
        curve_ = np.hypot((np.abs(x) - 0.095 * u * m.girth) / 0.050, (y - m.torso_y(0.34)) / 0.062) - u
        pocket = (z > 0) & (y < m.torso_y(0.40)) & (np.abs(x) < 0.098 * u * m.girth) & own & (waist > 0.032 * u)
        lay(c, edge(np.abs(curve_) * 0.05 - 0.0018 * u, soft) * pocket, dark, 0.75)
        t = np.clip((m.crotch - y) / m.crotch, 0, 1)
        outer = np.abs(x) > m.leg_center(t)[:, 0]
        lay(c, edge(np.abs(z) - 0.0016 * u, soft) * outer * own * np.isin(c.region, [LEG_L, LEG_R]), dark, 0.55)
        if look.get("crease_line"):
            lay(c, edge(np.abs(np.abs(x) - m.leg_center(t)[:, 0]) - 0.0022 * u, soft) * (z > 0) * np.isin(c.region, [LEG_L, LEG_R]) * own, light, 0.8)
            lay(c, edge(np.abs(np.abs(x) - m.leg_center(t)[:, 0] - 0.004 * u) - 0.0022 * u, soft) * (z > 0) * np.isin(c.region, [LEG_L, LEG_R]) * own, dark, 0.6)
    if look.get("close") in ("buttons", "zip") and not look.get("open"):
        middle = (z > 0) & own & (np.abs(c.attr("arm")) > 0) & (c.zone == MAIN)
        if look["close"] == "zip":
            lay(c, edge(np.abs(x) - 0.0055 * u, soft) * middle, to_color(piece.colors["detail_color"]) if piece.colors.get("detail_color") else to_color("steel"))
            lay(c, (np.sin(y / (0.0055 * u) * 2 * np.pi) > 0) * edge(np.abs(x) - 0.004 * u, soft) * middle, np.array([0.25, 0.26, 0.28]), 0.6)
            for side in (1, -1):
                lay(c, edge(np.abs(x - side * 0.013 * u) - 0.0015 * u, soft) * middle, dark, 0.7)
        else:
            for side in (1, -1):
                lay(c, edge(np.abs(x - side * 0.017 * u) - 0.0014 * u, soft) * middle, dark, 0.55)
    if look.get("open") and look.get("close") == "zip":
        lay(c, edge(front - 0.006 * u, soft) * own, to_color("steel"))


def _folds(c: Canvas, piece: Piece, strength: float) -> None:
    """Painted wrinkles where cloth bends: elbows, knees, armpits, crotch and above the hem."""
    m, u, p = c.m, c.m.unit, c.p
    if not np.isin(c.region, [TORSO, ARM_L, ARM_R, LEG_L, LEG_R]).any():
        return
    axial, arm, leg = c.attr("axial"), c.attr("arm"), c.attr("leg")
    warp = layered(p / (0.055 * u), 2, 31) * 1.0

    def crease(along, count, seed):
        wave = np.sin((along * count + warp + seed) * 2 * np.pi)
        return smoothstep(0.35, 1.0, wave), smoothstep(0.2, 0.95, -wave)

    where = np.zeros(len(p))
    along = p[:, 1] / u
    on_arm = np.isin(c.region, [ARM_L, ARM_R])
    where += on_arm * (np.exp(-((arm - 0.50) / 0.10) ** 2) + 0.45 * np.exp(-((arm - 0.85) / 0.12) ** 2))
    along = np.where(on_arm, arm * 0.55, along)
    on_leg = np.isin(c.region, [LEG_L, LEG_R])
    where += on_leg * (0.8 * np.exp(-((leg - 0.52) / 0.07) ** 2) + 0.75 * np.exp(-((leg - 0.88) / 0.10) ** 2) + 0.7 * np.exp(-(np.maximum(leg, 0) / 0.09) ** 2) * np.exp(-(np.abs(p[:, 0]) / (0.05 * u)) ** 2))
    body = c.region == TORSO
    where += body * (0.8 * np.exp(-((arm + 0.10) / 0.09) ** 2) * (axial < 0.80) + 0.45 * np.exp(-((axial - 0.42) / 0.10) ** 2) * np.clip(np.abs(p[:, 0]) / (0.09 * u), 0, 1))
    where = np.where(piece.look.get("crease_line", False), where * 0.5, where) * np.isin(c.zone, [MAIN, SLEEVE])

    dark, light = crease(along, 17, 0.0)
    c.color = c.color * (1 - 0.15 * strength * np.clip(dark * where, 0, 1))[:, None]
    c.color = c.color + (1 - c.color) * (0.08 * strength * np.clip(light * where, 0, 1))[:, None]
