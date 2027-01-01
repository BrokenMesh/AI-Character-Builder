"""Settings for the figure and the modelled parts of the face: ears, nose, eyeballs with lids."""

from __future__ import annotations

import numpy as np

from ..clothes.dresser import MAIN, Dresser, Piece
from ..core.math3d import lerp, smoothstep, unit
from ..core.mesh import Mesh, merge
from ..core.registry import choice, color, flag, number, tool

EYE_WHITE, LID = 0, 1


def _nothing(*_):
    return None


BODY = dict(
    sex=choice("male", ["male", "female"], "sets fitting defaults for shoulders, waist, hips, bust and neck"),
    height=number(1.7, 0.4, 2.6, "height in metres without hair"),
    heads=number(5.0, 2.0, 8.0, "body height in head lengths: 2.5 chibi, 3.5 cute, 5 cartoon, 7 realistic"),
    girth=number(1.1, 0.7, 1.8, "general thickness of the body, small figures need 1.2 to 1.4"),
    weight=number(1.0, 0.6, 2.2, "slim to heavy"),
    muscle=number(0.3, 0, 1.5, "muscles on arms and legs"),
    shoulders=number(1.0, 0.6, 1.6, "width of the shoulders"),
    chest=number(1.0, 0.7, 1.5, "width of the ribcage"),
    waist=number(1.0, 0.6, 1.5, "width of the waist"),
    hips=number(1.0, 0.7, 1.5, "width of the hips"),
    bust=number(0.0, 0, 1.2, "bust"),
    belly=number(0.0, 0, 2.0, "round belly"),
    butt=number(1.0, 0, 2, "buttocks"),
    depth=number(1.0, 0.7, 1.5, "thickness from front to back"),
    neck_width=number(1.0, 0.5, 2.2, "width of the neck"),
    neck_length=number(1.0, 0.2, 3, "length of the neck"),
    limbs=number(1.0, 0.6, 1.7, "thickness of arms and legs"),
    taper=number(1.0, 0.6, 2.0, "thickness at wrists and ankles, above 1 gives tube limbs like toys"),
    arm_length=number(1.0, 0.7, 1.4, "length of the arms"),
    leg_length=number(1.0, 0.6, 1.3, "length of the legs compared to the torso"),
    thighs=number(1.0, 0.6, 1.6, "thickness of the thighs"),
    stance=number(1.0, -1, 6, "distance between the feet"),
    hand_size=number(1.0, 0.6, 2.0, "size of the hands"),
    hands=choice("fingers", ["fingers", "mitten"], "three fingers and a thumb, or simple mitten hands"),
    foot_size=number(1.0, 0.6, 2.0, "size of the feet"),
    foot_width=number(1.0, 0.7, 1.6, "width of the feet"),
    posture=number(1.0, -1, 3, "curve of the back"),
    arm_angle=number(48, 0, 75, "arms in the rest pose, degrees below horizontal, only matters for rigging"),
)
FEMALE = dict(shoulders=0.92, chest=0.94, waist=0.86, hips=1.06, bust=0.42, neck_width=0.86, limbs=0.94, muscle=0.12, thighs=1.06, hand_size=0.92, foot_size=0.92)

HEAD = dict(
    width=number(0.90, 0.6, 1.4, "width compared to the height"),
    depth=number(0.94, 0.6, 1.4, "from face to back of the head"),
    jaw=number(1.0, 0.6, 1.5, "width of the jaw, above 1.1 looks strong or heavy"),
    chin=number(1.0, 0.4, 1.7, "width of the chin, low is pointed, high is round or square"),
    cheeks=number(1.0, 0.85, 1.25, "round cheeks"),
    crown=number(1.0, 0.7, 1.2, "width at the top, low gives an egg shape"),
    squareness=number(0.15, 0, 1, "0 round, 1 boxy"),
    neck_blend=number(0.0, 0, 1, "1 lets the head flow into the neck without a jaw, like a balloon"),
    forward=number(1.0, -4, 6, "moves the head forward"),
)

EYES = dict(
    style=choice("anime", ["anime", "round", "oval", "dot", "ball", "closed", "happy"], "ball is a real sphere with eyelids, all others are painted"),
    color=color("blue", "iris"),
    size=number(1.0, 0.4, 2.0, "size"),
    height=number(0.40, 0.2, 0.7, "height on the face, 0 chin, 1 top of the head"),
    distance=number(1.0, 0.5, 1.7, "distance between the eyes"),
    wide=number(1.0, 0.5, 1.6, "width compared to the height"),
    tilt=number(0, -25, 25, "degrees, positive lifts the outer corners"),
    lid=number(0.12, 0, 0.9, "how far the upper lid is closed, 0.45 tired, 0.6 stoned"),
    lower_lid=number(0.05, 0, 0.7, "how far the lower lid is closed"),
    lid_color=color(None, "eyelids or eye shadow"),
    iris=number(1.0, 0.3, 1.5, "size of iris and pupil"),
    look=number(0.0, -1, 1, "looks to its right (-) or left (+)"),
    lashes=number(0.3, 0, 1.5, "eyelashes"),
)
BROWS = dict(
    color=color(None, "default is a dark tone of the hair colour"),
    style=choice("soft", ["soft", "line", "block", "none"], "soft tapers to the outside, block is thick and square"),
    size=number(1.0, 0.3, 2.5, "thickness"),
    length=number(1.0, 0.4, 1.8, "length"),
    height=number(0.0, -0.1, 0.15, "moves them down or up"),
    angle=number(0, -35, 35, "positive looks angry, negative worried"),
    bend=number(0.4, -0.5, 1.5, "curve"),
    raise_left=number(0.0, -0.1, 0.12, "lifts one brow for a sceptical look"),
)
NOSE = dict(
    style=choice("button", ["none", "dot", "line", "button", "round", "wedge", "long"], "dot and line are painted, the others are modelled"),
    size=number(1.0, 0.4, 2.5, "size"),
    height=number(0.29, 0.1, 0.5, "height on the face"),
    red=number(0.25, 0, 1, "reddish tip"),
)
MOUTH = dict(
    style=choice("smile", ["smile", "neutral", "frown", "smirk", "open", "grin", "small", "lips", "cat", "none"], "expression"),
    width=number(1.0, 0.3, 2.2, "width"),
    height=number(0.17, 0.05, 0.4, "height on the face"),
    color=color(None, "lips"),
    thick=number(1.0, 0.4, 2.5, "thickness of the line"),
)
EARS = dict(
    style=choice("round", ["round", "pointed", "none"], "shape"),
    size=number(1.0, 0.4, 2.0, "size"),
    height=number(0.38, 0.2, 0.6, "height on the head"),
)
SKIN = dict(
    color=color("skin_fair", "skin colour"),
    blush=number(0.35, 0, 1, "red cheeks"),
    freckles=number(0.0, 0, 1, "freckles"),
    stubble=number(0.0, 0, 1, "beard shadow"),
    wrinkles=number(0.0, 0, 1, "lines of age"),
    tired=number(0.0, 0, 1, "dark rings under the eyes"),
    dirt=number(0.0, 0, 1, "dirty skin"),
    shading=number(1.0, 0, 1.6, "strength of the painted shadows on skin, hair and clothes"),
)

for _name, _settings, _text in (
    ("body", BODY, "Proportions of the body."), ("head", HEAD, "Shape of the head."), ("eyes", EYES, "Eyes, painted or modelled."), ("brows", BROWS, "Eyebrows."),
    ("nose", NOSE, "Nose."), ("mouth", MOUTH, "Mouth and expression."), ("ears", EARS, "Ears."), ("skin", SKIN, "Skin colour and details."),
):
    _nothing_named = lambda *_: None
    _nothing_named.__doc__ = _text
    tool("figure", _name, **_settings)(_nothing_named)


def on_face(d: Dresser, x: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Point and normal on the face. x in heads from the middle, h from chin to top."""
    m = d.m
    hit = d.project(np.array([[x * m.head_height, float(m.head_y(h)), m.head_height * 3]]), np.array([[0, 0, -1.0]]), "head")
    return hit["points"][0], hit["normals"][0]


def eye_place(m, eyes: dict) -> tuple[float, float, float, float]:
    """Middle and half size of the left eye in heads."""
    half = 0.105 * eyes["size"]
    return 0.172 * eyes["distance"] * m.head["width"] / 0.9, eyes["height"], half * eyes["wide"], half * 1.12


def build_face(d: Dresser, face: dict) -> None:
    from ..hair.barber import _ball
    m, hh = d.m, d.m.head_height

    if face["ears"]["style"] != "none":
        d.pieces.append(Piece("ears", _ears(d, face["ears"]), "skin", {"color": face["skin"]["color"]}))

    nose = face["nose"]
    if nose["style"] in ("button", "round", "wedge", "long"):
        point, normal = on_face(d, 0, nose["height"])
        w, h, out = {"button": (0.045, 0.036, 0.040), "round": (0.070, 0.062, 0.070), "wedge": (0.052, 0.085, 0.075), "long": (0.052, 0.080, 0.125)}[nose["style"]]
        ball = _ball(10, 7)
        shape = ball.verts.copy()
        if nose["style"] in ("wedge", "long"):
            up = np.clip(shape[:, 1], 0, 1)
            shape[:, 2] *= 1 - 0.75 * up
            shape[:, 0] *= 1 - 0.45 * up
            shape[:, 1] = np.where(shape[:, 1] > 0, shape[:, 1] * 1.35, shape[:, 1] * 0.55)
        size = nose["size"] * hh
        ball.verts = point + shape * [w * size, h * size, out * size] - normal * out * size * 0.25
        n = ball.normals()
        away = smoothstep(0.05, 0.75, shape[:, 2])[:, None]
        ball.attrs["soft_normal"] = unit(n * away + normal * (1 - away) * 1.2)
        ball.attrs["blend"] = 1 - away[:, 0]
        d.pieces.append(Piece("nose", d.sheet(ball, bone="Head"), "skin", {"color": face["skin"]["color"]}))

    if face["eyes"]["style"] == "ball":
        _eyeballs(d, face)


def _ears(d: Dresser, s: dict) -> Mesh:
    from ..hair.barber import _ball
    m, hh = d.m, d.m.head_height
    parts = []
    ball = _ball(10, 7)
    local = ball.verts[:, [2, 1, 0]].copy()
    size = s["size"] * hh
    shape = np.stack([local[:, 0] * 0.030, local[:, 1] * 0.090, local[:, 2] * 0.058], 1)
    shape[:, 2] *= 1 - 0.25 * (local[:, 1] < 0) * -local[:, 1]
    rim = np.hypot(local[:, 1], local[:, 2])
    outside = local[:, 0] > 0
    shape[:, 0] = np.where(outside, 0.022 - 0.020 * smoothstep(0.75, 0.0, rim), shape[:, 0])
    if s["style"] == "pointed":
        tip = smoothstep(0.1, 1.0, local[:, 1])
        shape[:, 1] += tip * 0.10
        shape[:, 0] += tip * 0.07
        shape[:, 2] -= tip * 0.02
    flare = np.radians(24)
    turn = np.array([[np.cos(flare), 0, -np.sin(flare)], [0, 1, 0], [np.sin(flare), 0, np.cos(flare)]])
    theta = np.radians(97)
    ray = np.array([[np.sin(theta), 0, np.cos(theta)]])
    center = np.array([[0, float(m.head_y(s["height"])), m.head_center[2]]])
    base = d.project(center + ray * hh * 2, -ray, "head")["points"][0]
    for side in (1, -1):
        mesh = ball.copy()
        mesh.verts = (base + (shape * size) @ turn.T + [0.008 * size, 0, -0.030 * size]) * [side, 1, 1]
        if np.linalg.det(np.eye(3)) and np.einsum("ij,ij->i", mesh.face_normals(), mesh.verts[mesh.faces[:, 0]] - mesh.verts.mean(0)).sum() < 0:
            from ..core.mesh import flip
            mesh = flip(mesh)
        mesh.attrs["ear"] = np.where(outside, smoothstep(0.92, 0.35, rim), 0)
        parts.append(d.sheet(mesh, bone="Head"))
    return merge(parts)


def _eyeballs(d: Dresser, face: dict) -> None:
    from ..hair.barber import _ball
    m, hh, s = d.m, d.m.head_height, face["eyes"]
    x, h, half_x, half_y = eye_place(m, s)
    radius = half_x * 0.98 * hh
    whites, lids = [], []
    for name, side in (("Left", 1), ("Right", -1)):
        point, normal = on_face(d, x * side, h)
        center = point - unit(normal * [0.7, 0.4, 1]) * radius * 0.42
        d.add_bone(f"{name}Eye", "Head", center, center + [0, 0, radius])
        ball = _ball(14, 9)
        local = ball.verts.copy()
        ball.verts = center + local * radius * [1, half_y / half_x / 1.12, 1]
        gaze = unit(np.array([s["look"] * 0.45, 0.02, 1.0]))
        ball.attrs["gaze"] = local - gaze
        whites.append(d.sheet(ball, bone=f"{name}Eye"))

        for upper, closed in ((True, s["lid"]), (False, s["lower_lid"])):
            if closed < 0.02:
                continue
            a = np.linspace(-1.75, 1.75, 13)
            start, stop = (np.radians(118), np.radians(96 - 172 * closed)) if upper else (np.radians(-70), np.radians(-52 + 80 * closed))
            tilt = np.radians(s["tilt"] + face["brows"]["angle"] * -0.35) * side
            rows = np.linspace(start, stop, 6)
            shell = []
            for r, thick in [(row, 1.075) for row in rows] + [(rows[-1], 0.99)]:
                lift = r + np.abs(a) ** 2 * 0.02
                ring = np.stack([np.sin(a) * np.cos(0.0), np.zeros(13), np.cos(a)], 1)
                p = np.stack([ring[:, 0], ring[:, 2] * np.sin(lift), ring[:, 2] * np.cos(lift)], 1)
                p = np.stack([p[:, 0] * np.cos(tilt) - p[:, 1] * np.sin(tilt), p[:, 0] * np.sin(tilt) + p[:, 1] * np.cos(tilt), p[:, 2]], 1)
                shell.append(center + p * radius * thick * [1, half_y / half_x / 1.12, 1])
            from ..core.mesh import grid
            from ..clothes.dresser import _outward
            lid = grid(np.array(shell))
            lid = _outward(lid, lid.verts - center)
            lids.append(d.sheet(lid, bone="Head"))
    d.pieces.append(Piece("eyes", merge(whites), "eye", {"color": s["color"]}, detail=1.6))
    if lids:
        d.pieces.append(Piece("eyelids", merge(lids), "skin", {"color": s["lid_color"] or face["skin"]["color"]}))
