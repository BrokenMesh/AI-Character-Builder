"""From a checked character to a finished model: body, clothes, hair, face, texture, skeleton."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from . import tools  # noqa: F401  registers all tools
from .body.face import build_face
from .body.measures import Measures, measure
from .body.rig import Rig, build_rig, deform, grip, hold, poses, skin_weights
from .body.skin import build_skin
from .clothes.dresser import Dresser, Piece
from .clothes.gear import pull_up_hood
from .core.config import DETAIL, Character, presets
from .core.registry import TOOLS, SettingError, suggest
from .output.render import Drawable, View, renderer
from .paint.atlas import Surface
from .paint.painter import paint


@dataclass
class Model:
    character: Character
    measures: Measures
    rig: Rig
    surfaces: list[Surface]
    texture: Image.Image
    notes: list[str]
    grips: dict[str, str]

    @property
    def triangles(self) -> int:
        return sum(len(s.tris) for s in self.surfaces)

    @property
    def top(self) -> float:
        return max(float(s.verts[:, 1].max()) for s in self.surfaces)

    def drawable(self, pose: str | dict = "relaxed") -> Drawable:
        """All parts in a pose."""
        turns = self.turns(pose) if isinstance(pose, str) else pose
        matrices = self.rig.skin_matrices(self.rig.pose(turns))
        verts, normals, tris, uv, start = [], [], [], [], 0
        for s in self.surfaces:
            v, n = deform(s.verts, s.normals, s.weights, matrices)
            verts.append(v), normals.append(n), uv.append(s.uv), tris.append(s.tris + start)
            start += len(v)
        return Drawable(np.concatenate(verts), np.concatenate(normals), np.concatenate(tris), np.concatenate(uv))

    def turns(self, pose: str) -> dict:
        """Joint angles of a pose. Hands that hold something stay closed."""
        known = poses(self.measures)
        if pose not in known:
            raise SettingError(f"pose {pose!r} does not exist{suggest(pose, known)}. Possible: {', '.join(known)}")
        turns = {k: v for k, v in known[pose].items() if k in self.rig.names}
        if pose == "hold" and self.grips:
            turns = {**known["relaxed"]}
            for hand, kind in self.grips.items():
                if kind == "stick":
                    turns |= hold(self.measures, hand)
        return self.with_grips(turns)

    def in_motion(self, name: str, turns: dict) -> dict:
        """A frame of an animation. Sticks stay upright in the fist, a full right hand waves with the left."""
        if name == "wave" and "right" in self.grips and "left" not in self.grips:
            turns = {_other_side(bone): (x, -y, -z) for bone, (x, y, z) in turns.items()}
        for hand, kind in self.grips.items():
            if kind == "stick":
                upper = f"{hand.title()}UpperArm"
                fixed = hold(self.measures, hand)
                swing = 0.25 * turns.get(upper, (0, 0, 0))[0]
                turns = turns | fixed | {upper: (fixed[upper][0] + swing, *fixed[upper][1:])}
        return self.with_grips(turns)

    def with_grips(self, turns: dict) -> dict:
        for hand in self.grips:
            turns = turns | {k: v for k, v in grip(hand).items() if k in self.rig.names}
        return turns

    def picture(self, yaw: float = 25, pose: str | None = None, part: str = "all", size: tuple = (600, 800), pitch: float = 6, wire: bool = False) -> Image.Image:
        """part: all, head, upper, feet or turn. turn shows everything from every side without moving the middle, for the browser."""
        item = self.drawable(pose or self.character.pose)
        m = self.measures
        high = float(item.verts[:, 1].max())
        if part == "all":
            focus, extent = framed(item.verts, yaw, pitch, size)
        elif part == "turn":
            low, wide = float(item.verts[:, 1].min()), 2 * float(np.hypot(item.verts[:, 0], item.verts[:, 2]).max())
            focus, extent = (0, (high + low) / 2, 0), max((high - low) * 1.10, wide * 1.04 * size[1] / size[0])
        else:
            tall = {"head": (high - m.chin) * 1.25, "upper": high - m.crotch, "feet": m.crotch * 0.7}[part]
            middle = {"head": (high + m.chin) / 2 - 0.02, "upper": (high + m.crotch) / 2, "feet": m.crotch * 0.3}[part]
            focus, extent = (0, middle, 0), tall * 1.05
        return renderer().render(item, self.texture, View(yaw, pitch, focus, extent, size), wire=wire)


def _other_side(bone: str) -> str:
    if bone.startswith("Left"):
        return "Right" + bone[4:]
    return "Left" + bone[5:] if bone.startswith("Right") else bone


def framed(verts: np.ndarray, yaw: float, pitch: float, size: tuple) -> tuple[tuple, float]:
    """Middle and height of a view that shows everything, also long things in the hand."""
    a, b = np.radians(yaw), np.radians(pitch)
    look = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    flat = np.stack([verts @ right, verts @ np.cross(look, right)], 1)
    middle, extent = (flat.min(0) + flat.max(0)) / 2, float(np.ptp(flat[:, 1]))
    for _ in range(3):
        distance = extent / 2 / np.tan(np.radians(11))
        seen = (flat - middle) / (1 - (verts @ look)[:, None] / distance)
        middle = middle + (seen.min(0) + seen.max(0)) / 2
        extent = float(max(np.ptp(seen[:, 1]) * 1.10, np.ptp(seen[:, 0]) * 1.06 * size[1] / size[0]))
    return tuple(right * middle[0] + np.cross(look, right) * middle[1]), extent


def build(character: Character, texture: int | None = None) -> Model:
    figure = character.figure
    m = measure(figure["body"], figure["head"])
    skin = build_skin(m, DETAIL[character.detail])
    rig = build_rig(m)
    skin.attrs["w"] = skin_weights(m, rig, skin)
    dresser = Dresser(m, rig, skin, character.seed)
    dresser.figure, dresser.fine = figure, character.detail != "low"

    ordered = in_order(character.clothes)
    for item in [i for i in ordered if _stage(i) < 9]:
        TOOLS["clothes"][item["type"]].build(dresser, item, item["label"])
    build_face(dresser, figure)
    hat = any(item["type"] == "hat" for item in character.clothes)
    for item in character.hair:
        if hat and item["type"] == "tail":
            item = {**item, "height": min(item["height"], 0.40)}
        TOOLS["hair"][item["type"]].build(dresser, item, item["label"])
    if dresser.hood:
        pull_up_hood(dresser)
    for item in [i for i in ordered if _stage(i) >= 9]:
        TOOLS["clothes"][item["type"]].build(dresser, item, item["label"])

    pieces = [_body(dresser, figure), *dresser.pieces]
    pieces = [p for p in pieces if len(p.mesh.faces)]
    _fill_weights(pieces, len(rig.bones))
    surfaces, picture = paint(m, pieces, figure, dresser.scalps, texture or character.texture, str(character.folder))
    return Model(character, m, rig, surfaces, picture, dresser.notes, dresser.grips)


def _stage(item: dict) -> int:
    """Order of dressing. Within one stage the order in the file counts."""
    kind = item["type"]
    if kind == "socks":
        return 0
    if kind == "shoes":
        return 5 if item.get("over") else 1
    if kind == "top":
        outer = item["open"] > 0 or presets("clothes").get(item["label"], {}).get("group") == "jackets"
        return 2 if item["tucked"] else 7 if outer else 6
    if kind == "bottom":
        return 3
    if kind == "skirt":
        return 4
    return 8 if TOOLS["clothes"][kind].build.__module__.endswith("gear") and kind in ("belt", "gloves", "apron") else 9


def in_order(clothes: list[dict]) -> list[dict]:
    """Under a bib every closed top is worn inside."""
    if any(i["type"] == "bottom" and (i["bib"] > 0 or i["straps"] != "none") for i in clothes):
        clothes = [{**i, "tucked": True} if i["type"] == "top" and i["open"] == 0 else i for i in clothes]
    return sorted(clothes, key=_stage)


def _body(d: Dresser, figure: dict) -> Piece:
    """The skin that can still be seen. Hidden parts are removed, so nothing can poke through."""
    hidden = d.covered > 0.035 * d.u
    keep = ~hidden[d.skin.faces].all(1)
    return Piece("body", d.sheet_attrs(d.skin.select(keep)), "skin", {"color": figure["skin"]["color"]})


def _fill_weights(pieces: list[Piece], bones: int) -> None:
    for piece in pieces:
        w = piece.mesh.attrs["w"]
        if w.shape[1] < bones:
            w = np.pad(w, ((0, 0), (0, bones - w.shape[1])))
        piece.mesh.attrs["w"] = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
