"""Finds things that a model cannot see from the text: hidden eyes, colours that melt together, missing clothes."""

from __future__ import annotations

import numpy as np

from .body.face import eye_place
from .clothes.dresser import intersect
from .core.colors import color as to_color
from .model import Model


def warnings(model: Model) -> list[str]:
    character, m, notes = model.character, model.measures, list(model.notes)
    kinds = [i["type"] for i in character.clothes]
    tops, legs = [i for i in character.clothes if i["type"] == "top"], [i for i in character.clothes if i["type"] in ("bottom", "skirt")]
    if not legs and not any(i["length"] > 1.25 for i in tops):
        notes.append("wears nothing on the legs, add trousers, a skirt or a dress")
    if not tops and not any(i.get("bib") for i in legs):
        notes.append("wears nothing on the chest")
    if "shoes" not in kinds and "socks" not in kinds:
        notes.append("is barefoot, add shoes if that is not intended")

    ex, eh, hx, hy = eye_place(m, character.figure["eyes"])
    if character.figure["eyes"]["style"] != "none":
        covered = _hidden(model, ex, eh, hx, hy)
        if covered > 0.4 and not {"mask", "glasses"} & set(kinds):
            notes.append(f"{covered:.0%} of the eyes are hidden by hair or hat: raise `front` of the hair, or raise the hat with `low: -0.1`")

    skin = to_color(character.figure["skin"]["color"])
    distance = lambda a, b: float(np.linalg.norm((to_color(a) - to_color(b)) * [0.6, 1.0, 0.5]))
    visible = [i for i in tops if i["open"] == 0] or tops
    if visible and legs and distance(visible[-1]["color"], legs[-1]["color"]) < 0.07:
        notes.append("top and trousers have nearly the same colour, the figure looks like one block")
    for item in visible[-1:] + legs[-1:]:
        if distance(item["color"], skin) < 0.08:
            notes.append(f"{item['label']} has nearly the colour of the skin and looks naked from a distance")
    if character.hair and distance(character.hair[0]["color"], skin) < 0.08:
        notes.append("hair and skin have nearly the same colour")
    if model.triangles > 16000:
        notes.append(f"{model.triangles} triangles are many, `detail: low` halves them")
    return notes


def _hidden(model: Model, ex: float, eh: float, hx: float, hy: float) -> float:
    m = model.measures
    hh = m.head_height
    grid = [(side * ex + u * hx, eh + v * hy) for side in (1, -1) for u in (-0.6, 0, 0.6) for v in (-0.6, 0, 0.6)]
    origins = np.array([[x * hh, m.head_y(h), hh * 4] for x, h in grid])
    down = np.tile([0, 0, -1.0], (len(grid), 1))
    skin = next(s for s in model.surfaces if s.piece.name == "body")
    near = skin.verts[:, 1] > m.chin
    keep = near[skin.tris].all(1)
    if not keep.any():
        return 0.0
    face = intersect(origins, down, skin.verts, skin.tris[keep])[0]
    first = np.full(len(grid), np.inf)
    for s in model.surfaces:
        if s.piece.kind in ("hair", "gear"):
            first = np.minimum(first, intersect(origins, down, s.verts, s.tris)[0])
    return float((first < face - 0.02 * hh).mean())


def summary(model: Model) -> dict:
    m = model.measures
    return {
        "triangles": model.triangles, "bones": len(model.rig.bones), "height": round(model.top, 2), "heads": round(m.height / m.head_height, 1),
        "parts": [s.piece.name for s in model.surfaces], "warnings": warnings(model),
    }
