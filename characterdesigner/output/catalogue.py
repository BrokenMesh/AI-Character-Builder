"""Pictures of everything that is ready to use, so an AI can choose with its eyes."""

from __future__ import annotations

from pathlib import Path

from ..body.rig import POSES
from ..core.config import presets
from ..core.registry import TOOLS, SettingError, suggest
from .sheet import many

BASE = {"style": "cartoon", "skin": {"color": "skin_light"}, "texture": 1024, "hair": {"style": "short_messy", "color": "hair_brown"}, "clothes": ["tshirt", "jeans", "sneakers"]}
SEXES = ("male", "female")


def catalogue(kind: str, names: list[str], target: Path) -> Path:
    ready = {
        "hats": {name: {} for name in TOOLS["clothes"]["hat"].settings["shape"].options}, "props": {name: {} for name in TOOLS["clothes"]["held"].settings["item"].options},
        "poses": {name: {} for name in POSES},
    }.get(kind) or presets(kind)
    groups = {item.get("group") for item in ready.values()}
    unknown = [name for name in names if name not in ready and name not in groups]
    if unknown:
        raise SettingError(f"{unknown[0]!r} does not exist{suggest(unknown[0], [*ready, *filter(None, groups)])}. All: characterdesigner list {kind}")
    chosen = [name for name, item in ready.items() if not names or name in names or item.get("group") in names]
    view = dict(yaw=35, part="head", pitch=8) if kind in ("hair", "hats") else dict(yaw=28)
    many([_character(kind, name, ready[name], i) for i, name in enumerate(chosen)], target, view, "hold" if kind == "props" else None, min(len(chosen), 8), chosen)
    return target


def _character(kind: str, name: str, item: dict, index: int) -> dict:
    sex = SEXES[index % 2]
    data = {**BASE, "body": {"sex": sex}}
    if sex == "female":
        data["hair"] = {"style": "bob", "color": "hair_auburn"}
    if kind == "hair":
        data["hair"] = {"style": name, "color": ("hair_brown", "hair_blonde", "hair_black", "hair_auburn")[index % 4]}
    elif kind == "outfits":
        data["clothes"], data["outfit"] = [], name
    elif kind == "styles":
        data["style"] = name
    elif kind == "poses":
        data["pose"] = name
    elif kind == "hats":
        data["clothes"] = ["tshirt", "jeans", "sneakers", {"type": "hat", "shape": name}]
    elif kind == "props":
        data["clothes"] = ["tshirt", "jeans", "sneakers", {"type": "held", "item": name}]
    else:
        data["clothes"] = _around(name, item)
    return data


def _around(name: str, item: dict) -> list:
    group = item["group"]
    if group == "shoes":
        return [name, "shorts", "tshirt"]
    worn = [name, "sneakers"]
    if group not in ("trousers", "skirts", "dresses"):
        worn.append("chinos")
    if group not in ("tops", "dresses"):
        worn.append({"type": "tshirt", "color": "light_gray"})
    return worn
