"""New characters from an existing one: other hair, colours, clothes, faces, bodies."""

from __future__ import annotations

import colorsys

import numpy as np

from .core import config
from .core.colors import NAMES, to_hex
from .core.colors import color as to_color
from .core.registry import TOOLS

HAIR_COLORS = [n for n in NAMES if n.startswith("hair_")]
SKINS = [n for n in NAMES if n.startswith("skin_")]
EYE_COLORS = ["blue", "green", "brown", "dark_brown", "gray", "teal", "purple"]
CLOTH_COLORS = ["white", "cream", "light_gray", "charcoal", "black", "red", "dark_red", "wine", "coral", "pink", "orange", "rust", "mustard", "yellow", "tan", "brown", "mint", "green", "dark_green", "olive", "sage", "teal", "sky", "blue", "navy", "denim", "purple", "lavender", "plum"]
PARTS = ["hair", "hair_color", "colors", "clothes", "face", "body", "skin"]


def vary(data: dict, parts: list[str], amount: float, seed: int) -> dict:
    """Only the changes are returned, for a file with `extends`."""
    rng = np.random.default_rng(seed)
    full, change = config.editable(data), {}
    pick = lambda values: str(values[int(rng.integers(len(values)))])
    near = lambda value, setting, share=1.0: round(float(np.clip(value + rng.normal() * amount * share * (setting.high - setting.low) * 0.16, setting.low, setting.high)), 3)

    if "hair" in parts:
        sex = (data.get("body") or {}).get("sex", "male")
        groups = ("short", "medium") if sex == "male" else ("medium", "long", "tied", "short")
        ready = {k: v for k, v in config.presets("hair").items() if v["group"] in groups}
        old = data.get("hair") if isinstance(data.get("hair"), dict) else {}
        change["hair"] = {"style": pick(list(ready)), **{k: old[k] for k in ("color", "tip_color") if k in old}}
    if "hair_color" in parts:
        base = change.get("hair") or (data["hair"] if isinstance(data.get("hair"), dict) else {"style": data.get("hair") or "short_messy"})
        change["hair"] = {**base, "color": pick(HAIR_COLORS)}
    if "skin" in parts:
        change["skin"] = {"color": pick(SKINS)}
    if "face" in parts:
        change["eyes"] = {"color": pick(EYE_COLORS), **{k: near(_now(full, "eyes", k), TOOLS["figure"]["eyes"].settings[k], w) for k, w in (("size", 0.6), ("distance", 0.5), ("height", 0.3), ("lid", 0.4))}}
        change["brows"] = {k: near(_now(full, "brows", k), TOOLS["figure"]["brows"].settings[k], 0.8) for k in ("size", "angle", "length")}
        change["nose"] = {"size": near(_now(full, "nose", "size"), TOOLS["figure"]["nose"].settings["size"], 0.7)}
        change["mouth"] = {"style": pick(["smile", "neutral", "smirk", "small", "grin"]), "width": near(_now(full, "mouth", "width"), TOOLS["figure"]["mouth"].settings["width"], 0.6)}
        change["head"] = {k: near(_now(full, "head", k), TOOLS["figure"]["head"].settings[k], 0.45) for k in ("width", "jaw", "chin", "cheeks")}
    if "body" in parts:
        change["body"] = {k: near(_now(full, "body", k), TOOLS["figure"]["body"].settings[k], w) for k, w in (("height", 0.25), ("weight", 0.8), ("shoulders", 0.6), ("belly", 0.4), ("leg_length", 0.4), ("muscle", 0.6))}
    if "clothes" in parts:
        change["outfit"] = pick(list(config.presets("outfits")))
        full = config.editable({"outfit": change["outfit"]})
    if "colors" in parts:
        change.pop("outfit", None)
        change["clothes"] = [_recolored(item, rng, amount, pick) for item in full["clothes"]]
    return change


def _now(full: dict, section: str, name: str) -> float:
    style = config.presets("styles").get(full.get("style", "cartoon"), {})
    default = TOOLS["figure"][section].settings[name].default
    return float((full.get(section) or {}).get(name, (style.get(section) or {}).get(name, default)))


def _recolored(item: dict, rng, amount: float, pick) -> dict:
    kind = item["type"]
    preset = config.presets("clothes").get(kind, {})
    now = item.get("color") or preset.get("color") or TOOLS["clothes"].get(preset.get("type", kind)).settings["color"].default
    if now is None:
        return dict(item)
    if amount >= 0.25:
        return {**item, "color": pick(CLOTH_COLORS)}
    h, s, v = colorsys.rgb_to_hsv(*to_color(now))
    moved = colorsys.hsv_to_rgb((h + rng.normal() * amount * 0.5) % 1, np.clip(s + rng.normal() * amount * 0.6, 0, 1), np.clip(v + rng.normal() * amount * 0.6, 0.1, 0.96))
    return {**item, "color": to_hex(np.array(moved))}
