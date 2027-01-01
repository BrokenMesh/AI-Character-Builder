"""Reads character files: `extends`, styles, ready clothes and hairstyles, checks with useful messages."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from .registry import TOOLS, SettingError, check_settings, suggest

PRESETS = Path(__file__).parent.parent / "presets"
FIGURE = ["body", "head", "eyes", "brows", "nose", "mouth", "ears", "skin"]
KEYS = ["name", "description", "extends", "style", "detail", "texture", "pose", *FIGURE, "hair", "outfit", "clothes", "add_clothes", "leave_out", "colors", "seed", "based_on", "edited_from"]
SUFFIX = ".character.yaml"
HAIR_KEYS = ["style", "color", "tip_color", "add"]


@dataclass
class Character:
    """A checked character with all defaults filled in."""

    name: str
    description: str
    figure: dict
    hair: list
    clothes: list
    pose: str
    detail: str
    texture: int
    seed: int
    folder: Path
    source: dict = field(default_factory=dict)


@lru_cache(None)
def presets(name: str) -> dict:
    """styles, clothes, hair or outfits."""
    return yaml.safe_load((PRESETS / f"{name}.yaml").read_text(encoding="utf-8")) or {}


def merged(base: dict, change: dict) -> dict:
    """Settings of `change` win, groups are joined, lists are replaced."""
    result = copy.deepcopy(base)
    for key, value in change.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merged(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def read(path: str | Path) -> dict:
    """A character file with everything from `extends` included."""
    path = Path(path)
    if not path.exists():
        raise SettingError(f"{path} does not exist")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise SettingError(f"{path.name}: the text is not valid YAML. {error}") from None
    if not isinstance(data, dict):
        raise SettingError(f"{path.name}: needs lines in the form name: value")
    if "extends" in data:
        parent = read(path.parent / data["extends"])
        own = {k: v for k, v in data.items() if k != "extends"}
        if isinstance(own.get("hair"), dict) and "style" in own["hair"]:
            parent["hair"] = {k: v for k, v in parent.get("hair", {}).items() if k in ("color", "tip_color")} if isinstance(parent.get("hair"), dict) else {}
        if "outfit" in own and "clothes" not in own:
            parent.pop("clothes", None)
        if "clothes" in own and "outfit" not in own:
            parent.pop("outfit", None)
        added = parent.get("add_clothes", []) + own.pop("add_clothes", []) if "add_clothes" in own else parent.get("add_clothes", [])
        for name in ("based_on", "edited_from", "description"):
            parent.pop(name, None)
        data = merged(parent, own)
        if added:
            data["add_clothes"] = added
    return data


def editable(data: dict) -> dict:
    """The same character with outfit and colours written out as a list of clothes, for the editor in the browser."""
    result = copy.deepcopy(data)
    items = copy.deepcopy(presets("outfits").get(result.pop("outfit", None), {}).get("clothes", [])) + list(result.pop("clothes", None) or []) + list(result.pop("add_clothes", None) or [])
    changes, without, clothes = result.pop("colors", None) or {}, result.pop("leave_out", None) or [], []
    for item in items:
        item = {"type": item} if isinstance(item, str) else dict(item)
        if item.get("type") in ([without] if isinstance(without, str) else without):
            continue
        change = changes.get(item.get("type"))
        clothes.append({**item, **(change if isinstance(change, dict) else {"color": change} if change else {})})
    if isinstance(result.get("hair"), str):
        result["hair"] = {"style": result["hair"]}
    return {**result, "clothes": clothes}


def to_text(data: dict) -> str:
    """A tidy character file, one line per garment."""
    order = [k for k in KEYS if k in data]
    lines = []
    flow = lambda value: yaml.safe_dump(value, default_flow_style=True, sort_keys=False, allow_unicode=True, width=10000).strip().removesuffix("...").strip()
    for key in order:
        value = data[key]
        if value in (None, {}, []):
            continue
        if isinstance(value, list):
            lines += [f"{key}:"] + [f"- {flow(item)}" for item in value]
        else:
            lines.append(f"{key}: {flow(value)}")
    return "\n".join(lines) + "\n"


def short_name(path) -> str:
    return Path(path).name.removesuffix(SUFFIX)


def load(path: str | Path) -> Character:
    path = Path(path)
    return resolve(read(path), path.parent, path.name.removesuffix(SUFFIX))


def resolve(data: dict, folder: Path = Path("."), fallback: str = "character") -> Character:
    """Fill in styles, presets and defaults. Raises SettingError with a list of all mistakes."""
    problems: list[str] = []

    def attempt(action, otherwise=None):
        try:
            return action()
        except SettingError as error:
            problems.append(str(error))
            return otherwise

    for key in data:
        if key not in KEYS:
            problems.append(f"unknown entry {key!r}{suggest(key, KEYS) or '. Possible: ' + ', '.join(KEYS)}")

    styles = presets("styles")
    style_name = data.get("style", "cartoon")
    if style_name not in styles:
        problems.append(f"style: {style_name!r} does not exist{suggest(style_name, styles)}. Possible: {', '.join(styles)}")
    style = styles.get(style_name, {})

    from .. import tools
    from ..body.face import FEMALE
    figure = {}
    for section in FIGURE:
        given = data.get(section) or {}
        if not isinstance(given, dict):
            problems.append(f"{section}: needs settings below it, for example {section}: {{{next(iter(TOOLS['figure'][section].settings))}: ...}}")
            continue
        values = dict(style.get(section) or {})
        if section == "body" and {**values, **given}.get("sex", "male") == "female":
            values = _feminine(values, FEMALE)
        values.update(given)
        settings = TOOLS["figure"][section].settings
        figure[section] = attempt(lambda: check_settings(values, settings, section), {k: s.default for k, s in settings.items()})

    hair = _hair(data.get("hair"), problems)
    clothes = _clothes(data, problems)
    figure["head"]["mouth_height"] = figure["mouth"]["height"]
    figure["hair_color"] = next((h["color"] for h in hair), "hair_brown")

    from ..body.rig import POSES
    if data.get("pose", "relaxed") not in POSES:
        problems.append(f"pose: {data['pose']!r} does not exist{suggest(data['pose'], POSES)}. Possible: {', '.join(POSES)}")
    detail = data.get("detail", style.get("detail", "medium"))
    if detail not in DETAIL:
        problems.append(f"detail: {detail!r} does not exist. Possible: {', '.join(DETAIL)}")
    texture = data.get("texture", 1024)
    if texture not in (256, 512, 1024, 2048, 4096):
        problems.append(f"texture: {texture!r} is not possible, use 256, 512, 1024, 2048 or 4096")
    if problems:
        raise SettingError("\n".join(problems))
    return Character(str(data.get("name", fallback)), str(data.get("description", "")), figure, hair, clothes, str(data.get("pose", "hold" if any(item["type"] == "held" for item in clothes) else "relaxed")), detail, texture, int(data.get("seed", 1)), Path(folder), data)


DETAIL = {"low": 0, "medium": 1, "high": 2}


def _feminine(values: dict, change: dict) -> dict:
    """Shifts the body of the style in the same direction for every style."""
    settings = TOOLS["figure"]["body"].settings
    result = dict(values)
    for name, value in change.items():
        base = settings[name].default
        result[name] = value if base == 0 or name == "muscle" else values.get(name, base) * value
    return result


def _hair(given, problems: list[str]) -> list[dict]:
    ready = presets("hair")
    if given is None or given == "none":
        return []
    if isinstance(given, str):
        given = {"style": given}
    if isinstance(given, dict):
        name = given.get("style", "short_messy")
        if name in ("none", "bald"):
            pieces = []
        elif name not in ready:
            problems.append(f"hair.style: {name!r} does not exist{suggest(name, ready)}. All: characterdesigner list hair")
            return []
        else:
            pieces = copy.deepcopy(ready[name]["pieces"])
        if pieces:
            pieces[0].update({k: v for k, v in given.items() if k not in HAIR_KEYS})
        pieces += copy.deepcopy(given.get("add") or [])
        color = given.get("color", "hair_brown")
        for piece in pieces:
            piece.setdefault("color", color)
            if given.get("tip_color"):
                piece.setdefault("tip_color", given["tip_color"])
    else:
        pieces = given
    return _checked(pieces, "hair", {}, problems)


def _clothes(data: dict, problems: list[str]) -> list[dict]:
    items = []
    if data.get("outfit"):
        outfits = presets("outfits")
        if data["outfit"] not in outfits:
            problems.append(f"outfit: {data['outfit']!r} does not exist{suggest(data['outfit'], outfits)}. All: characterdesigner list outfits")
        else:
            items += copy.deepcopy(outfits[data["outfit"]]["clothes"])
    items += copy.deepcopy(data.get("clothes") or []) + copy.deepcopy(data.get("add_clothes") or [])
    without = data.get("leave_out") or []
    without = [without] if isinstance(without, str) else without
    kinds = [item.get("type") if isinstance(item, dict) else item for item in items]
    for name in without:
        if name not in kinds:
            problems.append(f"leave_out: {name!r} is not worn{suggest(name, kinds)}. Worn: {', '.join(map(str, kinds))}")
    items = [item for item, kind in zip(items, kinds) if kind not in without]
    items = [{"type": item} if isinstance(item, str) else item for item in items]
    for item in items:
        if isinstance(item, dict) and item.get("type") in (data.get("colors") or {}):
            change = data["colors"][item["type"]]
            item.update(change if isinstance(change, dict) else {"color": change})
    return _checked(items, "clothes", presets("clothes"), problems)


def _checked(items: list, group: str, ready: dict, problems: list[str]) -> list[dict]:
    result, tools = [], TOOLS[group]
    if not isinstance(items, list):
        problems.append(f"{group}: needs a list, every line starts with - {{type: ...}}")
        return []
    for number, item in enumerate(items):
        where = f"{group}[{number + 1}]"
        if isinstance(item, str):
            item = {"type": item}
        if not isinstance(item, dict) or "type" not in item:
            problems.append(f"{where}: needs a type. Possible: {', '.join([*ready, *tools])}")
            continue
        name = item["type"]
        values = {k: v for k, v in item.items() if k != "type"}
        label = name
        if name in ready:
            preset = {k: v for k, v in ready[name].items() if k not in ("text", "group")}
            extra = values.pop("add_paint", [])
            values = merged(preset, values)
            if extra:
                values["paint"] = list(values.get("paint") or []) + (extra if isinstance(extra, list) else [extra])
            name = values.pop("type")
        elif "add_paint" in values:
            values["paint"] = list(values.get("paint") or []) + values.pop("add_paint")
        if name not in tools:
            problems.append(f"{where}: {label!r} does not exist{suggest(label, [*ready, *tools])}. All: characterdesigner list {group}")
            continue
        try:
            checked = check_settings(values, tools[name].settings, f"{where} {label}")
            checked["paint"] = [_paint(p, f"{where} {label}.paint[{i + 1}]") for i, p in enumerate(checked.get("paint") or [])]
        except SettingError as error:
            problems.append(str(error))
            continue
        checked["type"], checked["label"] = name, label
        result.append(checked)
    return result


def _paint(item, where: str) -> dict:
    tools = TOOLS["paint"]
    if isinstance(item, str):
        item = {"type": item}
    if not isinstance(item, dict) or item.get("type") not in tools:
        name = item.get("type") if isinstance(item, dict) else item
        raise SettingError(f"{where}: pattern {name!r} does not exist{suggest(name, tools)}. Possible: {', '.join(tools)}")
    values = check_settings({k: v for k, v in item.items() if k != "type"}, tools[item["type"]].settings, where)
    return {**values, "type": item["type"]}
