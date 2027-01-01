"""Every setting is declared once. Checks, `describe` and the controls in the browser all come from here."""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class SettingError(ValueError):
    """A mistake in a character file, with a hint how to fix it."""


@dataclass
class Setting:
    kind: str
    default: Any
    text: str
    low: float | None = None
    high: float | None = None
    options: list[str] = field(default_factory=list)

    def check(self, value: Any, where: str) -> Any:
        if value is None:
            return self.default
        if self.kind == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SettingError(f"{where}: needs a number from {self.low:g} to {self.high:g}, not {value!r}")
            if not self.low <= value <= self.high:
                raise SettingError(f"{where}: {value:g} is outside {self.low:g} to {self.high:g}")
            return float(value)
        if self.kind == "choice":
            value = {True: "yes", False: "no"}.get(value, value) if isinstance(value, bool) else str(value)
            if value not in self.options:
                raise SettingError(f"{where}: {value!r} does not exist{suggest(value, self.options)}. Possible: {', '.join(self.options)}")
            return value
        if self.kind == "flag":
            if not isinstance(value, bool):
                raise SettingError(f"{where}: needs true or false, not {value!r}")
            return value
        if self.kind == "color":
            from .colors import color
            color(value, where)
            return value
        if self.kind == "list":
            return value if isinstance(value, list) else [value]
        return value

    def as_dict(self) -> dict:
        return {k: v for k, v in {"kind": self.kind, "default": self.default, "text": self.text, "low": self.low, "high": self.high, "options": self.options}.items() if v not in (None, [])}


def number(default: float, low: float, high: float, text: str) -> Setting:
    return Setting("number", float(default), text, low, high)


def choice(default: str, options: list[str], text: str) -> Setting:
    return Setting("choice", default, text, options=options)


def color(default: str | None, text: str) -> Setting:
    return Setting("color", default, text)


def flag(default: bool, text: str) -> Setting:
    return Setting("flag", default, text)


def words(default: str | None, text: str) -> Setting:
    return Setting("text", default, text)


def items(text: str) -> Setting:
    return Setting("list", [], text)


@dataclass
class Tool:
    """One building tool, for example the type `top` for clothes."""

    group: str
    name: str
    text: str
    settings: dict[str, Setting]
    build: Callable

    def as_dict(self) -> dict:
        return {"name": self.name, "text": self.text, "settings": {name: setting.as_dict() for name, setting in self.settings.items()}}


TOOLS: dict[str, dict[str, Tool]] = {}


def tool(group: str, name: str, **settings: Setting) -> Callable:
    """Register a function as a tool. The first line of its docstring is shown to the AI."""
    def register(function: Callable) -> Callable:
        TOOLS.setdefault(group, {})[name] = Tool(group, name, inspect.getdoc(function).split("\n")[0], settings, function)
        return function
    return register


def suggest(name: Any, options) -> str:
    close = difflib.get_close_matches(str(name), [str(o) for o in options], 3, 0.5)
    return f", did you mean {' or '.join(close)}?" if close else ""


def check_settings(values: dict, settings: dict[str, Setting], where: str, extra: tuple = ()) -> dict:
    """Fill in the defaults and report unknown or wrong settings."""
    if not isinstance(values, dict):
        raise SettingError(f"{where}: needs settings in the form name: value, not {values!r}")
    for name in values:
        if name not in settings and name not in extra:
            raise SettingError(f"{where}: unknown setting {name!r}{suggest(name, settings) or '. Possible: ' + ', '.join(settings)}")
    result = {k: s.check(values.get(k, s.default), f"{where}.{k}") for k, s in settings.items()}
    result.update({k: values[k] for k in extra if k in values})
    return result
