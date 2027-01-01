"""Remembers where characters were made, so the gallery can show all of them."""

from __future__ import annotations

import tempfile
from pathlib import Path

from ..core.settings import home, read_json, write_json


def remember(paths: list[Path]) -> None:
    temporary = Path(tempfile.gettempdir()).resolve()
    new = [path.resolve() for path in paths if path.is_file()]
    new = [path.as_posix() for path in new if temporary not in path.parents]
    old = read_json(home() / "gallery.json", [])
    if set(new) - set(old):
        write_json(home() / "gallery.json", list(dict.fromkeys([*old, *new])))


def known() -> list[Path]:
    return [Path(name) for name in read_json(home() / "gallery.json", []) if Path(name).is_file()]
