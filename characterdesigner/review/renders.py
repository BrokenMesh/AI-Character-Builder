from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from pathlib import Path

from ..core.config import resolve
from ..core.registry import SettingError
from ..core.settings import cache_folder, read_json, write_json

KEEP_DAYS = 14
FOLDER = "__folder__"
SILENT = ("name", "description", "based_on", "edited_from", "extends")
PICTURES = {"": dict(yaw=28, part="turn", size=(420, 600)), "-back": dict(yaw=205, part="turn", size=(420, 600)), "-face": dict(yaw=24, part="head", size=(420, 420))}


@lru_cache(maxsize=1)
def engine_version() -> str:
    package = Path(__file__).parent.parent
    files = sorted([*package.rglob("*.py"), *package.rglob("presets/*.yaml")])
    return hashlib.sha1("".join(f"{path.name}{path.stat().st_mtime_ns}" for path in files if path.parent.name != "review").encode()).hexdigest()


def render_key(character: dict) -> str:
    content = json.dumps({key: value for key, value in character.items() if key not in SILENT}, sort_keys=True, default=str)
    return hashlib.sha1(f"{engine_version()}|{content}".encode()).hexdigest()


def folder_of(character: dict) -> Path:
    return Path(character.get(FOLDER) or ".")


def rendered(character: dict) -> dict:
    """Builds pictures and the 3D file of a character, or takes them from the cache."""
    key = render_key(character)
    folder = cache_folder("renders")
    facts_path = folder / f"{key}.json"
    if facts_path.is_file() and (folder / f"{key}.glb").is_file():
        return read_json(facts_path, {})

    from ..analysis import summary
    from ..model import build
    from ..output.glb import write_glb

    try:
        checked = resolve({k: v for k, v in character.items() if k != FOLDER}, folder_of(character))
        model = build(checked, 1024)
        for ending, view in PICTURES.items():
            model.picture(**view).save(folder / f"{key}{ending}.png")
        temporary = folder / f"{key}.{os.getpid()}.tmp"
        write_glb(model, temporary)
        temporary.replace(folder / f"{key}.glb")
        facts = {"key": key, "figure": checked.figure, **summary(model)}
    except SettingError as error:
        return {"problems": str(error).splitlines()}
    except Exception as error:
        return {"problems": [f"{type(error).__name__}: {error}"]}
    write_json(facts_path, facts)
    return facts


class Workshop:
    """Builds characters in a few processes at the same time, the user never waits for all of them."""

    def __init__(self, workers: int = 3):
        self.workers, self.pool, self.jobs = workers, None, {}

    def order(self, character: dict):
        key = render_key(character)
        if key not in self.jobs:
            self.pool = self.pool or ProcessPoolExecutor(self.workers)
            self.jobs[key] = self.pool.submit(rendered, character)
        return self.jobs[key]

    def get(self, character: dict) -> dict:
        try:
            return self.order(character).result()
        except BrokenProcessPool:
            self.pool, self.jobs = None, {}
            return {"problems": ["the builder stopped, try again"]}

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)


def forget_old_renders() -> None:
    limit = time.time() - KEEP_DAYS * 86400
    for path in cache_folder("renders").iterdir():
        if path.suffix in (".glb", ".png", ".json", ".tmp") and path.stat().st_mtime < limit:
            path.unlink(missing_ok=True)
