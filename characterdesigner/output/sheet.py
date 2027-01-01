"""Pictures for the AI: one character from all sides, or many side by side."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from ..analysis import summary
from ..core.config import load, resolve, short_name
from ..core.registry import SettingError
from ..model import build
from .render import montage

VIEWS = [("front", dict(yaw=0)), ("turned", dict(yaw=35)), ("side", dict(yaw=90)), ("back", dict(yaw=180)), ("face", dict(yaw=20, part="head"))]


def character_sheet(path: Path, target: Path, pose: str | None = None, views: list | None = None) -> dict:
    model = build(load(path))
    size = (460, 640)
    pictures = [model.picture(pose=pose, size=size, **view) for _, view in views or VIEWS]
    target.parent.mkdir(parents=True, exist_ok=True)
    montage(pictures, len(pictures), [name for name, _ in views or VIEWS]).save(target)
    return summary(model)


def _small(job: tuple) -> tuple:
    source, view, size, pose = job
    try:
        model = build(resolve(source) if isinstance(source, dict) else load(source), 1024)
        return model.picture(size=size, pose=pose, **view), summary(model)
    except SettingError as error:
        return None, {"problems": str(error).splitlines()}


def many(sources: list, target: Path, view: dict, pose: str | None = None, columns: int = 0, labels: list[str] | None = None) -> list[dict]:
    """One picture per character on one sheet, built in parallel. Sources are files or settings."""
    size = (300, 330) if view.get("part") == "head" else (300, 440)
    jobs = [(source, view, size, pose) for source in sources]
    if len(jobs) > 2:
        with ProcessPoolExecutor(min(4, len(jobs))) as pool:
            results = list(pool.map(_small, jobs))
    else:
        results = [_small(job) for job in jobs]
    pictures = [picture or Image.new("RGB", size, "#d9b3b3") for picture, _ in results]
    target.parent.mkdir(parents=True, exist_ok=True)
    montage(pictures, columns or min(len(pictures), 8), labels or [f"{i} {short_name(source)}" for i, source in enumerate(sources, 1)]).save(target)
    return [facts for _, facts in results]
