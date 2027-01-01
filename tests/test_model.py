import json
import struct

import numpy as np
import pytest

from characterdesigner.analysis import summary
from characterdesigner.core.config import presets, resolve
from characterdesigner.model import build
from characterdesigner.output.glb import write_glb

FIGURES = [
    {"style": "cartoon", "outfit": "casual", "hair": "short_messy"}, {"style": "chibi", "body": {"sex": "female"}, "outfit": "farm_girl", "hair": "long_messy"},
    {"style": "farm", "outfit": "farmer", "hair": "quiff"}, {"style": "balloon", "outfit": "business", "hair": {"style": "bald_ring", "add": [{"type": "beard"}]}},
    {"style": "tall", "body": {"sex": "female"}, "clothes": ["evening_dress", "heels", {"type": "held", "item": "umbrella"}], "hair": "braids"},
    {"style": "balloon", "body": {"belly": 1.8, "weight": 1.8}, "outfit": "homeless", "hair": "afro"},
]


def parse(raw):
    length = struct.unpack("<I", raw[12:16])[0]
    return json.loads(raw[20:20 + length]), raw[28 + length:]


@pytest.mark.parametrize("data", FIGURES, ids=lambda data: f"{data['style']}-{data['hair'] if isinstance(data['hair'], str) else 'beard'}")
def test_figure(data):
    model = build(resolve(data), 256)
    facts = summary(model)
    assert 2000 < facts["triangles"] < 16000
    for surface in model.surfaces:
        assert np.isfinite(surface.verts).all() and np.isfinite(surface.normals).all()
        assert np.allclose(surface.weights.sum(1), 1, atol=1e-5)
        assert surface.uv.min() >= 0 and surface.uv.max() <= 1
    low = min(surface.verts[:, 1].min() for surface in model.surfaces if surface.piece.name != "held")
    assert -0.02 < low < 0.02

    document, binary = parse(write_glb(model))
    names = [node["name"] for node in document["nodes"]]
    for bone in ("Hips", "Spine", "Chest", "Neck", "Head", "LeftUpperArm", "RightHand", "LeftFoot"):
        assert bone in names
    assert {"idle", "walk", "run", "wave"} <= {clip["name"] for clip in document["animations"]}
    assert document["buffers"][0]["byteLength"] == len(binary)
    for accessor in document["accessors"]:
        assert accessor["count"] > 0


def test_walk_does_not_tear_the_mesh():
    model = build(resolve(FIGURES[0]), 256)
    rest, moved = model.drawable("rest"), model.drawable("walk")
    edges = lambda item: np.linalg.norm(item.verts[item.tris[:, 0]] - item.verts[item.tris[:, 1]], axis=1)
    before, after = edges(rest), edges(moved)
    assert (after > before * 3 + 0.03).mean() < 0.002


def test_same_file_gives_same_figure():
    first, second = (build(resolve(FIGURES[0]), 256) for _ in range(2))
    assert np.array_equal(first.surfaces[0].verts, second.surfaces[0].verts) and first.texture.tobytes() == second.texture.tobytes()


@pytest.mark.parametrize("name", list(presets("hair")))
def test_hairstyle(name):
    model = build(resolve({"hair": name, "clothes": ["tshirt", "jeans", "sneakers"]}), 256)
    assert model.triangles < 16000


@pytest.mark.parametrize("name", list(presets("outfits")))
def test_outfit(name):
    facts = summary(build(resolve({"outfit": name, "body": {"sex": "female"}, "hair": "bob"}), 256))
    assert not [note for note in facts["warnings"] if "wears nothing" in note or "hidden" in note]


def test_things_stay_in_the_hand_while_moving():
    model = build(resolve({"clothes": [{"type": "held", "item": "hoe"}], "detail": "low", "texture": 512}))
    turns = model.in_motion("walk", {"RightUpperArm": (40, 0, 0), "LeftUpperArm": (-40, 0, 0)})
    assert turns["RightLowerArm"][0] == -72 and turns["LeftUpperArm"] == (-40, 0, 0)
    waving = model.in_motion("wave", {"RightUpperArm": (1, 2, 3)})
    assert waving["LeftUpperArm"] == (1, -2, -3)


def test_legs_are_removed_under_a_skirt():
    model = build(resolve({"clothes": ["tshirt", {"type": "skirt", "length": 2}], "detail": "low", "texture": 512}))
    body = next(s for s in model.surfaces if s.piece.name == "body")
    assert not ((body.verts[:, 1] > model.measures.crotch * 0.75) & (body.verts[:, 1] < model.measures.crotch * 0.95) & (np.abs(body.verts[:, 0]) < 0.12)).any()
