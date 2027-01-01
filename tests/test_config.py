import pytest

from characterdesigner.core.config import editable, load, presets, read, resolve, to_text
from characterdesigner.core.registry import SettingError


def test_every_preset_is_valid():
    for name in presets("styles"):
        resolve({"style": name})
    for name in presets("hair"):
        resolve({"hair": name})
    for name in presets("clothes"):
        resolve({"clothes": [name]})
    for name in presets("outfits"):
        resolve({"outfit": name})


def test_all_mistakes_are_reported_with_suggestions():
    with pytest.raises(SettingError) as error:
        resolve({"styel": "farm", "hair": {"style": "bobb"}, "clothes": [{"type": "hoody"}, {"type": "tshirt", "color": "bleu"}], "body": {"height": 9}, "pose": "wav"})
    text = str(error.value)
    for part in ("style", "bob", "hoodie", "blue", "outside", "wave"):
        assert part in text


def test_outfit_changes():
    character = resolve({"outfit": "farmer", "colors": {"overalls": "olive"}, "leave_out": ["straw_hat"], "add_clothes": ["belt"]})
    kinds = {item["label"]: item for item in character.clothes}
    assert kinds["overalls"]["color"] == "olive" and "straw_hat" not in kinds and "belt" in kinds


def test_editable_is_the_same_character():
    data = {"style": "farm", "hair": "bob", "outfit": "farmer", "colors": {"overalls": "olive"}, "leave_out": ["straw_hat"], "add_clothes": [{"type": "belt"}]}
    before, after = resolve(data), resolve(editable(data))
    assert before.clothes == after.clothes and before.hair == after.hair and before.figure == after.figure


def test_extends(tmp_path):
    (tmp_path / "a.character.yaml").write_text("style: chibi\nhair: {style: bob, color: hair_black, front: 0.7}\noutfit: farmer\n", encoding="utf-8")
    (tmp_path / "b.character.yaml").write_text("extends: a.character.yaml\nhair: {style: afro}\nclothes: [hoodie]\n", encoding="utf-8")
    data = read(tmp_path / "b.character.yaml")
    assert data["style"] == "chibi" and data["hair"] == {"style": "afro", "color": "hair_black"} and "outfit" not in data
    assert [item["label"] for item in load(tmp_path / "b.character.yaml").clothes] == ["hoodie"]


def test_text_round_trip(tmp_path):
    data = {"name": "Zoë: the 2nd", "style": "farm", "hair": {"style": "bob", "add": [{"type": "beard"}]}, "clothes": [{"type": "tshirt", "color": "#ff0000", "paint": [{"type": "stripes"}]}]}
    path = tmp_path / "x.character.yaml"
    path.write_text(to_text(data), encoding="utf-8")
    assert read(path) == data
