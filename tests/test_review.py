import json
import urllib.error
import urllib.request

import pytest

from characterdesigner.core.config import presets
from characterdesigner.core.registry import SettingError
from characterdesigner.core.settings import read_json
from characterdesigner.review.board import feedback_report, load_board
from characterdesigner.review.server import Review, serve


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("CHARACTERDESIGNER_HOME", str(tmp_path / "home"))
    folder = tmp_path / "farmer"
    folder.mkdir()
    (folder / "01-a.character.yaml").write_text("name: A\nstyle: farm\nhair: bob\noutfit: farmer\ntexture: 256\n", encoding="utf-8")
    (folder / "02-b.character.yaml").write_text("name: B\nextends: 01-a.character.yaml\nhair: {style: afro, color: hair_black}\n", encoding="utf-8")
    path = tmp_path / "board.yaml"
    path.write_text("title: T\ndecisions:\n- {id: farmer, title: Farmer, variants: farmer/*.character.yaml}\n", encoding="utf-8")
    return path


@pytest.fixture
def server(board):
    review = Review(load_board(board))
    server = serve(review)
    address = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(address + path, data, {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(request) as reply:
                raw = reply.read()
                return reply.status, json.loads(raw) if "json" in reply.headers["Content-Type"] else raw
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    ask.review = review
    yield ask
    server.shutdown()
    review.workshop.close()


def test_choose_edit_and_send(server, board):
    status, facts = server("/api/board")
    assert status == 200 and [v["name"] for v in facts["decisions"][0]["variants"]] == ["A", "B"]

    first = "farmer/01-a.character.yaml"
    character = server(f"/api/character?id={first}")[1]["character"]
    character["clothes"][1]["color"] = "olive"
    status, saved = server("/api/save", {"id": first, "character": character, "name": "A olive"})
    assert status == 200 and saved["id"] == "farmer/01-a-edit1.character.yaml" and saved["editedFrom"] == "01-a.character.yaml"

    answer = {"note": "", "decisions": {"farmer": {"chosen": [saved["id"]], "note": "more hats", "more": True, "variants": {first: {"rating": -1, "note": "too blue"}}}}}
    assert server("/api/finish", answer)[0] == 200 and server.review.finished.is_set()
    report = feedback_report(load_board(board))
    for part in ("CHOSEN", "WANTS NEW VARIANTS", "too blue", "more hats", "olive", "disliked"):
        assert part in report
    assert read_json(load_board(board).feedback_path, {})["finished"]


def test_render_and_files(server):
    status, facts = server("/api/render?id=farmer/01-a.character.yaml")
    assert status == 200 and facts["triangles"] > 1000, facts
    for ending in (".png", "-face.png", "-back.png", ".glb"):
        assert server(f"/file/{facts['key']}{ending}")[0] == 200


def test_mistakes_and_strangers(server):
    status, answer = server("/api/save", {"id": "farmer/01-a.character.yaml", "character": {"hair": "bobb"}, "name": "x"})
    assert status == 400 and "bob" in answer["problems"][0]
    assert server("/api/character?id=../secret.yaml")[0] == 400
    assert server("/file/../board.yaml")[0] == 404
    assert server("/api/board", headers={"Origin": "http://evil.example"})[0] == 403
    assert len(server("/api/tools")[1]["presets"]["clothes"]) == len(presets("clothes"))


def test_board_mistakes(board):
    board.write_text("title: T\ndecisions:\n- {id: a, varaints: x}\n- {id: a, variants: none/*.character.yaml}\n", encoding="utf-8")
    with pytest.raises(SettingError) as error:
        load_board(board)
    assert "variants" in str(error.value) and "nothing matches" in str(error.value)
