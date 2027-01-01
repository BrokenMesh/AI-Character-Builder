from __future__ import annotations

import json
import mimetypes
import re
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import yaml

from ..body.rig import POSES
from .. import tools
from ..core import config
from ..core.colors import NAMES, to_hex
from ..core.colors import color as to_color
from ..core.registry import SettingError, TOOLS
from ..core.settings import cache_folder
from .board import Board, base_name, load_board
from .renders import FOLDER, Workshop, forget_old_renders

WEB = Path(__file__).parent / "web"
MAX_BODY = 8_000_000
KINDS = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8", ".glb": "model/gltf-binary", ".png": "image/png"}


def placed(character: dict, path: Path) -> dict:
    """Pictures in prints are searched next to the character file."""
    return {**character, FOLDER: str(path.parent)} if "image" in str(character) else character


class Review:
    def __init__(self, board: Board, gallery: bool = False):
        self.board, self.gallery = board, gallery
        self.finished = threading.Event()
        self.lock = threading.Lock()
        self.workshop = Workshop()
        self.seen_before = set(self.board.feedback().get("seen", []))
        self.first_round = not self.seen_before

    def reload(self) -> None:
        if not self.gallery:
            self.board = load_board(self.board.path)

    def warm_up(self) -> None:
        for decision in self.board.decisions:
            for variant in decision.variants:
                try:
                    self.workshop.order(placed(config.read(self.board.folder / variant), self.board.folder / variant))
                except SettingError:
                    continue

    def variant_facts(self, variant: str) -> dict:
        path = self.board.folder / variant
        facts = {"id": variant, "name": config.short_name(path), "description": "", "basedOn": "", "editedFrom": "", "fresh": False}
        try:
            data = config.read(path)
        except SettingError as error:
            return {**facts, "problems": str(error).splitlines()}
        fresh = not self.first_round and variant not in self.seen_before
        return {
            **facts, "name": str(data.get("name") or facts["name"]), "description": str(data.get("description") or ""),
            "basedOn": str(data.get("based_on") or ""), "editedFrom": str(data.get("edited_from") or ""), "fresh": fresh,
        }

    def board_facts(self) -> dict:
        self.reload()
        return {
            "title": self.board.title, "description": self.board.description, "message": self.board.message, "gallery": self.gallery, "feedback": self.board.feedback(),
            "decisions": [{
                "id": decision.id, "title": decision.title, "group": decision.group, "context": decision.context, "message": decision.message, "pick": decision.pick,
                "images": [f"/image/{index}/{place}" for place in range(len(decision.images))], "variants": [self.variant_facts(variant) for variant in decision.variants],
            } for index, decision in enumerate(self.board.decisions)],
        }

    def store(self, feedback: dict, finish: bool = False) -> dict:
        with self.lock:
            clean = {"note": str(feedback.get("note") or ""), "decisions": feedback.get("decisions") or {}, "seen": sorted(self.seen_before), "finished": None}
            if finish:
                clean["seen"] = sorted({variant for decision in self.board.decisions for variant in decision.variants})
                clean["finished"] = datetime.now().isoformat(timespec="seconds")
            self.board.save_feedback(clean)
        return {"ok": True}

    def render(self, variant: str) -> dict:
        path = self.board.variant_path(variant)
        return self.workshop.get(placed(config.read(path), path))

    def character(self, variant: str) -> dict:
        data = config.editable(config.read(self.board.variant_path(variant)))
        return {"character": data, "text": config.to_text(data)}

    def save_edit(self, variant: str, character: dict, name: str) -> dict:
        source = self.board.variant_path(variant)
        config.resolve(character, source.parent)
        with self.lock:
            number = 1
            while (target := source.parent / f"{base_name(source)}-edit{number}{config.SUFFIX}").exists():
                number += 1
            clean = {key: value for key, value in character.items() if key not in ("based_on", "extends")}
            target.write_text(config.to_text({**clean, "name": name, "edited_from": source.name}), encoding="utf-8")
            place = target.resolve().as_posix() if self.gallery else target.resolve().relative_to(self.board.folder.resolve()).as_posix()
            if self.gallery:
                for decision in self.board.decisions:
                    if variant in decision.variants:
                        decision.variants.insert(decision.variants.index(variant) + 1, place)
        self.reload()
        return self.variant_facts(place)


def parse(text: str) -> dict:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise SettingError(f"not valid YAML: {error}") from None
    if not isinstance(data, dict):
        raise SettingError("the text must contain settings, for example `style: cartoon`")
    return {"character": config.editable(data)}


def tool_facts() -> dict:
    return {
        "tools": {group: [tool.as_dict() for tool in tools.values()] for group, tools in TOOLS.items()},
        "colors": {name: to_hex(to_color(name)) for name in NAMES}, "poses": list(POSES),
        "presets": {
            "styles": [{"name": name, **style} for name, style in config.presets("styles").items()],
            "hair": [{"name": name, "text": style["text"], "group": style["group"], "pieces": style["pieces"]} for name, style in config.presets("hair").items()],
            "clothes": [{"name": name, **garment} for name, garment in config.presets("clothes").items()],
            "outfits": [{"name": name, **outfit} for name, outfit in config.presets("outfits").items()],
        },
    }


def make_handler(review: Review):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *arguments):
            return

        def send(self, body: bytes, kind: str, status: int = 200, keep: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if keep else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data, status: int = 200):
            self.send(json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"), "application/json; charset=utf-8", status)

        def allowed(self, posting: bool) -> bool:
            port = self.server.server_address[1]
            hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in hosts or (origin and origin not in [f"http://{host}" for host in hosts]):
                return False
            return not posting or self.headers.get("Content-Type", "").startswith("application/json")

        def answer(self, action):
            try:
                self.send_json(action())
            except SettingError as error:
                self.send_json({"problems": str(error).splitlines()}, 400)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                self.send_json({"problems": [f"{type(error).__name__}: {error}"]}, 400)

        def do_GET(self):
            if not self.allowed(False):
                return self.send_json({"problems": ["not allowed"]}, 403)

            address = urlsplit(self.path)
            path, query = unquote(address.path), {key: values[0] for key, values in parse_qs(address.query).items()}
            if path == "/api/board":
                return self.answer(review.board_facts)
            if path == "/api/tools":
                return self.answer(tool_facts)
            if path == "/api/character":
                return self.answer(lambda: review.character(query["id"]))
            if path == "/api/render":
                return self.answer(lambda: review.render(query["id"]))

            file = re.fullmatch(r"/file/([0-9a-f]{40}(?:-back|-face)?\.(?:png|glb))", path)
            image = re.fullmatch(r"/image/(\d+)/(\d+)", path)
            page = re.fullmatch(r"/([a-z]+\.(?:js|css))", path)
            target = None
            if file:
                target = cache_folder("renders") / file[1]
            elif image and int(image[1]) < len(review.board.decisions) and int(image[2]) < len(review.board.decisions[int(image[1])].images):
                target = review.board.decisions[int(image[1])].images[int(image[2])]
            elif path == "/" or page:
                target = WEB / ("index.html" if path == "/" else page[1])
            if target is None or not target.is_file():
                return self.send_json({"problems": ["not found"]}, 404)
            self.send(target.read_bytes(), KINDS.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream", keep=bool(file))

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if not self.allowed(True) or length > MAX_BODY:
                self.close_connection = True
                return self.send_json({"problems": ["not allowed"]}, 403)

            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self.send_json({"problems": ["not valid JSON"]}, 400)

            actions = {
                "/api/render": lambda: review.workshop.get(placed(data["character"], review.board.variant_path(data["id"])) if data.get("id") else data["character"]),
                "/api/text": lambda: {"text": config.to_text(data["character"])},
                "/api/parse": lambda: parse(data["text"]),
                "/api/save": lambda: review.save_edit(data["id"], data["character"], str(data["name"])),
                "/api/feedback": lambda: review.store(data),
                "/api/finish": lambda: review.store(data, finish=True),
            }
            if self.path not in actions:
                return self.send_json({"problems": ["not found"]}, 404)
            self.answer(actions[self.path])
            if self.path == "/api/finish":
                review.finished.set()

    return Handler


def serve(review: Review, port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(review))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def run_review(board: Board, port: int = 0, show: bool = True, gallery: bool = False) -> Board:
    forget_old_renders()
    review = Review(board, gallery)
    server = serve(review, port)
    review.warm_up()
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    count = sum(len(decision.variants) for decision in board.decisions)
    print(f"{board.title}: {len(board.decisions)} {'folders' if gallery else 'decisions'}, {count} characters", flush=True)
    print(f"open at {address}, waiting until the user presses 'Send to AI'", flush=True)
    if show:
        webbrowser.open(address)

    try:
        while not review.finished.wait(0.5):
            pass
        review.finished.wait(0.3)
    finally:
        server.shutdown()
        review.workshop.close()
    review.reload()
    return review.board
