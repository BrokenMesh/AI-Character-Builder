from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import tools
from .core import config
from .core.registry import SettingError, TOOLS, suggest

SHOTS = {"front": dict(yaw=0), "turned": dict(yaw=30), "side": dict(yaw=90), "back": dict(yaw=180), "face": dict(yaw=18, part="head"), "face_side": dict(yaw=80, part="head"), "upper": dict(yaw=25, part="upper"), "feet": dict(yaw=30, part="feet")}


def character_files(names: list[str]) -> list[Path]:
    found: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir():
            found += sorted(path.rglob(f"*{config.SUFFIX}"))
        elif any(sign in name for sign in "*?"):
            found += sorted(item for item in Path(path.anchor or ".").glob(str(path.relative_to(path.anchor))) if item.name.endswith(config.SUFFIX))
        else:
            found.append(path)
    if not found:
        raise SettingError(f"no files ending in {config.SUFFIX} found")
    return found


def setting_line(name: str, setting) -> str:
    limits = f"{setting.low:g}..{setting.high:g}" if setting.kind == "number" else "|".join(setting.options) if setting.kind == "choice" else {"flag": "true|false"}.get(setting.kind, setting.kind)
    default = f"{setting.default:g}" if isinstance(setting.default, float) else {True: "true", False: "false", None: "-"}.get(setting.default, setting.default) if not isinstance(setting.default, list) else "-"
    line = f"  {name:13} {str(default):10} {limits:22} {setting.text}"
    return line if len(limits) <= 22 else f"  {name:13} {str(default):10} {setting.text}\n{'':27}{limits}"


def flow(value) -> str:
    return config.to_text({"clothes": [value]}).splitlines()[1].removeprefix("- ")


def command_list(args):
    from .core.colors import NAMES, to_hex
    from .core.colors import color as to_color

    needle = args.search.lower()

    def show(kind: str, title: str, rows: list[tuple[str, str, str]]):
        rows = [row for row in rows if needle in " ".join(row).lower()]
        if args.what not in ("all", kind) or not rows:
            return
        print(f"{title} ({len(rows)})")
        for group in dict.fromkeys(row[0] for row in rows):
            if group:
                print(f"  {group}")
            for _, name, text in (row for row in rows if row[0] == group):
                print(f"    {name:18} {text}")

    ready = config.presets
    show("styles", "STYLES, use as: style: NAME", [("", name, style["text"]) for name, style in ready("styles").items()])
    show("outfits", "OUTFITS, use as: outfit: NAME", [("", name, outfit["text"]) for name, outfit in ready("outfits").items()])
    show("clothes", "CLOTHES, use in clothes: - {type: NAME, color: ...}", [(item["group"], name, item["text"]) for name, item in ready("clothes").items()])
    show("hair", "HAIR, use as: hair: {style: NAME, color: ...}", [(item["group"], name, item["text"]) for name, item in ready("hair").items()])
    for group, title in (("figure", "BODY AND FACE, use as: NAME: {setting: value}"), ("clothes", "CLOTHES TOOLS, every ready garment is one of these with settings"), ("hair", "HAIR TOOLS, use in hair: {add: [{type: ...}]}"), ("paint", "PAINT, use in a garment as paint: [{type: ...}]")):
        show("tools", title, [("", name, tool.text) for name, tool in TOOLS[group].items()])
    show("props", "PROPS, use in clothes: - {type: held, item: NAME}", [("", name, "") for name in TOOLS["clothes"]["held"].settings["item"].options])
    show("hats", "HATS, use in clothes: - {type: hat, shape: NAME}", [("", name, "") for name in TOOLS["clothes"]["hat"].settings["shape"].options])
    show("colors", "COLOURS, or any #rrggbb", [("", name, to_hex(to_color(name))) for name in NAMES])


def command_describe(args):
    for name in args.names:
        found = False
        for group, title in (("figure", "body and face"), ("clothes", "clothes tool"), ("hair", "hair tool"), ("paint", "paint")):
            if name in TOOLS[group]:
                found, tool = True, TOOLS[group][name]
                print(f"{name} ({title}): {tool.text}\n" + "\n".join(setting_line(key, setting) for key, setting in tool.settings.items()) + "\n")
        for kind in ("clothes", "hair", "outfits", "styles"):
            item = config.presets(kind).get(name)
            if item:
                found = True
                print(f"{name} ({kind}): {item['text']}")
                if kind == "clothes":
                    print(f"  {flow({k: v for k, v in item.items() if k not in ('text', 'group')})}\n  more settings: characterdesigner describe {item['type']}\n")
                elif kind == "styles":
                    print(config.to_text({k: v for k, v in item.items() if k != "text"}))
                else:
                    print("\n".join(f"  - {flow(piece if isinstance(piece, dict) else {'type': piece})}" for piece in item.get("pieces") or item["clothes"]) + "\n")
        if not found:
            everything = [*(t for tools in TOOLS.values() for t in tools), *(p for kind in ("clothes", "hair", "outfits", "styles") for p in config.presets(kind))]
            raise SettingError(f"nothing is called {name!r}{suggest(name, everything)}")


def command_new(args):
    path = Path(args.file if args.file.endswith(config.SUFFIX) else args.file + config.SUFFIX)
    if path.exists() and not args.force:
        raise SettingError(f"{path} exists already, use --force to replace it")
    data = {
        "name": config.short_name(path).replace("_", " ").replace("-", " ").title(), "description": args.text or "One sentence who this is", "style": args.style, "body": {"sex": args.sex},
        "hair": {"style": args.hair or ("long_loose" if args.sex == "female" and "long_loose" in config.presets("hair") else "short_messy"), "color": "hair_brown"}, "outfit": args.outfit,
    }
    config.resolve(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.to_text(data), encoding="utf-8")
    print(path)


def command_check(args):
    broken = 0
    for path in character_files(args.files):
        try:
            config.load(path)
            print(f"ok     {path}")
        except SettingError as error:
            broken += 1
            print(f"BROKEN {path}" + "".join(f"\n         {problem}" for problem in str(error).splitlines()))
    if broken:
        sys.exit(1)


def facts_line(facts: dict) -> str:
    if "problems" in facts:
        return "BROKEN" + "".join(f"\n         {problem}" for problem in facts["problems"])
    return f"{facts['height']} m, {facts['heads']} heads tall, {facts['triangles']} triangles" + "".join(f"\n         WARNING {note}" for note in facts["warnings"])


def command_render(args):
    from .output.sheet import character_sheet
    from .review.gallery import remember

    files = character_files(args.files)
    remember(files)
    if args.views:
        unknown = [view for view in args.views.split(",") if view not in SHOTS]
        if unknown:
            raise SettingError(f"--views: {unknown[0]!r} does not exist{suggest(unknown[0], SHOTS)}. Possible: {', '.join(SHOTS)}")
    for path in files:
        target = Path(args.output) if args.output and len(files) == 1 and Path(args.output).suffix else Path(args.output or path.parent) / f"{config.short_name(path)}.png"
        facts = character_sheet(path, target, args.pose, [(name, SHOTS[name]) for name in args.views.split(",")] if args.views else None)
        print(f"{config.short_name(path)}: {facts_line(facts)}\n  parts: {', '.join(facts['parts'])}\n  picture: {target}")


def command_compare(args):
    from .output.sheet import many
    from .review.gallery import remember

    files = character_files(args.files)
    remember(files)
    facts = many(files, Path(args.image), SHOTS[args.view], args.pose, args.columns)
    for number, (path, fact) in enumerate(zip(files, facts), 1):
        print(f"{number:3} {config.short_name(path)}: {facts_line(fact)}")
    print(f"picture: {args.image}")
    if any("problems" in fact for fact in facts):
        sys.exit(1)


def command_show(args):
    from .output.catalogue import catalogue
    print(f"picture: {catalogue(args.what, args.names, Path(args.image))}")


def command_vary(args):
    from .variation import PARTS, vary

    parts = [part.strip() for part in args.change.split(",")]
    for part in parts:
        if part not in PARTS:
            raise SettingError(f"--change: {part!r} does not exist{suggest(part, PARTS)}. Possible: {', '.join(PARTS)}")
    source = Path(args.file)
    data = config.read(source)
    config.resolve(data)
    folder = Path(args.output or source.parent)
    folder.mkdir(parents=True, exist_ok=True)
    name = data.get("name") or config.short_name(source)
    for index in range(args.count):
        target = folder / f"{config.short_name(source)}-v{index + 1:02}{config.SUFFIX}"
        if target.exists() and not args.force:
            raise SettingError(f"{target} exists already, use --force to replace it")
        change = vary(data, parts, args.amount, args.seed + index)
        parent = Path(os.path.relpath(source.resolve(), folder.resolve())).as_posix()
        text = config.to_text({"name": f"{name} {index + 1}", "extends": parent, **change, "based_on": source.name})
        target.write_text(text, encoding="utf-8")
        config.load(target)
        print(target)


def command_review(args):
    from .review.board import feedback_report, load_board
    from .review.gallery import remember
    from .review.server import run_review

    board = load_board(args.board)
    remember([board.folder / variant for decision in board.decisions for variant in decision.variants])
    print("\n" + feedback_report(run_review(board, args.port, not args.no_open)))


def command_gallery(args):
    from .core.settings import home
    from .review.board import feedback_report, gallery_board
    from .review.gallery import known, remember
    from .review.server import run_review

    if args.folders:
        files = character_files(args.folders)
        remember(files)
    else:
        files = known()
    if not files:
        raise SettingError("the gallery is empty. Name a folder, or render a character first")
    print("\n" + feedback_report(run_review(gallery_board(files, home()), args.port, not args.no_open, True)))


def command_feedback(args):
    from .review.board import feedback_report, load_board
    print(feedback_report(load_board(args.board)))


def write_model(path: Path, target: Path, args) -> None:
    from .model import build
    from .output.glb import write_glb

    character = config.load(path)
    if args.detail:
        character.detail = args.detail
    model = build(character, args.texture)
    size = len(write_glb(model, target, args.split, not args.no_animations))
    print(f"{target}  {model.triangles} triangles, {len(model.rig.bones)} bones, {size / 1e6:.1f} MB  from {config.short_name(path)}")


def command_export(args):
    from .review.board import load_board

    names = args.files
    if len(names) == 1 and Path(names[0]).suffix in (".yaml", ".yml") and not names[0].endswith(config.SUFFIX):
        board = load_board(names[0])
        answers, waiting = board.feedback()["decisions"], []
        for decision in board.decisions:
            chosen = [variant for variant in answers.get(decision.id, {}).get("chosen", []) if variant in decision.variants]
            if not chosen:
                waiting.append(decision.id)
            for index, variant in enumerate(chosen, 1):
                write_model(board.folder / variant, Path(args.to) / f"{decision.id}{f'_{index:02}' if len(chosen) > 1 else ''}.glb", args)
        if waiting:
            print(f"not decided yet: {', '.join(waiting)}")
        return
    for path in character_files(names):
        write_model(path, Path(args.to) / f"{config.short_name(path)}.glb", args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="characterdesigner", description="Build low-poly cartoon characters from text files, with clothes, hair and skeleton, and compare variants in the browser.")
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, action, text):
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(action_function=action)
        return command

    command = add("list", command_list, "show styles, outfits, clothes, hair, tools, props, hats, colors")
    command.add_argument("what", nargs="?", choices=("all", "styles", "outfits", "clothes", "hair", "tools", "props", "hats", "colors"), default="all")
    command.add_argument("--search", default="", help="show only entries with this word")

    command = add("show", command_show, "draw a picture of ready clothes, hair, outfits, hats, props, styles or poses")
    command.add_argument("what", choices=("clothes", "hair", "outfits", "hats", "props", "styles", "poses"))
    command.add_argument("names", nargs="*", help="only these names or groups, for example: jackets")
    command.add_argument("--image", required=True, help="target picture")

    command = add("describe", command_describe, "show all settings of a tool or the content of a ready garment, hairstyle, outfit, style")
    command.add_argument("names", nargs="+")

    command = add("new", command_new, "write a small character file to start from")
    command.add_argument("file")
    command.add_argument("--style", default="cartoon")
    command.add_argument("--sex", choices=("male", "female"), default="male")
    command.add_argument("--outfit", default="casual")
    command.add_argument("--hair", default="")
    command.add_argument("--text", default="", help="description")
    command.add_argument("--force", action="store_true", help="replace an existing file")

    command = add("check", command_check, "find mistakes in character files")
    command.add_argument("files", nargs="+")

    command = add("render", command_render, "picture of a character from all sides, with numbers and warnings")
    command.add_argument("files", nargs="+")
    command.add_argument("-o", "--output", help="target picture or folder")
    command.add_argument("--pose", help="relaxed, wave, hold, sit, walk, ...")
    command.add_argument("--views", help=f"comma separated: {', '.join(SHOTS)}")

    command = add("compare", command_compare, "many characters side by side in one picture")
    command.add_argument("files", nargs="+", help="files, folders or patterns")
    command.add_argument("--image", required=True, help="target picture")
    command.add_argument("--view", choices=tuple(SHOTS), default="turned")
    command.add_argument("--pose")
    command.add_argument("--columns", type=int, default=0)

    command = add("vary", command_vary, "make variants of a character file")
    command.add_argument("file")
    command.add_argument("--change", required=True, help="comma separated: hair, hair_color, colors, clothes, face, body, skin")
    command.add_argument("--count", type=int, default=6)
    command.add_argument("--amount", type=float, default=0.3, help="0.1 nearly the same, 0.3 clearly different, 1 wild")
    command.add_argument("--seed", type=int, default=1)
    command.add_argument("-o", "--output", help="target folder")
    command.add_argument("--force", action="store_true", help="replace existing files")

    command = add("review", command_review, "open a board in the browser and wait for the decisions")
    command.add_argument("board")
    command = add("gallery", command_gallery, "show all characters made so far in the browser")
    command.add_argument("folders", nargs="*", help="only these folders")
    for command in (commands.choices["review"], commands.choices["gallery"]):
        command.add_argument("--port", type=int, default=0)
        command.add_argument("--no-open", action="store_true", help="do not open the browser")

    add("feedback", command_feedback, "print choices, notes and edits of a board").add_argument("board")

    command = add("export", command_export, "write GLB files with skeleton and animations, from character files or the chosen ones of a board")
    command.add_argument("files", nargs="+", help="character files, folders or one board")
    command.add_argument("--to", required=True, help="target folder")
    command.add_argument("--texture", type=int, choices=(256, 512, 1024, 2048, 4096))
    command.add_argument("--detail", choices=("low", "medium", "high"))
    command.add_argument("--split", action="store_true", help="body, hair and every garment as separate meshes")
    command.add_argument("--no-animations", action="store_true")
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    try:
        args.action_function(args)
    except SettingError as error:
        print("\n".join(f"ERROR {problem}" for problem in str(error).splitlines()), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
