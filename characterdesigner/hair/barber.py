"""Hair as one connected shell with locks, plus free locks, tails, braids, buns and beards that grow out of it."""

from __future__ import annotations

import numpy as np

from ..clothes.dresser import DETAIL, FAR, MAIN, Dresser, Piece
from ..core.math3d import curve, frames, smoothstep, unit
from ..core.mesh import Mesh, cut, flip, grid, merge, mirror, subdivide, tube
from ..core.registry import choice, color, flag, items, number, tool

HAIR = dict(color=color("hair_brown", "hair colour"), tip_color=color(None, "colour at the tips, for dyed hair"))


def skull(d: Dresser, direction: np.ndarray) -> np.ndarray:
    """Point on the head in a direction from its middle."""
    m, direction = d.m, unit(direction)
    center = m.head_center
    if not hasattr(d, "skull_table"):
        theta, phi = np.meshgrid(np.linspace(-np.pi, np.pi, 73), np.linspace(0.001, np.pi * 0.80, 40), indexing="ij")
        rays = np.stack([np.sin(theta) * np.sin(phi), np.cos(phi), np.cos(theta) * np.sin(phi)], -1).reshape(-1, 3)
        hit = d.project(center + rays * m.head_height * 2, -rays, "head")
        d.skull_table = (m.head_height * 2 - np.linalg.norm(hit["points"] - center - rays * m.head_height * 2, axis=1)).reshape(theta.shape)
    from scipy.interpolate import RegularGridInterpolator
    look = RegularGridInterpolator((np.linspace(-np.pi, np.pi, 73), np.linspace(0.001, np.pi * 0.80, 40)), d.skull_table, bounds_error=False, fill_value=None)
    theta = np.arctan2(direction[..., 0], direction[..., 2])
    phi = np.clip(np.arccos(np.clip(direction[..., 1], -1, 1)), 0.001, np.pi * 0.80)
    return center + direction * look(np.stack([theta, phi], -1))[..., None]


def level(d: Dresser, y: np.ndarray) -> np.ndarray:
    """Height in heads: 0 chin, 1 top of the head, negative below the chin."""
    return (y - d.m.chin) / d.m.head_height


@tool(
    "hair", "shell", **HAIR,
    front=number(0.66, 0.2, 0.95, "where the fringe ends: 0.85 hairline, 0.66 over the brows, 0.5 in the eyes"),
    sides=number(0.35, -3, 0.9, "where the sides end: 0.6 over the ears, 0.3 cheek, 0 chin, -0.5 shoulder"),
    back=number(0.15, -4, 0.8, "where the back ends: 0.3 short, 0 neck, -0.5 shoulder, -2 back"),
    temple=number(48, 20, 85, "angle where the fringe turns into the sides"),
    volume=number(0.35, 0, 2.5, "distance from the head"),
    top=number(0.3, 0, 2, "extra height on top"),
    quiff=number(0, 0, 2, "front hair combed up and back, 1 for a pompadour"),
    locks=number(14, 5, 36, "number of locks around the head"),
    split=number(0.35, 0, 1, "how far the locks are separated, 0 gives a straight cut"),
    ridge=number(0.5, 0, 1.5, "how round the single locks are"),
    sweep=number(0.0, -1, 1, "fringe combed to the left (+) or right (-) of the figure"),
    part=choice("none", ["none", "middle", "left", "right"], "parting, hair falls away from it"),
    flare=number(0.0, -1, 1.5, "ends turn outwards (+) or inwards (-)"),
    wave=number(0.0, 0, 1, "waves along the length"),
    messy=number(0.25, 0, 1, "irregular lengths and directions"),
    ears=flag(True, "false puts the hair behind the ears"),
    seed=number(1, 0, 999, "another random arrangement"),
)
def shell(d: Dresser, s: dict, name: str) -> Piece:
    """The main hair: grows from the crown in all directions and falls as connected locks. Bob, long hair, short cuts, afro."""
    m, hh, rng = d.m, d.m.head_height, np.random.default_rng(int(s["seed"]))
    locks, per_lock = int(s["locks"]), 4
    columns = locks * per_lock
    lock = np.arange(columns) // per_lock
    q = (np.arange(columns) % per_lock) / per_lock * 2 - 1
    offset = np.pi / locks
    theta = np.arange(columns) * 2 * np.pi / columns + offset * 0
    theta = (theta + np.pi) % (2 * np.pi) - np.pi

    length_noise = rng.uniform(-1, 1, locks)
    lean_noise = rng.uniform(-1, 1, locks)
    middle = theta[np.arange(locks) * per_lock] + np.pi / locks
    lock_theta = (middle + np.pi) % (2 * np.pi) - np.pi

    ends = _ends(s, lock_theta)
    ends = ends + length_noise * s["messy"] * (0.05 + 0.05 * np.clip(1 - ends, 0, 2))
    end = _blend_locks(ends, lock, q, sharp=0.75)
    lean = _blend_locks(lean_noise * s["messy"] * 0.6, lock, q, sharp=0.6)

    rows = int(np.clip(np.ceil((1.25 - ends.min()) / 0.15), 7, 22))
    share = np.linspace(0, 1, rows) ** 0.95
    tilt = np.radians(14)
    gap = hh * (0.035 + 0.075 * s["volume"])

    points = np.zeros((rows, columns, 3))
    for c in range(columns):
        side = abs(np.degrees(theta[c]))
        valley = s["split"] * (0.42 if end[c] > 0.3 else 0.30)
        points[:, c] = _strand(d, s, theta[c], end[c], share, gap, tilt, lean[c], side, 1 - valley * np.abs(q[c]) ** 1.15, q[c])

    if end.min() < 0.0:
        points = _rest_on_body(d, points)
    mesh = grid(points, closed=True)
    pole = points[0].mean(0)
    mesh.verts[:columns] = pole + (points[0] - pole) * 0.02
    mesh.attrs["strand"] = np.tile(np.append(q, 0)[:columns], rows)
    mesh.attrs["lock"] = np.tile(lock.astype(float), rows)
    mesh = _face_out(mesh, m.head_center)

    if end.min() < -0.45:
        _hair_bones(d, "Hair", np.array([0, m.head_y(0.15), points[:, :, 2].min() * 0.55]), np.array([0, m.head_y(float(end.min())), points[:, :, 2].min() * 0.9]), 3)
    mesh.attrs["w"] = _hair_weights(d, mesh.verts, "Hair")
    mesh = d.sheet(mesh)
    mesh = d.finish(mesh, hh * 0.022, hh * 0.05)
    piece = Piece(name, mesh, "hair", {"color": s["color"], "tip_color": s["tip_color"]} if s["tip_color"] else {"color": s["color"]})
    d.pieces.append(piece)
    _scalp(d, {**s, "front": max(s["front"], 0.80 if s["part"] == "none" else 0.93), "sides": max(s["sides"], 0.55), "back": max(s["back"], 0.12), "temple": max(s["temple"], 60)}, 1.0, 0.02, s["color"])
    d.hair_top = max(getattr(d, "hair_top", 0), float(points[:, :, 1].max()))
    _cover_ears(d, s["sides"] < 0.28 and s["ears"])
    return piece


def _cover_ears(d: Dresser, covered: bool) -> None:
    if covered:
        d.pieces = [p for p in d.pieces if p.name != "ears"]


@tool(
    "hair", "cloud", **HAIR,
    front=number(0.80, 0.4, 0.95, "where the hair starts on the forehead"),
    sides=number(0.36, -0.3, 0.9, "where the sides end: 0.5 over the ears, 0.3 cheek, 0 chin"),
    back=number(0.12, -0.3, 0.8, "where the back ends"),
    temple=number(58, 20, 85, "angle where the hairline turns into the sides"),
    volume=number(0.6, 0.1, 3, "0.3 short curls, 1 afro, 2 giant afro"),
    top=number(0.2, -0.5, 2, "extra height on top"),
    curls=number(0.5, 0, 1, "size of the bumps on the surface"),
    curl_size=number(0.26, 0.12, 0.6, "width of one curl in heads"),
    seed=number(1, 0, 999, "another random arrangement"),
)
def cloud(d: Dresser, s: dict, name: str) -> Piece:
    """Round hair without falling locks: short curls, afro, wool."""
    m, hh, rng = d.m, d.m.head_height, np.random.default_rng(int(s["seed"]) + 5)
    columns, rows = 44, 20
    theta = np.linspace(-np.pi, np.pi, columns, endpoint=False)
    ends = _ends({**s, "part": "none"}, theta, 26)
    angles = np.linspace(0.001, 2.5, 70)
    share = np.linspace(0, 1, rows) ** 0.92
    centers = unit(rng.normal(size=(int(9 / s["curl_size"] ** 2), 3)))
    points = np.zeros((rows, columns, 3))
    for c in range(columns):
        rays = np.stack([np.sin(theta[c]) * np.sin(angles), np.cos(angles), np.cos(theta[c]) * np.sin(angles)], 1)
        heights = level(d, skull(d, rays)[:, 1])
        last = angles[min(int(np.argmax(heights < ends[c])) or len(angles) - 1, len(angles) - 1)]
        phi = np.maximum(share * last, 0.001)
        out = np.stack([np.sin(theta[c]) * np.sin(phi), np.cos(phi), np.cos(theta[c]) * np.sin(phi)], 1)
        edge = np.clip(1 - share ** 7, 0, 1) ** 0.5
        near = np.linalg.norm(out[:, None] - centers[None], axis=2).min(1) / s["curl_size"]
        lump = np.clip(1 - near ** 2, 0, 1) ** 0.5 * s["curls"] * s["curl_size"] * hh * 0.42
        puff = hh * 0.16 * s["volume"] * (1 + 0.6 * s["top"] * np.clip(out[:, 1], 0, 1)) + lump
        points[:, c] = skull(d, out) + out * (hh * 0.012 + puff * edge)[:, None]
    points[0] = points[0].mean(0) + (points[0] - points[0].mean(0)) * 0.02
    mesh = _face_out(grid(points, closed=True), m.head_center)
    mesh.attrs["strand"], mesh.attrs["lock"] = np.ones(len(mesh.verts)), np.zeros(len(mesh.verts))
    mesh.attrs["w"] = _hair_weights(d, mesh.verts, "Hair")
    piece = Piece(name, d.finish(d.sheet(mesh), hh * 0.012, hh * 0.02), "hair", {k: s[k] for k in ("color", "tip_color") if s[k]})
    piece.look = {"bumps": max(s["curls"], 0.3)}
    d.pieces.append(piece)
    _scalp(d, s, 1.0, 0.02, s["color"])
    d.hair_top = max(getattr(d, "hair_top", 0), float(points[:, :, 1].max()))
    _cover_ears(d, s["sides"] < 0.28)
    return piece


def _scalp(d: Dresser, s: dict, strength: float, soft: float, rgb: str, upper: float = 1.3) -> None:
    from ..core.colors import color as to_color
    from ..core.colors import shift
    theta = np.linspace(0, np.pi, 40)
    d.scalps.append({"theta": theta, "ends": _ends({**s, "part": "none"}, theta, 16), "soft": soft, "upper": upper, "strength": strength, "color": shift(to_color(rgb), hue=-0.015, value=0.72 if strength >= 1 else 0.90)})


@tool(
    "hair", "buzz", **HAIR,
    front=number(0.83, 0.6, 0.98, "hairline on the forehead, higher for a receding hairline"),
    sides=number(0.50, 0.2, 0.95, "lower end at the ears, 0.75 for a high fade"),
    back=number(0.15, 0, 0.9, "lower end at the back"),
    temple=number(46, 20, 80, "angle where the hairline turns down to the ears"),
    strength=number(0.85, 0.1, 1, "0.3 freshly shaved, 0.9 dense"),
    fade=number(0.25, 0, 1, "soft lower border"),
    upper=number(1.3, 0.3, 1.3, "upper end, 0.62 leaves the top bald"),
)
def buzz(d: Dresser, s: dict, name: str) -> None:
    """Very short hair that is only painted: buzz cut, shaved sides under other hair, bald head with a rest of hair."""
    _scalp(d, s, s["strength"] * 0.99, 0.012 + 0.10 * s["fade"], s["color"], s["upper"])


def _ends(s: dict, theta: np.ndarray, soft: float = 0) -> np.ndarray:
    """Lower end of the hair for every direction."""
    a = np.abs(np.degrees(theta))
    t = s["temple"]
    to_side = smoothstep(t - 6 - soft * 0.5, t + 10 + soft, a)
    to_back = smoothstep(95, 135, a)
    front = np.full(len(theta), s["front"])
    if s["part"] != "none":
        away = np.abs(np.degrees(theta) - {"middle": 0, "left": 32, "right": -32}[s["part"]])
        top = max(s["front"], 0.90)
        front = top + (s["front"] - top) * smoothstep(3, 46, away)
        to_side = smoothstep(28, 66, a)
    return front * (1 - to_side) + (s["sides"] * (1 - to_back) + s["back"] * to_back) * to_side


def _blend_locks(values: np.ndarray, lock: np.ndarray, q: np.ndarray, sharp: float) -> np.ndarray:
    """Every lock keeps its own value, only the shared border takes the mean of both neighbours."""
    here, before = values[lock], values[(lock - 1) % len(values)]
    return np.where(q == -1, (here + before) / 2, here)


def _strand(d, s, theta, end, share, gap, tilt, lean, side, reach, q) -> np.ndarray:
    m, hh = d.m, d.m.head_height
    center = m.head_center
    phi = np.linspace(0, np.radians(128), 40)
    turned = np.full(40, theta) + lean * 0.5 * smoothstep(0.3, 1.4, phi) * np.pi / 6
    front = max(np.cos(theta), 0) ** 0.7
    if s["part"] != "none":
        at = {"middle": 0.0, "left": np.radians(32), "right": np.radians(-32)}[s["part"]]
        away = np.tanh((theta - at) / 0.12)
        turned = turned + away * front * 0.52 * smoothstep(0.35, 1.25, phi)
    turned = turned + s["sweep"] * front * 0.75 * smoothstep(0.3, 1.3, phi)

    direction = np.stack([np.sin(turned) * np.sin(phi), np.cos(phi), np.cos(turned) * np.sin(phi)], 1)
    back = np.array([[1, 0, 0], [0, np.cos(tilt), np.sin(tilt)], [0, -np.sin(tilt), np.cos(tilt)]])
    fade = smoothstep(np.radians(110), np.radians(20), phi)[:, None]
    direction = unit(direction * (1 - fade) + (direction @ back.T) * fade)
    surface = skull(d, direction)
    puff = gap * (1 + 0.9 * s["top"] * np.clip(direction[:, 1], 0, 1) ** 1.5) * (0.85 + 0.15 * smoothstep(0, 0.6, phi))
    if s["quiff"]:
        puff = puff + s["quiff"] * hh * 0.24 * front ** 1.5 * np.exp(-((np.degrees(phi) - 34) / 22) ** 2)
    close = 0.6 * min(s["volume"], 1) + (0.88 - 0.6 * min(s["volume"], 1)) * smoothstep(0.55, 0.80, end)
    puff = puff * (1 - close * smoothstep(0.20, 0.0, level(d, surface[:, 1]) - end) * (end > 0.15))
    skin_path = surface + direction * puff[:, None]
    if not s["ears"] and 60 < side < 105:
        skin_path = skin_path - direction * (gap * 0.55 * smoothstep(1.0, 1.5, phi))[:, None]

    if side > s["temple"] - 8:
        leave = int(np.argmax(np.hypot(skin_path[:, 0], skin_path[:, 2] - center[2])))
        start = skin_path[leave]
        out = unit(np.array([start[0], 0, start[2] - center[2]]))
        fall = np.linspace(0.02, 5.0, 60) * hh
        tighten = np.minimum(fall / hh, 0.65) * 0.22 * hh * (1 if side > 100 else 0.55)
        hanging = start + np.outer(-tighten, out)
        hanging[:, 1] = start[1] - fall
        path = np.concatenate([skin_path[:leave + 1], hanging])
    else:
        path = skin_path

    height = level(d, path[:, 1])
    after_top = int(np.argmax(path[:, 1]))
    below = np.nonzero(height[after_top:] < end)[0]
    stop = after_top + (below[0] if len(below) else len(path) - after_top - 1)
    path = path[:stop + 1]
    lengths = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    at = share * lengths[-1] * (1 - (1 - reach) * smoothstep(0.2, 1.0, share))
    result = np.stack([np.interp(at, lengths, path[:, k]) for k in range(3)], 1)

    out = unit((result - center) * [1, 0.35, 1])
    along = at / lengths[-1]
    rise = s["ridge"] * hh * 0.075 * (1 - np.abs(q) ** 2) * (0.25 + 0.75 * smoothstep(0.1, 0.7, along)) * (14 / s["locks"]) ** 0.5
    result = result + out * rise[:, None]
    result = result + out * (s["flare"] * hh * 0.16 * smoothstep(0.55, 1.05, along) ** 1.5)[:, None]
    if s["wave"]:
        turns = lengths[-1] / hh * 2.2
        result = result + out * (np.sin(along * turns * np.pi) * s["wave"] * hh * 0.045 * smoothstep(0.25, 0.5, along))[:, None]
    return result


def _rest_on_body(d: Dresser, points: np.ndarray) -> np.ndarray:
    """Long hair lies on neck, shoulders and clothes instead of running through them."""
    m = d.m
    rows, columns = points.shape[:2]
    flat = points.reshape(-1, 3)
    low = flat[:, 1] < m.chin + 0.05 * m.head_height
    if not low.any():
        return points
    theta = np.arctan2(flat[low, 0], flat[low, 2])
    hit = d.around(flat[low, 1], theta)
    radius = np.hypot(hit["points"][:, 0], hit["points"][:, 2]) * hit["hit"] + d.thick * 2.5
    own = np.hypot(flat[low, 0], flat[low, 2])
    wanted = np.ones(len(flat))
    wanted[low] = np.maximum(radius / np.maximum(own, 1e-9), 1)
    wanted = np.minimum(wanted, 1.7).reshape(rows, columns)
    for _ in range(3):
        padded = np.pad(wanted, ((1, 1), (0, 0)), mode="edge")
        wanted = np.maximum(wanted, (padded[:-2] + padded[1:-1] * 2 + padded[2:]) / 4)
        wanted = np.maximum(wanted, (np.roll(wanted, 1, 1) + wanted * 2 + np.roll(wanted, -1, 1)) / 4)
    result = points.copy()
    result[:, :, 0] *= wanted
    result[:, :, 2] *= wanted
    return result


def _face_out(mesh: Mesh, center: np.ndarray) -> Mesh:
    n = mesh.face_normals()
    outward = mesh.verts[mesh.faces[:, 0]] - center
    return mesh if np.einsum("ij,ij->i", n, outward * [1, 0.3, 1]).sum() > 0 else flip(mesh)


def _hair_bones(d: Dresser, name: str, start: np.ndarray, end: np.ndarray, count: int) -> None:
    if f"{name}1" in d.rig.names:
        return
    steps = np.linspace(start, end, count + 1)
    for i in range(count):
        d.add_bone(f"{name}{i + 1}", "Head" if i == 0 else f"{name}{i}", steps[i], steps[i + 1])


def _hair_weights(d: Dresser, verts: np.ndarray, name: str) -> np.ndarray:
    names = d.rig.names
    w = np.zeros((len(verts), len(names)))
    chain = [n for n in names if n.startswith(name) and n[len(name):].isdigit()]
    w[:, names.index("Head")] = 1
    for bone in chain:
        b = d.rig.bones[names.index(bone)]
        axis = b.tail - b.head
        amount = smoothstep(-0.15, 0.45, (verts - b.head) @ axis / (axis @ axis))
        w *= (1 - amount)[:, None]
        w[:, names.index(bone)] += amount
    return w


# free locks -----------------------------------------------------------------------------------------------------------

PLACES = {"fringe": (0, 40, 38, 14), "top": (0, 22, 180, 20), "crown": (180, 20, 180, 14), "sides": (90, 72, 22, 16), "back": (180, 75, 60, 26), "hairline": (0, 34, 42, 6), "ring": (180, 82, 112, 6), "nape": (180, 112, 55, 10), "temples": (62, 70, 8, 10)}


@tool(
    "hair", "locks", **HAIR,
    place=choice("top", list(PLACES) + ["mohawk", "all"], "where the locks grow"),
    count=number(7, 1, 60, "number of locks"),
    length=number(0.35, 0.05, 2.5, "length in heads"),
    width=number(0.18, 0.03, 0.6, "width in heads"),
    thick=number(0.45, 0.1, 1, "thickness compared to the width"),
    lift=number(0.3, 0, 1, "0 lies on the head, 1 stands up"),
    direction=choice("down", ["down", "back", "forward", "up", "left", "right", "out"], "combed towards"),
    bend=number(0.3, -1.5, 1.5, "curve of the locks, positive falls down"),
    curl=number(0.0, 0, 1, "spiral at the ends"),
    blunt=number(0.0, 0, 1, "0 pointed ends, 1 round ends like dreadlocks"),
    messy=number(0.35, 0, 1, "irregular directions and lengths"),
    offset=number(0.35, 0, 2.5, "distance from the head, use the volume of the shell below"),
    turn=number(0, -180, 180, "moves the place around the head in degrees"),
    height=number(0, -60, 60, "moves the place down (+) or up (-) in degrees"),
    seed=number(1, 0, 999, "another random arrangement"),
)
def locks(d: Dresser, s: dict, name: str) -> Piece:
    """Single pointed locks on top of a shell: spikes, quiff, mohawk, side-swept fringe, cowlick, dreadlocks."""
    m, hh, rng = d.m, d.m.head_height, np.random.default_rng(int(s["seed"]) + 17)
    count = int(s["count"])
    if s["place"] == "top":
        phi = np.arccos(1 - np.linspace(0.004, 0.42, count))
        theta = np.arange(count) * np.pi * (3 - np.sqrt(5))
    elif s["place"] == "all":
        golden = np.pi * (3 - np.sqrt(5))
        phi = np.arccos(1 - np.linspace(0.02, 1.15, count))
        theta = np.arange(count) * golden
        keep = ~((np.abs((theta + np.pi) % (2 * np.pi) - np.pi) < 1.05) & (phi > 0.45))
        theta, phi = theta[keep], phi[keep]
    elif s["place"] == "mohawk":
        along = np.radians(np.linspace(-50, 105, count))
        theta, phi = np.where(along < 0, 0, np.pi) + 0.0, np.abs(along)
    else:
        a, p, spread, band = PLACES[s["place"]]
        t = np.linspace(-1, 1, count) if count > 1 else np.zeros(1)
        theta = np.radians(a + t * spread * (count - 1) / count)
        phi = np.radians(p + np.where(np.arange(count) % 2, 0.5, -0.5) * band * min(count - 1, 1))
        if s["place"] in ("sides", "temples"):
            theta = np.where(np.arange(count) % 2, theta, -theta)
    theta, phi = theta + np.radians(s["turn"]), np.clip(phi + np.radians(s["height"]), 0.02, 2.2)
    theta = theta + rng.uniform(-1, 1, len(theta)) * s["messy"] * 0.12

    meshes = []
    for i in range(len(theta)):
        direction = np.array([np.sin(theta[i]) * np.sin(phi[i]), np.cos(phi[i]), np.cos(theta[i]) * np.sin(phi[i])])
        size = 1 + rng.uniform(-0.35, 0.35) * s["messy"]
        meshes.append(_lock(d, s, direction, size, rng))
    mesh = merge(meshes)
    mesh.attrs["w"] = _hair_weights(d, mesh.verts, "Hair")
    piece = Piece(name, d.sheet(mesh), "hair", {k: s[k] for k in ("color", "tip_color") if s[k]})
    d.pieces.append(piece)
    d.hair_top = max(getattr(d, "hair_top", 0), float(mesh.verts[:, 1].max()))
    return piece


def _lock(d: Dresser, s: dict, direction: np.ndarray, size: float, rng) -> Mesh:
    m, hh = d.m, d.m.head_height
    center = m.head_center
    gap = hh * (0.035 + 0.075 * s["offset"])
    goal = {"down": [0, -1, 0], "back": [0, 0.1, -1], "forward": [0, 0.1, 1], "up": [0, 1, 0], "left": [1, 0, 0], "right": [-1, 0, 0], "out": list(direction)}[s["direction"]]
    goal = unit(np.array(goal, float) + rng.normal(size=3) * s["messy"] * 0.30)
    along = goal - direction * (goal @ direction)
    if np.linalg.norm(along) < 0.15:
        along = np.array([0, 0.3, 1.0]) - direction * direction[2]
    heading = unit(unit(along) * (1 - s["lift"] * 0.75) + direction * s["lift"])

    steps, length = 7, s["length"] * hh * size
    position = skull(d, direction[None])[0] + direction * gap * 0.35
    path = [position]
    for i in range(steps):
        position = position + heading * length / steps
        away = position - center
        ground = skull(d, away[None])[0] + unit(away) * gap * 0.9
        inside = np.linalg.norm(position - center) < np.linalg.norm(ground - center)
        if inside and away[1] > -0.35 * hh:
            position = ground
        path.append(position)
        fall = np.array([0, -1.0, 0]) if s["bend"] > 0 else np.array([0, 1.0, 0])
        heading = unit(heading + fall * abs(s["bend"]) * 0.42)
        if s["curl"]:
            axis = unit(np.cross(heading, direction) + 1e-6)
            heading = unit(heading + np.cross(axis, heading) * s["curl"] * 0.9)
    t = np.linspace(0, 1, len(path))
    wide = np.interp(t, [0, 0.25, 0.6, 1], [0.62, 1.0, 0.80, 0.0]) * (1 - s["blunt"]) + np.interp(t, [0, 0.2, 0.85, 1], [0.7, 1, 0.9, 0.55]) * s["blunt"]
    return lock_mesh(np.array(path), direction, s["width"] * hh * size, s["thick"], wide)


def lock_mesh(path: np.ndarray, up: np.ndarray, width: float, thick: float, profile=None, sides: int = 6) -> Mesh:
    """A tapered lock with a soft edge on the outside."""
    t = np.linspace(0, 1, len(path))
    wide = np.interp(t, [0, 0.25, 0.6, 1], [0.62, 1.0, 0.80, 0.0]) if profile is None else profile
    tangent, side, normal = frames(path, up)
    angle = np.arange(sides) * 2 * np.pi / sides
    rings = []
    for i in range(len(path)):
        r = max(wide[i], 0.02) * width / 2
        rings.append(path[i] + np.outer(np.cos(angle), side[i]) * r + np.outer(np.sin(angle), normal[i]) * r * thick)
    mesh = tube(rings, "open", "cap")
    mesh.attrs["strand"] = np.append(np.tile(np.cos(angle), len(path)), 0)
    mesh.attrs["lock"] = np.zeros(len(mesh.verts))
    fn = mesh.face_normals()
    middle = np.append(np.repeat(np.arange(len(path)), sides), len(path) - 1)
    return mesh if np.einsum("ij,ij->i", fn, mesh.verts[mesh.faces[:, 0]] - path[middle[mesh.faces[:, 0]]]).sum() > 0 else flip(mesh)


@tool(
    "hair", "tail", **HAIR,
    style=choice("pony", ["pony", "braid", "bun", "bubble", "drill"], "shape"),
    side=choice("back", ["back", "both", "left", "right", "top"], "where it is tied, both gives two"),
    height=number(0.72, -0.1, 1.05, "height on the head, 0.2 neck, 0.75 high, under a hat it is tied lower by itself"),
    length=number(0.9, 0.15, 4, "length in heads"),
    width=number(0.36, 0.08, 0.8, "width in heads"),
    lift=number(0.4, 0, 1, "stands away from the head before it falls"),
    band_color=color("red", "hair tie"),
    offset=number(0.35, 0, 2.5, "distance from the head, use the volume of the shell below"),
)
def tail(d: Dresser, s: dict, name: str) -> Piece:
    """Tied hair: ponytail, pigtails, braids, buns."""
    m, hh = d.m, d.m.head_height
    where = {"back": [180], "both": [105, -105], "left": [105], "right": [-105], "top": [180]}[s["side"]]
    meshes = []
    for number_, angle in enumerate(where):
        a = np.radians(angle)
        target = m.head_y(s["height"])
        phi = np.linspace(0.02, 2.2, 60)
        rays = np.stack([np.sin(a) * np.sin(phi), np.cos(phi), np.cos(a) * np.sin(phi)], 1)
        surface = skull(d, rays)
        direction = rays[np.argmin(np.abs(surface[:, 1] - target))] if s["side"] != "top" else unit(np.array([0, 1, -0.25]))
        root = skull(d, direction[None])[0] + direction * hh * (0.02 + 0.075 * s["offset"])
        prefix = "Tail" if len(where) == 1 else ("TailLeft" if angle > 0 else "TailRight")
        meshes.append(_tail(d, s, root, direction, prefix))
    piece = Piece(name, merge(meshes), "hair", {"color": s["color"], "detail_color": s["band_color"], **({"tip_color": s["tip_color"]} if s["tip_color"] else {})})
    d.pieces.append(piece)
    return piece


def _tail(d: Dresser, s: dict, root: np.ndarray, direction: np.ndarray, prefix: str) -> Mesh:
    m, hh = d.m, d.m.head_height
    width = s["width"] * hh
    if s["style"] == "bun":
        ball = _ball(12, 7)
        shape = ball.verts * width * 0.95
        ridge = 1 + 0.07 * np.cos(np.arctan2(ball.verts[:, 0], ball.verts[:, 1]) * 5 + ball.verts[:, 2] * 5)
        ball.verts = shape * ridge[:, None] * [1, 1, 0.82] @ _basis(direction).T + root + direction * width * 0.55
        ball.attrs["strand"], ball.attrs["lock"] = np.sin(ball.attrs["u"] * 10 * np.pi), np.zeros(len(ball.verts))
        parts = [ball, _tie(d, root + direction * width * 0.08, direction, width * 0.42)]
        for p in parts:
            p.attrs["w"] = _hair_weights(d, p.verts, "none")
        return merge([d.sheet(parts[0]), d.sheet(parts[1], DETAIL)])

    length = s["length"] * hh
    steps = int(np.clip(length / hh * 9, 7, 26))
    heading, position, path = unit(direction + np.array([0, 0.9 * s["lift"], 0])), root.copy(), [root - direction * hh * 0.02]
    for i in range(steps):
        path.append(position)
        position = position + heading * length / steps
        heading = unit(heading + np.array([0, -1.0, 0]) * (0.75 - 0.45 * s["lift"]) * 9 / max(steps, 9))
        flat = np.array([position[0], 0, position[2]])
        if position[1] < m.chin and np.linalg.norm(flat) > 1e-6:
            hit = d.around(np.array([position[1]]), np.array([np.arctan2(position[0], position[2])]))
            if hit["hit"][0]:
                need = np.hypot(hit["points"][0, 0], hit["points"][0, 2]) + width * 0.42
                now = np.linalg.norm(flat)
                if now < need:
                    position[[0, 2]] *= min(need / now, 1.12)
        away = position - m.head_center
        ground = skull(d, away[None])[0]
        if np.linalg.norm(away) < np.linalg.norm(ground - m.head_center) + width * 0.40 and away[1] > -0.4 * hh:
            position = ground + unit(away) * width * 0.40
    path = np.array(path)
    t = np.linspace(0, 1, len(path))

    if s["style"] == "braid":
        beads = max(3, round(length / width / 0.55))
        fine = curve(path, np.linspace(0, 1, beads * 4 + 1))
        t = np.linspace(0, 1, len(fine))
        wide = (0.66 + 0.34 * np.abs(np.sin(t * beads * np.pi))) * np.interp(t, [0, 0.1, 0.75, 1], [0.7, 1, 0.85, 0.35])
        mesh = lock_mesh(fine, direction, width * 0.72, 0.8, wide, 8)
        mesh.attrs["braid"] = np.append(np.repeat(t * beads, 8), beads)
    elif s["style"] == "bubble":
        beads = max(2, round(length / width / 1.1))
        fine = curve(path, np.linspace(0, 1, beads * 5 + 1))
        t = np.linspace(0, 1, len(fine))
        mesh = lock_mesh(fine, direction, width, 0.95, 0.38 + 0.62 * np.abs(np.sin(t * beads * np.pi)) ** 0.7, 8)
    elif s["style"] == "drill":
        turns = length / width * 1.1
        fine = curve(path, np.linspace(0, 1, 40))
        t = np.linspace(0, 1, 40)
        _, side, normal = frames(fine, direction)
        spin = t * turns * 2 * np.pi
        wide = np.interp(t, [0, 0.12, 0.55, 1], [0.4, 1, 0.8, 0.1])
        fine = fine + (np.cos(spin)[:, None] * side + np.sin(spin)[:, None] * normal) * (width * 0.24 * wide)[:, None]
        mesh = lock_mesh(fine, direction, width * 0.9, 1.0, wide, 7)
    else:
        mesh = lock_mesh(path, direction, width, 0.78, np.interp(t, [0, 0.06, 0.30, 0.65, 1], [0.42, 0.55, 1.0, 0.86, 0.0]), 10)
        ring = np.append(np.tile(np.arange(10), len(path)), 0)
        center = np.append(np.repeat(np.arange(len(path)), 10), len(path) - 1)
        mesh.verts = path[center] + (mesh.verts - path[center]) * (1 + 0.13 * np.where(ring % 2, 1, -1))[:, None]
        mesh.attrs["strand"] = np.where(ring % 2, 0.0, 1.0)

    if length > 0.5 * hh:
        _hair_bones(d, prefix, path[1], path[-1], 3 if length > 1.2 * hh else 2)
    mesh.attrs["w"] = _hair_weights(d, mesh.verts, prefix)
    tie = _tie(d, path[1] + (path[2] - path[1]) * 0.2, unit(path[2] - path[0]), width * (0.34 if s["style"] != "braid" else 0.30))
    tie.attrs["w"] = _hair_weights(d, tie.verts, "none")
    parts = [d.sheet(mesh), d.sheet(tie, DETAIL)]
    if s["style"] == "braid":
        end_tie = _tie(d, path[-2], unit(path[-1] - path[-3]), width * 0.22)
        end_tie.attrs["w"] = _hair_weights(d, end_tie.verts, prefix)
        parts.append(d.sheet(end_tie, DETAIL))
    return merge(parts)


def _tie(d: Dresser, center: np.ndarray, axis: np.ndarray, radius: float) -> Mesh:
    basis = _basis(axis)
    a = np.arange(8) * 2 * np.pi / 8
    circle = lambda r, h: center + np.outer(np.cos(a), basis[:, 0]) * r + np.outer(np.sin(a), basis[:, 1]) * r + axis * h
    w = radius * 0.32
    return tube([circle(radius * 0.8, -w * 1.3), circle(radius * 1.12, -w * 0.6), circle(radius * 1.12, w * 0.6), circle(radius * 0.8, w * 1.3)])


def _basis(axis: np.ndarray) -> np.ndarray:
    axis = unit(axis)
    x = unit(np.cross([0, 1, 0] if abs(axis[1]) < 0.9 else [0, 0, 1], axis))
    return np.stack([x, np.cross(axis, x), axis], 1)


def _ball(sides: int, rows: int) -> Mesh:
    phi = np.linspace(0, np.pi, rows)[1:-1]
    a = np.arange(sides) * 2 * np.pi / sides
    rings = [np.stack([np.cos(a) * np.sin(p), np.sin(a) * np.sin(p), np.full(sides, -np.cos(p))], 1) for p in phi]
    mesh = tube(rings, "cap", "cap")
    mesh.verts[-2], mesh.verts[-1] = [0, 0, -1], [0, 0, 1]
    return mesh


# beards ---------------------------------------------------------------------------------------------------------------


@tool(
    "hair", "beard", **HAIR,
    style=choice("full", ["full", "goatee", "chin", "moustache", "handlebar", "walrus", "mutton"], "shape"),
    length=number(0.3, 0, 2, "how far it grows down from the chin"),
    volume=number(0.35, 0.1, 1.2, "thickness"),
    size=number(1.0, 0.5, 1.6, "width of moustache or goatee"),
)
def beard(d: Dresser, s: dict, name: str) -> Piece:
    """Beards and moustaches."""
    m, hh, skin = d.m, d.m.head_height, d.skin
    mouth = m.head.get("mouth_height", 0.22)
    parts = []
    if s["style"] in ("moustache", "handlebar", "walrus", "full", "goatee"):
        parts += _moustache(d, s, mouth)
    if s["style"] in ("full", "goatee", "chin", "mutton"):
        h = skin.attrs["axial"] - 1.2
        theta = np.abs(np.degrees(np.arctan2(skin.verts[:, 0], skin.verts[:, 2])))
        x, y = skin.verts[:, 0] / hh, h
        front = skin.verts[:, 2] > 0
        side_line = np.interp(theta, [0, 25, 55, 80, 95], [mouth + 0.085, mouth + 0.08, mouth + 0.02, mouth + 0.20, mouth + 0.26])
        if s["style"] == "full":
            inside = np.minimum(side_line - y, (92 - theta) / 90)
            around = np.maximum(mouth - 0.040 - y, (np.abs(x) - 0.150) * 0.9)
            inside = np.where(front, np.minimum(inside, around), inside)
        elif s["style"] == "goatee":
            inside = np.where(front, np.minimum(0.105 * s["size"] - np.abs(x) * (1 + 1.2 * np.maximum(mouth - 0.12 - y, 0)), mouth - 0.045 - y), -1)
        elif s["style"] == "chin":
            inside = np.where(front, np.minimum(0.11 * s["size"] - np.abs(x), mouth - 0.065 - y), -1)
        else:
            inside = np.minimum(np.minimum(side_line - y, (92 - theta) / 90), np.where(theta < 42, (theta - 30) / 90, 1))
        inside = np.where((h < -0.12) | (skin.attrs["axial"] < 1.08), -1, inside)

        thickness = hh * 0.05 * s["volume"] * smoothstep(0, 0.10, inside) + hh * 0.012
        mesh = d.skin.copy()
        down = smoothstep(0.16, -0.02, h) * smoothstep(75, 15, theta) * front
        mesh.verts = mesh.verts + skin.normals() * thickness[:, None]
        mesh.verts[:, 1] -= down * s["length"] * hh * 0.45
        mesh.verts[:, 2] += down * hh * (0.03 + 0.03 * s["length"])
        mesh.verts[:, 0] *= 1 - down * 0.25 * min(s["length"], 1)
        mesh.attrs["to_hem"] = inside
        mesh = cut(mesh, inside)
        mesh.attrs["strand"], mesh.attrs["lock"] = np.cos(np.arctan2(mesh.verts[:, 0], mesh.verts[:, 2]) * 30), np.zeros(len(mesh.verts))
        mesh = d.sheet(mesh)
        mesh.attrs["u"], mesh.attrs["v"] = (np.arctan2(mesh.verts[:, 0], mesh.verts[:, 2]) / np.pi + 1) / 2, 1 - np.clip(level(d, mesh.verts[:, 1]) + 0.5, 0, 1)
        parts.append(d.finish(mesh, hh * 0.012, hh * 0.004))
    mesh = merge(parts)
    piece = Piece(name, mesh, "hair", {k: s[k] for k in ("color", "tip_color") if s[k]})
    piece.look = {"beard": True}
    d.pieces.append(piece)
    return piece


def _moustache(d: Dresser, s: dict, mouth: float) -> list[Mesh]:
    m, hh, size = d.m, d.m.head_height, s["size"]
    shapes = {"moustache": [(0.0, 0.055), (0.07, 0.060), (0.13, 0.030), (0.17, -0.005)], "handlebar": [(0.0, 0.055), (0.08, 0.050), (0.15, 0.030), (0.21, 0.050), (0.23, 0.085)], "full": [(0.0, 0.060), (0.07, 0.062), (0.13, 0.020), (0.165, -0.050)], "goatee": [(0.0, 0.052), (0.06, 0.054), (0.105, 0.020), (0.125, -0.045)], "walrus": [(0.0, 0.070), (0.07, 0.065), (0.13, 0.015), (0.155, -0.055)]}[s["style"]]
    result = []
    for side in (1, -1):
        flat = np.array([[side * x * size * hh, m.head_y(mouth + y), m.head_height * 2] for x, y in shapes])
        flat = curve(flat, np.linspace(0, 1, 7))
        hit = d.project(flat, np.tile([0, 0, -1.0], (7, 1)), "head")
        points = hit["points"] + hit["normals"] * hh * 0.018 * (0.6 + s["volume"])
        thick = {"walrus": 0.15, "moustache": 0.10, "handlebar": 0.075, "full": 0.12, "goatee": 0.075}[s["style"]]
        mesh = lock_mesh(points, np.array([0, 0, 1.0]), thick * hh * size ** 0.5, 0.7 + s["volume"], np.interp(np.linspace(0, 1, 7), [0, 0.3, 0.7, 1], [0.75, 1, 0.7, 0.0]))
        mesh.attrs["w"] = hit["weights"].mean(0) * np.ones((len(mesh.verts), 1))
        result.append(d.sheet(mesh))
    return result
