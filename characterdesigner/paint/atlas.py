"""Unwraps all pieces into one texture and tells the painter for every pixel where it lies on the figure."""

from __future__ import annotations

from dataclasses import dataclass, field

import moderngl
import numpy as np
from scipy.ndimage import distance_transform_edt

from ..body.measures import Measures
from ..body.skin import ARM_L, ARM_R, FOOT_L, FOOT_R, HAND_L, HAND_R, HEAD, LEG_L, LEG_R, TORSO
from ..clothes.dresser import INSIDE, SHEET, Piece
from ..core.math3d import unit
from ..output.render import renderer

HAIR_SHELL = 21


@dataclass
class Surface:
    """A piece as separate triangles, ready for the graphics card."""

    piece: Piece
    verts: np.ndarray
    normals: np.ndarray
    tris: np.ndarray
    weights: np.ndarray
    source: np.ndarray
    face: np.ndarray
    metric: np.ndarray
    region: np.ndarray
    uv: np.ndarray = None
    light: np.ndarray = None


def unwrap(m: Measures, piece: Piece) -> tuple[Surface, list[np.ndarray]]:
    """Cut a piece into flat charts. Returns the surface and the vertex indices of every chart."""
    mesh = piece.mesh
    tris, face = mesh.triangles()
    region = mesh.face_attrs["region"][face].copy()
    zone = mesh.face_attrs["zone"][face]
    if piece.kind == "hair" and "strand" in mesh.attrs and "u" in mesh.attrs:
        region[(region == SHEET) & (zone == 0) & (np.ptp(mesh.attrs["u"][tris], axis=1) < 2)] = HAIR_SHELL

    corners = mesh.verts[tris]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    middle = corners.mean(1)
    flat = np.zeros((len(tris), 3, 2))
    chart = np.zeros(len(tris), int)

    def cylinder(use, angle, along, radius):
        a = angle[use]
        reference = np.arctan2(np.sin(a).mean(1), np.cos(a).mean(1))[:, None]
        flat[use, :, 0] = (reference + (a - reference + np.pi) % (2 * np.pi) - np.pi) * radius
        flat[use, :, 1] = along[use]

    torso = region == TORSO
    if torso.any():
        center = np.interp(corners[..., 1], m.torso_y(np.linspace(0, 1, 20)), m.torso_section(np.linspace(0, 1, 20))["center"])
        offset = np.stack([corners[..., 0], corners[..., 2] - center], -1)
        radius = np.linalg.norm(offset[torso], axis=-1).mean()
        cylinder(torso, np.arctan2(offset[..., 0], offset[..., 1]), corners[..., 1], radius)
    chart[torso] = 1

    for limb, side, number in ((ARM_L, 1, 2), (ARM_R, -1, 3), (LEG_L, 1, 4), (LEG_R, -1, 5)):
        use = region == limb
        if not use.any():
            continue
        p = corners * [side, 1, 1]
        if limb in (ARM_L, ARM_R):
            t = np.einsum("tci,i->tc", p - m.shoulder, m.arm_direction)
            axis = m.arm_direction
            up = np.array([-axis[1], axis[0], 0])
            local = p - m.arm_center(np.clip(t / m.arm_length, -0.1, 1.2))
            angle = np.arctan2(np.einsum("tci,i->tc", local, up), local[..., 2])
        else:
            local = p - m.leg_center(np.clip((m.crotch - p[..., 1]) / (m.crotch - m.ankle[1]), -0.2, 1.1))
            t, angle = p[..., 1], np.arctan2(local[..., 0], local[..., 2])
        cylinder(use, angle, t, np.linalg.norm(local[use], axis=-1).mean())
        chart[use] = number

    head = region == HEAD
    if head.any():
        offset = corners - m.head_center
        angle = np.arctan2(offset[..., 0], offset[..., 2])
        pole = np.hypot(offset[..., 0], offset[..., 2]) < 1e-5
        mean = np.arctan2(np.where(pole, 0, np.sin(angle)).sum(1), np.where(pole, 0, np.cos(angle)).sum(1))
        angle = np.where(pole, mean[:, None], angle)
        size = m.head_height * 0.46
        cylinder(head, angle, -np.arccos(np.clip(offset[..., 1] / np.maximum(np.linalg.norm(offset, axis=-1), 1e-9), -1, 1)) * size, size)
        chart[head] = 6
        throat = head & (mesh.attrs["axial"][tris].mean(1) < 1.19)
        if throat.any():
            cylinder(throat, angle, corners[..., 1], np.hypot(offset[throat][..., 0], offset[throat][..., 2]).mean())
            chart[throat] = 8

    shell = region == HAIR_SHELL
    if shell.any():
        u, v = mesh.attrs["u"][tris], mesh.attrs["v"][tris]
        wrap = (u.max(1) - u.min(1)) > 0.5
        u = np.where(wrap[:, None] & (u < 0.5), u + 1, u)
        extent = np.ptp(mesh.verts, axis=0)
        flat[shell, :, 0] = u[shell] * (extent[0] + extent[2]) * 1.4
        flat[shell, :, 1] = -v[shell] * extent[1] * 1.1
        chart[shell] = 7

    rest = chart == 0
    if rest.any():
        side = _flat_sides(tris[rest], unit(normal[rest]))
        chart[rest] = 10 + side[1]
        axis = side[0][:, None, None]
        flat[rest] = np.where(axis == 0, corners[rest][..., [2, 1]], np.where(axis == 1, corners[rest][..., [0, 2]], corners[rest][..., [0, 1]]))

    smooth = _corner_normals(mesh, tris, face, normal, piece.crease)
    count = len(tris) * 3
    surface = Surface(piece, corners.reshape(-1, 3), smooth.reshape(-1, 3), np.arange(count).reshape(-1, 3), mesh.attrs["w"][tris].reshape(count, -1), tris.ravel(), face, flat.reshape(-1, 2), region)
    groups = [np.nonzero(chart == c)[0] for c in np.unique(chart)]
    surface.zone = zone
    surface.middle = middle
    return surface, groups


def _flat_sides(tris: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Projection axis per triangle and connected chart numbers. Charts never overlap themselves."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    count = len(tris)
    edges = np.sort(np.stack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 1).reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(count), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    same = (edges[order][1:] == edges[order][:-1]).all(1)
    pairs = np.stack([owner[order][:-1][same], owner[order][1:][same]], 1)

    score = np.concatenate([np.maximum(n, 0), np.maximum(-n, 0)], 1)
    label = score.argmax(1)
    for _ in range(4):
        votes = score * 1.6
        np.add.at(votes, (pairs[:, 0], label[pairs[:, 1]]), 0.45)
        np.add.at(votes, (pairs[:, 1], label[pairs[:, 0]]), 0.45)
        label = np.where(score > 0.25, votes, 0).argmax(1)
    joined = pairs[label[pairs[:, 0]] == label[pairs[:, 1]]]
    parts = connected_components(coo_matrix((np.ones(len(joined)), (joined[:, 0], joined[:, 1])), (count, count)), directed=False)[1]
    return label % 3, parts


def _corner_normals(mesh, tris, face, normal, crease: float) -> np.ndarray:
    """Smooth shading, but edges sharper than the crease angle stay hard."""
    fn = mesh.face_normals()
    vertex = mesh.normals()[tris]
    own = unit(fn[face])
    hard = np.einsum("tci,ti->tc", vertex, own) < np.cos(np.radians(crease))
    result = np.where(hard[..., None], own[:, None], vertex)
    if "soft_normal" in mesh.attrs:
        soft = mesh.attrs["soft_normal"][tris]
        given = np.linalg.norm(soft, axis=-1, keepdims=True)
        result = np.where(given > 0.5, soft, result)
    return unit(result)


def pack(charts: list[tuple[np.ndarray, float]], size: int) -> tuple[list[tuple[float, float]], float]:
    """Place rectangles on shelves. charts holds (width, height) and density. Returns offsets in pixels and pixels per metre."""
    sizes = np.array([wh * density for wh, density in charts])
    low, high = 1.0, 40000.0
    pad = max(3, size // 340)

    def attempt(scale: float):
        px = np.ceil(sizes * scale) + pad * 2
        order = np.argsort(-px[:, 1])
        x = y = shelf = 0
        places = [None] * len(px)
        for i in order:
            w, h = px[i]
            if w > size:
                return None
            if x + w > size:
                x, y, shelf = 0, y + shelf, 0
            shelf = max(shelf, h)
            if y + h > size:
                return None
            places[i] = (x + pad, y + pad)
            x += w
        return places

    best = None
    for _ in range(22):
        middle = np.sqrt(low * high)
        places = attempt(middle)
        if places:
            low, best = middle, (places, middle)
        else:
            high = middle
    return best


@dataclass
class Canvas:
    """All pixels of one piece. Arrays have one row per pixel."""

    surface: Surface
    index: np.ndarray
    corner: np.ndarray
    bary: np.ndarray
    color: np.ndarray = None
    cache: dict = field(default_factory=dict)

    def attr(self, name: str) -> np.ndarray:
        """Any vertex attribute of the mesh, interpolated."""
        if name not in self.cache:
            values = self.surface.piece.mesh.attrs[name][self.surface.source[self.corner]]
            self.cache[name] = np.einsum("pk,pk...->p...", self.bary, values)
        return self.cache[name]

    def of(self, values: np.ndarray) -> np.ndarray:
        return np.einsum("pk,pk...->p...", self.bary, values[self.corner])

    @property
    def p(self) -> np.ndarray:
        if "p" not in self.cache:
            self.cache["p"] = self.of(self.surface.verts)
        return self.cache["p"]

    @property
    def n(self) -> np.ndarray:
        if "n" not in self.cache:
            self.cache["n"] = unit(self.of(self.surface.normals))
        return self.cache["n"]

    @property
    def flat(self) -> np.ndarray:
        if "flat" not in self.cache:
            self.cache["flat"] = self.of(self.surface.metric)
        return self.cache["flat"]

    @property
    def light(self) -> np.ndarray:
        return self.of(self.surface.light)

    @property
    def zone(self) -> np.ndarray:
        return self.surface.zone[self.corner[:, 0] // 3]

    @property
    def region(self) -> np.ndarray:
        return self.surface.region[self.corner[:, 0] // 3]


def layout(m: Measures, pieces: list[Piece], size: int) -> tuple[list[Surface], list[Canvas], np.ndarray]:
    """Unwrap and pack everything. Returns surfaces with texture coordinates, one canvas per piece and the empty picture."""
    surfaces, charts, owners = [], [], []
    for piece in pieces:
        surface, groups = unwrap(m, piece)
        surfaces.append(surface)
        for group in groups:
            corners = (group[:, None] * 3 + np.arange(3)).ravel()
            low, high = surface.metric[corners].min(0), surface.metric[corners].max(0)
            density = piece.detail
            region = surface.region[group[0]]
            if region == HEAD:
                density *= 1.9
            elif region in (HAND_L, HAND_R, FOOT_L, FOOT_R):
                density *= 0.8
            elif (surface.zone[group] == INSIDE).all():
                density *= 0.25
            charts.append((high - low, density))
            owners.append((surface, corners, low, density))

    places, scale = pack(charts, size)
    for surface in surfaces:
        surface.uv = np.zeros((len(surface.verts), 2))
    for (surface, corners, low, density), place in zip(owners, places):
        surface.uv[corners] = ((surface.metric[corners] - low) * density * scale + place) / size

    ids, bary = _rasterize(surfaces, size)
    canvases, start = [], 0
    for surface in surfaces:
        count = len(surface.tris)
        index = np.nonzero((ids >= start) & (ids < start + count))[0]
        tri = ids[index] - start
        canvases.append(Canvas(surface, index, surface.tris[tri], bary[index]))
        start += count
    return surfaces, canvases, ids


def _rasterize(surfaces: list[Surface], size: int) -> tuple[np.ndarray, np.ndarray]:
    gl = renderer().context
    program = gl.program(
        "#version 330\nin vec2 uv; in vec3 corner; in float face; out vec3 b; flat out float f; void main() { b = corner; f = face; gl_Position = vec4(uv * 2 - 1, 0, 1); }",
        "#version 330\nin vec3 b; flat in float f; out vec4 c; void main() { c = vec4(b.xy, f, 1); }")
    uv = np.concatenate([s.uv[s.tris].reshape(-1, 2) for s in surfaces])
    data = np.zeros((len(uv), 6), "f4")
    data[:, :2] = uv
    data[:, 2:5] = np.tile(np.eye(3), (len(uv) // 3, 1))
    data[:, 5] = np.repeat(np.arange(len(uv) // 3), 3)
    texture = gl.texture((size, size), 4, dtype="f4")
    target = gl.framebuffer([texture])
    target.use()
    target.clear(0, 0, -1, 0)
    gl.disable(moderngl.DEPTH_TEST)
    gl.vertex_array(program, [(gl.buffer(data.tobytes()), "2f 3f 1f", "uv", "corner", "face")]).render()
    raw = np.frombuffer(texture.read(), "f4").reshape(-1, 4)
    gl.enable(moderngl.DEPTH_TEST)
    ids = np.where(raw[:, 3] > 0, np.round(raw[:, 2]), -1).astype(int)
    b = np.clip(raw[:, :2], 0, 1).astype(float)
    return ids, np.stack([b[:, 0], b[:, 1], np.clip(1 - b[:, 0] - b[:, 1], 0, 1)], 1)


def bleed(picture: np.ndarray, ids: np.ndarray, size: int) -> np.ndarray:
    """Let colours run over the borders of the charts, so no seams appear."""
    empty = (ids < 0).reshape(size, size)
    nearest = distance_transform_edt(empty, return_distances=False, return_indices=True)
    image = picture.reshape(size, size, 3)
    return image[nearest[0], nearest[1]]


def ambient_light(surfaces: list[Surface], directions: int = 56) -> None:
    """How much open sky every point sees. Creases, armpits and the skin under a hat become darker."""
    gl = renderer().context
    verts = np.concatenate([s.verts for s in surfaces])
    normals = np.concatenate([s.normals for s in surfaces])
    center, reach = (verts.max(0) + verts.min(0)) / 2, np.linalg.norm(np.ptp(verts, axis=0)) / 2 * 1.02
    size = 384

    from ..output.render import SHADOW, _look_at, _ortho
    program = gl.program(SHADOW, "#version 330\nvoid main() {}")
    buffer = gl.buffer(verts.astype("f4").tobytes())
    array = gl.vertex_array(program, [(buffer, "3f", "position")])
    depth = gl.depth_texture((size, size))
    target = gl.framebuffer(depth_attachment=depth)
    gl.enable(moderngl.DEPTH_TEST)

    golden = np.pi * (3 - np.sqrt(5))
    seen, total = np.zeros(len(verts)), np.zeros(len(verts))
    for i in range(directions):
        y = 1 - 1.45 * (i + 0.5) / directions
        r = np.sqrt(max(1 - y * y, 0))
        look = np.array([np.cos(i * golden) * r, y, np.sin(i * golden) * r])
        matrix = _ortho(reach, 0.0, reach * 4) @ _look_at(center + look * reach * 2, center)
        target.use()
        target.clear(depth=1.0)
        program["light"].write(matrix.T.astype("f4").tobytes())
        array.render()
        picture = np.frombuffer(depth.read(), "f4").reshape(size, size)
        q = (np.c_[verts + normals * reach * 0.012, np.ones(len(verts))] @ matrix.T)[:, :3] * 0.5 + 0.5
        x, row = np.clip((q[:, 0] * size).astype(int), 0, size - 1), np.clip((q[:, 1] * size).astype(int), 0, size - 1)
        facing = np.maximum(normals @ look, 0)
        open_sky = q[:, 2] <= picture[row, x] + 0.004
        seen += facing * open_sky
        total += facing
    value = np.where(total > 0.5, seen / np.maximum(total, 1e-6), 0.55)

    key = np.unique(np.round(verts / reach * 4000).astype(int), axis=0, return_inverse=True)[1].ravel()
    mean = np.bincount(key, value) / np.maximum(np.bincount(key), 1)
    value = mean[key]
    start = 0
    for s in surfaces:
        s.light = _smoothed(value[start:start + len(s.verts)], s.source, len(s.piece.mesh.verts), s.piece.mesh.edges())
        start += len(s.verts)


def _smoothed(value: np.ndarray, source: np.ndarray, count: int, edges: np.ndarray) -> np.ndarray:
    """Average with the neighbours, so single hidden points leave no blots."""
    used = np.maximum(np.bincount(source, minlength=count), 1)
    point = np.bincount(source, value, count) / used
    corner = value - point[source]
    degree = 1 + np.bincount(edges[:, 0], minlength=count) + np.bincount(edges[:, 1], minlength=count)
    for _ in range(2):
        point = (point + np.bincount(edges[:, 0], point[edges[:, 1]], count) + np.bincount(edges[:, 1], point[edges[:, 0]], count)) / degree
    return np.clip(point[source] + corner * 0.5, 0, 1)
