"""Polygon mesh with smooth subdivision, clean cuts and per vertex attributes that survive both."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Mesh:
    """Quads and triangles. A triangle stores -1 in the fourth corner."""

    verts: np.ndarray
    faces: np.ndarray
    attrs: dict[str, np.ndarray] = field(default_factory=dict)
    face_attrs: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        self.verts = np.asarray(self.verts, float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, int).reshape(-1, 4)

    def copy(self) -> Mesh:
        return Mesh(self.verts.copy(), self.faces.copy(), {k: v.copy() for k, v in self.attrs.items()}, {k: v.copy() for k, v in self.face_attrs.items()})

    def triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """Triangle corners and the face each triangle comes from. Quads are split along the shorter diagonal."""
        quad = self.faces[:, 3] >= 0
        index = np.arange(len(self.faces))
        q = self.faces[quad]

        flip = np.linalg.norm(self.verts[q[:, 0]] - self.verts[q[:, 2]], axis=1) > np.linalg.norm(self.verts[q[:, 1]] - self.verts[q[:, 3]], axis=1) * 1.0001
        first = np.where(flip[:, None], q[:, [0, 1, 3]], q[:, [0, 1, 2]])
        second = np.where(flip[:, None], q[:, [1, 2, 3]], q[:, [0, 2, 3]])

        tris = np.concatenate([self.faces[~quad][:, :3], first, second])
        source = np.concatenate([index[~quad], index[quad], index[quad]])
        return tris, source

    def face_normals(self) -> np.ndarray:
        f = self.faces
        last = np.where(f[:, 3] >= 0, f[:, 3], f[:, 0])
        n = np.cross(self.verts[f[:, 2]] - self.verts[f[:, 0]], self.verts[last] - self.verts[f[:, 1]])
        return n

    def normals(self) -> np.ndarray:
        """Smooth vertex normals, weighted by area."""
        n = np.zeros_like(self.verts)
        fn = self.face_normals()
        for corner in range(4):
            ok = self.faces[:, corner] >= 0
            np.add.at(n, self.faces[ok, corner], fn[ok])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def edges(self) -> np.ndarray:
        """All directed edges as (from, to, face)."""
        result = []
        count = np.where(self.faces[:, 3] >= 0, 4, 3)
        for corner in range(4):
            ok = corner < count
            nxt = np.where(corner + 1 < count, corner + 1, 0)
            rows = np.nonzero(ok)[0]
            result.append(np.stack([self.faces[rows, corner], self.faces[rows, nxt[rows]], rows], 1))
        return np.concatenate(result)

    def boundary_loops(self) -> list[np.ndarray]:
        """Ordered vertex loops along all open borders, in face direction."""
        e = self.edges()
        size = len(self.verts)
        keys = e[:, 0] * size + e[:, 1]
        open_edges = e[~np.isin(keys, e[:, 1] * size + e[:, 0])]
        following = {int(a): int(b) for a, b in open_edges[:, :2]}

        loops = []
        while following:
            start = next(iter(following))
            loop, current = [start], following.pop(start)
            while current != start and current in following:
                loop.append(current)
                current = following.pop(current)
            if len(loop) > 2:
                loops.append(np.array(loop))
        return loops

    def select(self, keep: np.ndarray) -> Mesh:
        """Keep only some faces and drop unused vertices."""
        faces = self.faces[keep]
        used = np.unique(faces[faces >= 0])
        remap = np.full(len(self.verts) + 1, -1)
        remap[used] = np.arange(len(used))
        return Mesh(self.verts[used], remap[faces], {k: v[used] for k, v in self.attrs.items()}, {k: v[keep] for k, v in self.face_attrs.items()})

    def add_verts(self, verts: np.ndarray, like: np.ndarray, **changes) -> np.ndarray:
        """Append vertices that copy the attributes of existing ones. Returns the new indices."""
        start = len(self.verts)
        self.verts = np.concatenate([self.verts, verts])
        for name, value in self.attrs.items():
            extra = changes[name] if name in changes else value[like]
            self.attrs[name] = np.concatenate([value, np.broadcast_to(extra, (len(verts),) + value.shape[1:])])
        return np.arange(start, start + len(verts))

    def add_faces(self, faces: np.ndarray, **face_attrs) -> None:
        faces = np.asarray(faces, int).reshape(-1, 4)
        self.faces = np.concatenate([self.faces, faces])
        for name, value in self.face_attrs.items():
            self.face_attrs[name] = np.concatenate([value, np.full(len(faces), face_attrs.get(name, 0), value.dtype)])


def merge(meshes: list[Mesh]) -> Mesh:
    """Join meshes. Attributes missing in one of them become 0."""
    names = {k: v for m in meshes for k, v in m.attrs.items()}
    face_names = {k: v for m in meshes for k, v in m.face_attrs.items()}
    offset, faces = 0, []
    for m in meshes:
        faces.append(np.where(m.faces >= 0, m.faces + offset, -1))
        offset += len(m.verts)

    attrs = {k: _stack([m.attrs.get(k, np.zeros((len(m.verts),) + v.shape[1:])) for m in meshes]) for k, v in names.items()}
    face_attrs = {k: np.concatenate([m.face_attrs.get(k, np.zeros(len(m.faces), v.dtype)) for m in meshes]) for k, v in face_names.items()}
    return Mesh(np.concatenate([m.verts for m in meshes]), np.concatenate(faces), attrs, face_attrs)


def _stack(arrays: list[np.ndarray]) -> np.ndarray:
    """Join along the first axis. Narrow tables are filled up, because bones may be added while clothes and hair are made."""
    if arrays[0].ndim == 1:
        return np.concatenate(arrays)
    width = max(a.shape[1] for a in arrays)
    return np.concatenate([np.pad(a, ((0, 0), (0, width - a.shape[1]))) for a in arrays])


def subdivide(mesh: Mesh, levels: int = 1) -> Mesh:
    """Catmull-Clark. The original vertices stay first, attributes are smoothed the same way."""
    for _ in range(levels):
        mesh = _subdivide_once(mesh)
    return mesh


def _subdivide_once(mesh: Mesh) -> Mesh:
    names = list(mesh.attrs)
    columns = [mesh.verts] + [mesh.attrs[k].reshape(len(mesh.verts), -1) for k in names]
    values = np.concatenate(columns, 1)
    faces, count = mesh.faces, np.where(mesh.faces[:, 3] >= 0, 4, 3)
    n_v, n_f = len(values), len(faces)

    face_points = (values[faces[:, 0]] + values[faces[:, 1]] + values[faces[:, 2]] + np.where(count[:, None] == 4, values[faces[:, 3]], 0)) / count[:, None]

    directed = mesh.edges()
    low, high = np.minimum(directed[:, 0], directed[:, 1]), np.maximum(directed[:, 0], directed[:, 1])
    unique, edge_of, uses = np.unique(low * n_v + high, return_inverse=True, return_counts=True)
    a, b = unique // n_v, unique % n_v
    n_e = len(unique)

    middle = (values[a] + values[b]) / 2
    around = np.zeros((n_e, values.shape[1]))
    np.add.at(around, edge_of, face_points[directed[:, 2]])
    border = uses == 1
    edge_points = np.where(border[:, None], middle, (middle * 2 + around) / 4)

    valence = np.bincount(np.concatenate([a, b]), minlength=n_v)
    face_sum, face_count = np.zeros_like(values), np.bincount(directed[:, 0], minlength=n_v)
    np.add.at(face_sum, directed[:, 0], face_points[directed[:, 2]])
    middle_sum = np.zeros_like(values)
    np.add.at(middle_sum, a, middle)
    np.add.at(middle_sum, b, middle)

    n = np.maximum(valence, 1)[:, None]
    inner = (face_sum / np.maximum(face_count, 1)[:, None] + 2 * middle_sum / n + (n - 3) * values) / n
    border_sum = np.zeros_like(values)
    np.add.at(border_sum, a[border], middle[border])
    np.add.at(border_sum, b[border], middle[border])
    on_border = np.bincount(np.concatenate([a[border], b[border]]), minlength=n_v) > 0
    outer = (border_sum + 2 * values) / 4
    vertex_points = np.where(on_border[:, None], outer, inner)

    edge_index = np.full((n_f, 4), -1)
    corner = np.concatenate([np.full((count > c).sum(), c) for c in range(4)])
    edge_index[directed[:, 2], corner] = edge_of + n_v

    new_faces, owner = [], []
    for c in range(4):
        rows = np.nonzero(count > c)[0]
        previous = np.where(c > 0, c - 1, count[rows] - 1)
        new_faces.append(np.stack([faces[rows, c], edge_index[rows, c], rows + n_v + n_e, edge_index[rows, previous]], 1))
        owner.append(rows)
    owner = np.concatenate(owner)

    all_values = np.concatenate([vertex_points, edge_points, face_points])
    attrs, at = {}, 3
    for k in names:
        width = mesh.attrs[k].reshape(n_v, -1).shape[1]
        attrs[k] = all_values[:, at:at + width].reshape((len(all_values),) + mesh.attrs[k].shape[1:])
        at += width
    return Mesh(all_values[:, :3], np.concatenate(new_faces), attrs, {k: v[owner] for k, v in mesh.face_attrs.items()})


def fit_cage(mesh: Mesh, rounds: int = 4) -> Mesh:
    """Move the cage so that the smooth surface passes through the given points instead of shrinking away from them."""
    bare = Mesh(mesh.verts.copy(), mesh.faces)
    for _ in range(rounds):
        smooth = subdivide(bare, 2).verts[:len(mesh.verts)]
        bare.verts += (mesh.verts - smooth) * 0.8
    result = mesh.copy()
    result.verts = bare.verts
    return result


def cut(mesh: Mesh, value: np.ndarray, snap: float = 0.3) -> Mesh:
    """Keep the side where value >= 0. Vertices close to the line slide onto it, so no thin slivers appear."""
    mesh = mesh.copy()
    value = np.asarray(value, float).copy()
    if (value >= 0).all():
        return mesh

    directed = mesh.edges()
    va, vb = value[directed[:, 0]], value[directed[:, 1]]
    crossing = directed[(va * vb) < 0]
    if len(crossing):
        pairs = np.concatenate([crossing[:, :2], crossing[:, 1::-1]])
        share = value[pairs[:, 0]] / (value[pairs[:, 0]] - value[pairs[:, 1]])
        near = share < snap
        pairs, share = pairs[near], share[near]
        order = np.argsort(-share)
        target, amount = {}, {}
        for (v, w), s in zip(pairs[order], share[order]):
            target[int(v)], amount[int(v)] = int(w), s
        moved = [v for v in target if target[v] not in target or amount[v] < amount[target[v]]]
        if moved:
            m, w = np.array(moved), np.array([target[v] for v in moved])
            s = np.array([amount[v] for v in moved])
            for array in [mesh.verts, *mesh.attrs.values()]:
                shape = (-1,) + (1,) * (array.ndim - 1)
                array[m] = array[m] * (1 - s.reshape(shape)) + array[w] * s.reshape(shape)
            value[m] = 0

    inside = value >= 0
    count = np.where(mesh.faces[:, 3] >= 0, 4, 3)
    corner_in = np.where(mesh.faces >= 0, inside[mesh.faces], False)
    strictly = np.where(mesh.faces >= 0, value[mesh.faces] > 0, False).any(1)
    total = corner_in.sum(1)
    whole = (total == count) & strictly
    partial = np.nonzero((total > 0) & (total < count) & strictly)[0]

    new_points: dict[tuple[int, int], int] = {}
    ends, shares, faces, owners = [], [], [], []

    def point(p: int, q: int) -> int:
        key = (min(p, q), max(p, q))
        if key not in new_points:
            new_points[key] = len(mesh.verts) + len(ends)
            ends.append(key)
            shares.append(value[key[0]] / (value[key[0]] - value[key[1]]))
        return new_points[key]

    for f in partial:
        ring = [int(v) for v in mesh.faces[f] if v >= 0]
        polygon = []
        for p, q in zip(ring, ring[1:] + ring[:1]):
            if inside[p]:
                polygon.append(p)
            if value[p] * value[q] < 0:
                polygon.append(point(p, q))
        for piece in _split(polygon):
            faces.append(piece)
            owners.append(f)

    if ends:
        a, b, s = np.array([e[0] for e in ends]), np.array([e[1] for e in ends]), np.array(shares)
        blend = lambda x: x[a] * (1 - s.reshape((-1,) + (1,) * (x.ndim - 1))) + x[b] * s.reshape((-1,) + (1,) * (x.ndim - 1))
        mesh.verts = np.concatenate([mesh.verts, blend(mesh.verts)])
        mesh.attrs = {k: np.concatenate([v, blend(v)]) for k, v in mesh.attrs.items()}

    keep = np.nonzero(whole)[0]
    owner = np.concatenate([keep, np.array(owners, int)])
    all_faces = np.concatenate([mesh.faces[keep], np.array(faces, int).reshape(-1, 4)])
    result = Mesh(mesh.verts, all_faces, mesh.attrs, {k: v[owner] for k, v in mesh.face_attrs.items()})
    return result.select(np.ones(len(all_faces), bool))


def _split(polygon: list[int]) -> list[list[int]]:
    if len(polygon) < 3:
        return []
    if len(polygon) == 3:
        return [polygon + [-1]]
    if len(polygon) == 4:
        return [polygon]
    return [polygon[:4], *_split([polygon[0], *polygon[3:]])]


def tube(rings: list[np.ndarray], start: str = "open", end: str = "open") -> Mesh:
    """Connect rings of equal size. Ends can be open or closed with a middle point ("cap"). Attributes: u around, v along."""
    size = len(rings[0])
    verts = np.concatenate(rings)
    faces = []
    for r in range(len(rings) - 1):
        for k in range(size):
            a, b = r * size + k, r * size + (k + 1) % size
            faces.append([a, b, b + size, a + size])
    v = np.repeat(np.linspace(0, 1, len(rings)), size)
    u = np.tile(np.arange(size) / size, len(rings))

    if start == "cap":
        verts, v, u = np.concatenate([verts, rings[0].mean(0)[None]]), np.append(v, 0), np.append(u, 0)
        faces += [[len(verts) - 1, (k + 1) % size, k, -1] for k in range(size)]
    if end == "cap":
        verts, v, u = np.concatenate([verts, rings[-1].mean(0)[None]]), np.append(v, 1), np.append(u, 0)
        base = (len(rings) - 1) * size
        faces += [[len(verts) - 1, base + k, base + (k + 1) % size, -1] for k in range(size)]
    return Mesh(verts, faces, {"u": u, "v": v})


def grid(points: np.ndarray, closed: bool = False) -> Mesh:
    """A sheet from a (rows, columns, 3) array."""
    rows, columns = points.shape[:2]
    faces = []
    for r in range(rows - 1):
        for c in range(columns if closed else columns - 1):
            a, b = r * columns + c, r * columns + (c + 1) % columns
            faces.append([a, b, b + columns, a + columns])
    v, u = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, columns, endpoint=not closed), indexing="ij")
    return Mesh(points.reshape(-1, 3), faces, {"u": u.ravel(), "v": v.ravel()})


def flip(mesh: Mesh) -> Mesh:
    result = mesh.copy()
    quad = result.faces[:, 3] >= 0
    result.faces[quad] = result.faces[quad][:, ::-1]
    result.faces[~quad, :3] = result.faces[~quad, :3][:, ::-1]
    return result


def mirror(mesh: Mesh) -> Mesh:
    result = flip(mesh)
    result.verts = result.verts * [-1, 1, 1]
    return result


def solidify(mesh: Mesh, thickness: float, direction: np.ndarray | None = None) -> Mesh:
    """Give a sheet a back side and closed edges."""
    n = mesh.normals() if direction is None else direction
    back = flip(mesh)
    back.verts = back.verts - n * thickness
    joined = merge([mesh, back])
    size = len(mesh.verts)
    rim = [[b, a, a + size, b + size] for loop in mesh.boundary_loops() for a, b in zip(loop, np.roll(loop, -1))]
    joined.add_faces(np.array(rim))
    return joined
