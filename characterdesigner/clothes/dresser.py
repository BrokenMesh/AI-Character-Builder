"""The dressing table. Clothes start as a copy of the skin that is lifted, hung and cut, so they always fit and never clip."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from ..body.measures import Measures
from ..body.rig import Rig
from ..body.skin import ARM_L, ARM_R, HEAD, LEG_L, LEG_R, TORSO
from ..core.math3d import curve, frames, smoothstep, unit
from ..core.mesh import Mesh, cut, grid, merge, tube

SHEET = 20
MAIN, SLEEVE, INSIDE, TRIM, COLLAR, POCKET, DETAIL, METAL, SOLE = range(9)
ZONES = {"main": MAIN, "sleeve": SLEEVE, "inside": INSIDE, "trim": TRIM, "collar": COLLAR, "pocket": POCKET, "detail": DETAIL, "metal": METAL, "sole": SOLE}
PELVIS = 0.17
FAR = 9.0


@dataclass
class Piece:
    """One finished part of the figure with everything the painter needs."""

    name: str
    mesh: Mesh
    kind: str
    colors: dict = field(default_factory=dict)
    paint: list = field(default_factory=list)
    shine: float = 0.0
    detail: float = 1.0
    crease: float = 60.0
    look: dict = field(default_factory=dict)


class Dresser:
    def __init__(self, m: Measures, rig: Rig, skin: Mesh, seed: int = 1):
        self.m, self.rig, self.skin = m, rig, skin
        self.pieces: list[Piece] = []
        self.random = np.random.default_rng(seed)
        self.outer = np.zeros(len(skin.verts))
        self.covered = np.full(len(skin.verts), -FAR)
        self.hanging: list[np.ndarray] = []
        self.hood: dict | None = None
        self.grips: dict[str, str] = {}
        self.scalps: list[dict] = []
        self.notes: list[str] = []
        self.figure: dict = {}
        self.fine = True
        self.waist_y = float(m.torso_y(0.38))
        self.hair_top = 0.0
        self.u = m.unit
        self.thick = 0.0075 * m.unit * (0.7 + 0.3 * m.girth)
        self.direction = self._directions()
        self.neighbours = self._neighbours()

    # coordinates ---------------------------------------------------------------------------------------------------

    def _directions(self) -> np.ndarray:
        """Where cloth moves when it gets looser: away from the axis of the torso, arm or leg."""
        m, s = self.m, self.skin
        axial, arm, leg = s.attrs["axial"], s.attrs["arm"], s.attrs["leg"]
        normal, side = s.normals(), np.sign(s.verts[:, 0])
        side[side == 0] = 1
        flipped = s.verts * np.stack([side, np.ones_like(side), np.ones_like(side)], 1)

        radial = np.zeros_like(normal)
        torso = axial >= 0
        radial[torso] = (s.verts - self.axis_point(axial))[torso] * [1, 0, 1]
        on_arm = arm > 0
        radial[on_arm] = ((flipped - m.arm_center(arm)) * np.stack([side, np.ones_like(side), np.ones_like(side)], 1))[on_arm]
        on_leg = leg > 0
        offset = (flipped - m.leg_center(leg)) * [1, 0, 1]
        radial[on_leg] = (offset * np.stack([side, np.ones_like(side), np.ones_like(side)], 1))[on_leg]
        radial = unit(radial)

        natural = np.where(torso & ~on_arm, np.maximum(smoothstep(0.84, 0.97, axial), smoothstep(-0.14, -0.02, arm)), 0)
        natural = np.where(on_arm, smoothstep(0.16, 0.02, arm), natural)
        natural = np.where((axial > 1.0) | (leg > 1.0) | (arm > 1.03), 1, natural)
        natural = np.where((leg > -0.05) & (leg < 0.10), np.maximum(natural, 0.5), natural)
        return unit(radial * (1 - natural[:, None]) + normal * natural[:, None])

    def _neighbours(self):
        from scipy.sparse import coo_matrix
        e = self.skin.edges()
        n = len(self.skin.verts)
        links = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr()
        links = ((links + links.T) > 0).astype(float)
        return links.multiply(1 / np.maximum(np.asarray(links.sum(1)), 1)).tocsr()

    def axis_point(self, axial: np.ndarray) -> np.ndarray:
        axial = np.clip(axial, 0, 1)
        return np.stack([np.zeros_like(axial), self.m.torso_y(axial), self.m.torso_section(axial)["center"]], -1)

    def angle(self, verts: np.ndarray) -> np.ndarray:
        """0 in front, positive to the left of the figure."""
        center = np.interp(verts[:, 1], self.m.torso_y(np.linspace(0, 1, 20)), self.m.torso_section(np.linspace(0, 1, 20))["center"])
        return np.arctan2(verts[:, 0], verts[:, 2] - center)

    def height_of(self, length: float) -> float:
        """Simple length scale: -1 under the bust, 0 waist, 1 crotch, 2 knee, 3 ankle, 3.3 floor."""
        m = self.m
        knee = float(m.leg_center(np.array(0.51))[1])
        return float(np.interp(length, [-2, -1, 0, 1, 2, 3, 3.3], [m.torso_y(0.80), m.torso_y(0.65), m.torso_y(0.46), m.torso_y(-0.02), knee, m.ankle[1] * 1.15, 0.005]))

    # heights -------------------------------------------------------------------------------------------------------

    def smooth_heights(self, h: np.ndarray, rounds: int = 2) -> np.ndarray:
        for _ in range(rounds):
            h = h * 0.5 + self.neighbours @ h * 0.5
        return h

    def base_heights(self) -> np.ndarray:
        """The surface that is already worn, with soft edges so that a waistband below a shirt does not leave a step."""
        spread = self.outer.copy()
        for _ in range(2):
            spread = np.maximum(spread, self.smooth_heights(spread, 1))
        return np.maximum(self.outer, self.smooth_heights(spread, 2))

    def hang(self, base: np.ndarray, fit: float, flare: float, flare_from: float, waist: float = 0.0, hem_at: float | None = None, gather: float = 0.0) -> np.ndarray:
        """Let cloth fall from the chest. fit 0 clings to the body, 1 falls straight. Returns heights on the torso."""
        s, m = self.skin, self.m
        axial, theta = s.attrs["axial"], self.angle(s.verts)
        use = (axial > -0.02) & (axial < 1.0) & (s.attrs["arm"] <= 0)
        outside = s.verts + self.direction * base[:, None]
        center = self.axis_point(axial)
        radius = np.hypot(outside[:, 0], outside[:, 2] - center[:, 2])

        rows, columns = np.linspace(0, 1, 61), np.linspace(-np.pi, np.pi, 72, endpoint=False)
        where = np.concatenate([np.stack([theta[use] + turn, axial[use] * 4], 1) for turn in (-2 * np.pi, 0, 2 * np.pi)])
        values = np.tile(radius[use], 3)
        mesh_theta, mesh_axial = np.meshgrid(columns, rows * 4)
        r = LinearNDInterpolator(where, values)(mesh_theta, mesh_axial)
        r = np.where(np.isnan(r), NearestNDInterpolator(where, values)(mesh_theta, mesh_axial), r)

        bare = r
        bridge = gaussian_filter1d(maximum_filter1d(r, 9, axis=1, mode="wrap"), 3, axis=1, mode="wrap")
        r = np.maximum(r, r + (np.maximum(bridge * 0.985, r) - r) * (0.35 + 0.65 * fit) * smoothstep(0.98, 0.80, rows)[:, None])
        r = r + self.thick + fit * 0.016 * self.u * smoothstep(1.0, 0.75, rows)[:, None]

        step = m.torso / 60
        cling = np.interp(fit, [0, 0.35, 0.7, 1], [3.0, 0.55, 0.12, 0.0])
        for i in range(47, -1, -1):
            opening = flare * 0.55 if rows[i] < flare_from else 0
            r[i] = np.maximum(r[i] + (0 if fit else 0), r[i + 1] - cling * step + opening * step)
        if waist > 0:
            tight = np.exp(-((rows - 0.47) / 0.09) ** 2)[:, None] * waist
            r = r * (1 - tight) + (bare + self.thick) * tight
        if gather and hem_at is not None:
            above = (rows - hem_at) * m.torso / (0.10 * self.u)
            bulge = np.exp(-((above - 1.1) / 0.7) ** 2) * 0.35 - np.exp(-(np.maximum(above, 0) / 0.55) ** 2) * 0.75
            r = r + (bulge * gather * 0.030 * self.u)[:, None]

        around = np.r_[columns, np.pi]
        wanted = RegularGridInterpolator((rows, around), np.c_[r, r[:, 0]])(np.stack([np.clip(axial, 0, 1), np.clip(theta, -np.pi, np.pi)], 1))
        skin_radius = np.hypot(s.verts[:, 0], s.verts[:, 2] - center[:, 2])
        return np.maximum(np.nan_to_num(wanted - skin_radius), base + self.thick)

    # cutting and sewing --------------------------------------------------------------------------------------------

    def shell(self, heights: np.ndarray, floor: np.ndarray | None = None) -> Mesh:
        mesh = self.skin.copy()
        mesh.verts = mesh.verts + self.direction * heights[:, None]
        leg = mesh.attrs["leg"] > 0.0
        side = np.sign(self.skin.verts[:, 0])
        inner = leg & (mesh.verts[:, 0] * side < 0.003 * self.u)
        mesh.verts[inner, 0] = side[inner] * 0.003 * self.u
        mesh.attrs["height"] = heights.copy() if floor is None else self._soften(mesh, floor)
        mesh.face_attrs["zone"] = np.where(np.isin(mesh.face_attrs["region"], [ARM_L, ARM_R]), SLEEVE, MAIN)
        for name in ("hem", "neck", "sleeve", "front", "waist"):
            mesh.attrs[f"to_{name}"] = np.full(len(mesh.verts), FAR)
        return mesh

    def _soften(self, mesh: Mesh, floor: np.ndarray) -> np.ndarray:
        """Rounds sleeves and pulls folded armpits flat, but never below the layer that is already worn. Returns the new heights."""
        arm, skin_normals = self.skin.attrs["arm"], self.skin.face_normals()
        for step in range(6):
            amount = 0.55 * smoothstep(-0.02, 0.10, arm) * smoothstep(1.0, 0.9, arm) if step < 3 else np.zeros(len(arm))
            folded = np.einsum("ij,ij->i", mesh.face_normals(), skin_normals) < 0.0
            spots = np.zeros(len(arm))
            spots[mesh.faces[folded].ravel()] = 1
            spots = np.minimum(spots + self.neighbours @ spots, 1) * (arm > -0.2) * (arm < 0.3)
            amount = np.maximum(amount, spots * 0.6)[:, None]
            mesh.verts = mesh.verts * (1 - amount) + self.neighbours @ mesh.verts * amount
            height = np.einsum("ij,ij->i", mesh.verts - self.skin.verts, self.direction)
            mesh.verts = mesh.verts + self.direction * np.maximum(floor - height, 0)[:, None]
        return np.einsum("ij,ij->i", mesh.verts - self.skin.verts, self.direction)

    def trim(self, mesh: Mesh, name: str, distance: Callable[[Mesh], np.ndarray], snap: float = 0.3) -> Mesh:
        """Cut along a line given as signed distance in metres. The distance stays available for painting seams and borders."""
        mesh.attrs[f"to_{name}"] = distance(mesh)
        return cut(mesh, mesh.attrs[f"to_{name}"], snap)

    def remember(self, heights: np.ndarray, inside: np.ndarray) -> None:
        """Next clothes go over this one. inside is the distance to the nearest border in metres."""
        worn = inside > 0
        self.outer = np.where(worn, np.maximum(self.outer, heights), self.outer)
        self.covered = np.maximum(self.covered, inside)

    def hide_legs(self, to_y: float) -> None:
        """Legs under a closed skirt are removed, otherwise they come through the cloth when the figure walks."""
        s, m = self.skin, self.m
        above = s.verts[:, 1] - (to_y + 0.04 * m.crotch)
        self.covered = np.where((s.attrs["leg"] > 0) | (s.attrs["axial"] < 0.05), np.maximum(self.covered, above), self.covered)

    def extend(self, mesh: Mesh, to_y: float, flare: float, pleats: int = 0, pleat_depth: float = 0.0, narrow: float = 0.0, wave: float = 0.0) -> Mesh:
        """Continue the lower border downwards as one tube around both legs: long shirts, coats, dresses, skirts."""
        m = self.m
        loops = mesh.boundary_loops()
        loop = min(loops, key=lambda one: mesh.verts[one, 1].mean())
        start = mesh.verts[loop]
        theta = self.angle(start)
        center = np.array([0, 0, float(m.torso_section(np.array(0.1))["center"])])
        radius = np.hypot(start[:, 0], start[:, 2] - center[2])
        top = start[:, 1]
        length = top.mean() - to_y
        if length <= 0.002:
            return mesh

        steps = max(1, int(np.ceil(length / (0.085 * self.u))))
        cloud = self._cloud()
        current, previous = radius, loop
        for i in range(1, steps + 1):
            share = i / steps
            y = top * (1 - share) + to_y * share
            level = float(top.mean() - length * share)
            step = length / steps
            support = self._support(cloud, theta, level, center, step)
            current = np.maximum(current + (flare * 0.75 - narrow * 0.5) * step, support + self.thick * 1.4)
            r = current
            if pleats:
                r = r * (1 + pleat_depth * 0.16 * smoothstep(0, 0.35, share) * np.cos(theta * pleats))
            if wave:
                r = r * (1 + wave * 0.06 * share * np.sin(theta * 5 + 0.7))
            ring = np.stack([np.sin(theta) * r, y, center[2] + np.cos(theta) * r], 1)
            new = mesh.add_verts(ring, loop, axial=np.minimum((level - m.crotch) / m.torso, 0.15), w=self._leg_weights(ring))
            n = len(loop)
            faces = [[previous[(k + 1) % n], previous[k], new[k], new[(k + 1) % n]] for k in range(n)]
            mesh.add_faces(np.array(faces), region=TORSO, zone=MAIN)
            previous = new
        self.hanging.append(mesh.verts[-(steps * len(loop)):].copy())
        return mesh

    def _cloud(self) -> np.ndarray:
        s = self.skin
        legs = (s.attrs["axial"] < 0.35) & (s.attrs["arm"] <= 0)
        outside = (s.verts + self.direction * self.outer[:, None])[legs]
        return np.concatenate([outside, *self.hanging])

    def _support(self, cloud, theta, y, center, reach) -> np.ndarray:
        near = cloud[np.abs(cloud[:, 1] - y) < max(reach, 0.04 * self.u)]
        if not len(near):
            return np.zeros(len(theta))
        flat = near[:, [0, 2]] - center[[0, 2]]
        directions = np.stack([np.sin(theta), np.cos(theta)], 0)
        return np.maximum((flat @ directions).max(0), 0) * 0.99

    def _leg_weights(self, points: np.ndarray) -> np.ndarray:
        """Skirts follow both legs a little, more towards the bottom."""
        m, names = self.m, self.rig.names
        w = np.zeros((len(points), len(names)))
        knee = float(m.leg_center(np.array(0.51))[1])
        depth = np.clip((m.crotch + 0.12 * m.torso - points[:, 1]) / (m.crotch - knee), 0, 2)
        left = smoothstep(-0.07 * self.u, 0.07 * self.u, points[:, 0])
        upper = smoothstep(0, 0.65, depth)
        lower = upper * 0.7 * smoothstep(0.9, 1.8, depth)
        w[:, names.index("Hips")] = 1 - upper
        for name, share in (("Left", left), ("Right", 1 - left)):
            w[:, names.index(f"{name}UpperLeg")] = (upper - lower) * share
            w[:, names.index(f"{name}LowerLeg")] = lower * share
        return w

    def finish(self, mesh: Mesh, thickness: float | None = None, depth: float | None = None, only_top: bool = False) -> Mesh:
        """Give all borders a visible edge and a strip on the inside, like real cloth."""
        thickness = thickness or self.thick * 1.5
        depth = depth or 0.030 * self.u
        normal = mesh.normals()
        loops = mesh.boundary_loops()
        if only_top:
            loops = [max(loops, key=lambda one: mesh.verts[one, 1].mean())]
        edges = mesh.edges()
        for loop in loops:
            closed = len(loop)
            position = mesh.verts[loop]
            along = unit(np.roll(position, -1, 0) - np.roll(position, 1, 0))
            n = normal[loop]
            inward = np.cross(n, along)
            inward = unit(inward)
            middle = np.zeros_like(position)
            mask = np.isin(edges[:, 0], loop)
            order = {int(v): i for i, v in enumerate(loop)}
            count = np.zeros(closed)
            for a, b, _ in edges[mask]:
                i = order[int(a)]
                middle[i] += mesh.verts[b] - mesh.verts[a]
                count[i] += 1
            sign = np.sign(np.einsum("ij,ij->i", inward, middle).sum()) or 1
            inward = inward * sign

            first = mesh.add_verts(position, loop)
            rim = mesh.add_verts(position - n * thickness, loop)
            inner = mesh.add_verts(position - n * thickness * 1.15 + inward * depth, loop)
            k, nxt = np.arange(closed), (np.arange(closed) + 1) % closed
            mesh.add_faces(np.stack([first[nxt], first[k], rim[k], rim[nxt]], 1), region=SHEET, zone=INSIDE)
            mesh.add_faces(np.stack([rim[nxt], rim[k], inner[k], inner[nxt]], 1), region=SHEET, zone=INSIDE)
        return mesh

    def add_bone(self, name: str, parent: str, head, tail) -> None:
        """Extra bones for hair, tails and other things that may swing."""
        self.rig.add(name, parent, head, tail)
        for mesh in [self.skin] + [p.mesh for p in self.pieces]:
            w = mesh.attrs["w"]
            mesh.attrs["w"] = np.concatenate([w, np.zeros((len(w), 1))], 1)

    # touching the surface ------------------------------------------------------------------------------------------

    def project(self, origins: np.ndarray, directions: np.ndarray, parts: str = "body", limit: float | None = None) -> dict:
        """First worn surface that a ray hits. parts: body without arms and head, all, head, or arms."""
        surfaces = [self.skin] + [p.mesh for p in self.pieces if p.kind in ("cloth", "shoe")]
        origins, directions = np.asarray(origins, float), unit(directions)
        best = np.full(len(origins), np.inf)
        weights = np.zeros((len(origins), len(self.rig.bones)))
        normals = np.zeros((len(origins), 3))

        for mesh in surfaces:
            tris, source = mesh.triangles()
            axial, arm = mesh.attrs["axial"][tris].mean(1), mesh.attrs["arm"][tris].mean(1)
            keep = {"body": (arm <= 0.05) & (axial < 1.1), "all": np.ones(len(tris), bool), "head": axial > 1.05, "arms": arm > -0.05, "legs": axial < 0.1}[parts]
            tris = tris[keep]
            if not len(tris):
                continue
            distance, hit, bary = intersect(origins, directions, mesh.verts, tris)
            closer = distance < best
            best = np.where(closer, distance, best)
            corner = tris[hit]
            weights = np.where(closer[:, None], np.einsum("rk,rkb->rb", bary, mesh.attrs["w"][corner]), weights)
            normals = np.where(closer[:, None], np.einsum("rk,rkb->rb", bary, mesh.normals()[corner]), normals)

        ok = np.isfinite(best)
        if limit is not None:
            ok &= best < limit
        points = origins + directions * np.where(ok, best, 0)[:, None]
        if not ok.all() and ok.any():
            from scipy.spatial import cKDTree
            near = cKDTree(points[ok] if len(points[ok]) else points).query(points[~ok])[1]
            weights[~ok], normals[~ok] = weights[ok][near], normals[ok][near]
        return {"points": points, "normals": unit(normals), "weights": weights, "hit": ok}

    def around(self, y: np.ndarray | float, theta: np.ndarray, parts: str = "body") -> dict:
        """Surface of the torso (or skirt) at a height and angle."""
        theta = np.asarray(theta, float)
        y = np.broadcast_to(y, theta.shape).astype(float)
        center = float(self.m.torso_section(np.array(0.4))["center"])
        out = np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], 1)
        middle = np.stack([np.zeros_like(theta), y, np.full_like(theta, center)], 1)
        return self.project(middle + out * self.u, -out, parts)

    def ribbon(self, path: np.ndarray, normals: np.ndarray, weights: np.ndarray, width: float, thickness: float, closed: bool = False, zone: int = MAIN, taper: np.ndarray | None = None) -> Mesh:
        """A flat band along a path on the surface, with rounded edges."""
        count = len(path)
        tangent = np.roll(path, -1, 0) - np.roll(path, 1, 0) if closed else np.gradient(path, axis=0)
        side = unit(np.cross(unit(tangent), normals))
        wide = (np.ones(count) if taper is None else taper)[:, None] * width / 2
        profile = [(-1.0, -0.4), (-1.0, 0.55), (-0.72, 1.0), (0.72, 1.0), (1.0, 0.55), (1.0, -0.4)]
        rings = np.stack([path + side * wide * a + normals * thickness * b for a, b in profile], 1)
        mesh = grid(rings, closed=False)
        if closed:
            size, last = len(profile), (count - 1) * len(profile)
            mesh.add_faces(np.array([[last + k, last + k + 1, k + 1, k] for k in range(size - 1)]))
        else:
            size, last = len(profile), (count - 1) * len(profile)
            for base, turned in ((0, True), (last, False)):
                caps = [[base, base + 1, base + 4, base + 5], [base + 1, base + 2, base + 3, base + 4]]
                mesh.add_faces(np.array([c[::-1] if turned else c for c in caps]))
        from ..core.mesh import flip
        mesh.attrs["w"] = np.repeat(weights, len(profile), 0)
        return self.sheet(_outward(mesh, normals.repeat(len(profile), 0)), zone)

    @staticmethod
    def sheet_attrs(mesh: Mesh) -> Mesh:
        """The skin needs a zone like cloth, everything on it is main."""
        mesh.face_attrs.setdefault("zone", np.full(len(mesh.faces), MAIN))
        return mesh

    def sheet(self, mesh: Mesh, zone: int = MAIN, bone: str | None = None) -> Mesh:
        """Prepare a free mesh (not cut from the skin) so that it can be joined with cloth."""
        n = len(mesh.verts)
        mesh.face_attrs["region"] = np.full(len(mesh.faces), SHEET)
        mesh.face_attrs.setdefault("zone", np.full(len(mesh.faces), zone))
        for name, value in (("axial", 0.5), ("arm", -1.0), ("leg", -1.0), ("height", 0.0)):
            mesh.attrs.setdefault(name, np.full(n, value))
        for name in ("hem", "neck", "sleeve", "front", "waist"):
            mesh.attrs.setdefault(f"to_{name}", np.full(n, FAR))
        mesh.attrs.setdefault("digits", np.zeros((n, 4)))
        mesh.attrs.setdefault("along", np.zeros(n))
        if bone:
            w = np.zeros((n, len(self.rig.bones)))
            w[:, self.rig.index(bone)] = 1
            mesh.attrs["w"] = w
        return mesh

    def patch(self, outline: Callable, width: float, height: float, center: tuple, direction: np.ndarray, thickness: float, zone: int = POCKET, rows: int = 4, columns: int = 5, parts: str = "body") -> Mesh:
        """A flat piece of cloth on the surface: pockets, bibs, badges. outline(u, v) bends the unit square, both from -1 to 1."""
        direction = unit(np.asarray(direction, float))
        right = unit(np.cross([0, 1, 0], direction))
        up = np.cross(direction, right)
        v, u = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, columns), indexing="ij")
        x, y = outline(u, v)
        points = np.asarray(center, float) + np.multiply.outer(x.ravel() * width / 2, right) + np.multiply.outer(y.ravel() * height / 2, up)
        hit = self.project(points + direction * self.u, -direction, parts) if direction.ndim == 1 else None
        n = unit(hit["normals"] * 0.4 + direction * 0.6)
        top = (hit["points"] + n * thickness).reshape(rows, columns, 3)
        sheet = grid(top)
        sheet.attrs["w"] = hit["weights"]
        edge = np.ones((rows, columns), bool)
        edge[1:-1, 1:-1] = False
        sheet = _outward(sheet, n)
        for loop in sheet.boundary_loops():
            rim = sheet.add_verts(sheet.verts[loop] - n[loop] * thickness * 1.6, loop)
            top_copy = sheet.add_verts(sheet.verts[loop], loop)
            k, nxt = np.arange(len(loop)), (np.arange(len(loop)) + 1) % len(loop)
            sheet.add_faces(np.stack([top_copy[nxt], top_copy[k], rim[k], rim[nxt]], 1))
        return self.sheet(sheet, zone)

    def knob(self, center: np.ndarray, normal: np.ndarray, weights: np.ndarray, radius: float, thickness: float, zone: int = DETAIL, sides: int = 8) -> Mesh:
        """A button, eyelet or snap."""
        x = unit(np.cross(normal, [0.0, 1.0, 0.1]))
        y = np.cross(normal, x)
        a = np.arange(sides) * 2 * np.pi / sides
        circle = lambda r, h: center + np.outer(np.cos(a), x) * r + np.outer(np.sin(a), y) * r + normal * h
        mesh = tube([circle(radius, -thickness * 0.3), circle(radius, thickness * 0.7), circle(radius * 0.8, thickness)], end="cap")
        mesh.attrs["w"] = np.tile(weights, (len(mesh.verts), 1))
        return self.sheet(mesh, zone)


def _outward(mesh: Mesh, normals: np.ndarray) -> Mesh:
    from ..core.mesh import flip
    fn = mesh.face_normals()
    centers = normals[mesh.faces[:, 0]]
    return mesh if np.einsum("ij,ij->i", fn, centers).sum() > 0 else flip(mesh)


def intersect(origins: np.ndarray, directions: np.ndarray, verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest hit of every ray: distance, triangle, barycentric position."""
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    e1, e2 = b - a, c - a
    distance, hit, bary = np.full(len(origins), np.inf), np.zeros(len(origins), int), np.zeros((len(origins), 3))
    for start in range(0, len(origins), 64):
        o, d = origins[start:start + 64, None], directions[start:start + 64, None] if directions.ndim == 2 else np.broadcast_to(directions, (len(origins[start:start + 64]), 1, 3))
        p = np.cross(d, e2[None])
        det = np.einsum("rti,ti->rt", p, e1)
        inv = np.where(np.abs(det) > 1e-14, 1 / np.where(det == 0, 1, det), 0)
        s = o - a[None]
        u = np.einsum("rti,rti->rt", s, p) * inv
        q = np.cross(s, e1[None])
        v = np.einsum("rti,rti->rt", np.broadcast_to(d, q.shape), q) * inv
        t = np.einsum("rti,ti->rt", q, e2) * inv
        good = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 1e-6) & (inv != 0)
        t = np.where(good, t, np.inf)
        k = t.argmin(1)
        r = np.arange(len(k))
        distance[start:start + 64], hit[start:start + 64] = t[r, k], k
        bary[start:start + 64] = np.stack([1 - u[r, k] - v[r, k], u[r, k], v[r, k]], 1)
    return distance, hit, bary


def join(*meshes: Mesh) -> Mesh:
    return merge([m for m in meshes if m is not None and len(m.faces)])
