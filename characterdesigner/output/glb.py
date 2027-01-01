"""Writes GLB files for Godot, Unity, Unreal, Blender and the browser: mesh, one texture, skeleton, weights, animations."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from ..body.rig import POSES, animations
from ..core.math3d import quaternion, unit
from ..model import Model

FLOAT, SHORT, UINT = 5126, 5123, 5125
STILLS = [name for name in POSES if name not in ("walk", "wave", "rest", "t")]


class Buffer:
    def __init__(self):
        self.data, self.views, self.accessors = bytearray(), [], []

    def view(self, raw: bytes, target: int | None = None) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        self.views.append({**view, "target": target} if target else view)
        self.data += raw
        return len(self.views) - 1

    def add(self, array: np.ndarray, kind: str, component: int, target: int | None = None, bounds: bool = False) -> int:
        array = np.ascontiguousarray(array.astype({FLOAT: "<f4", SHORT: "<u2", UINT: "<u4"}[component]))
        accessor = {"bufferView": self.view(array.tobytes(), target), "componentType": component, "count": len(array), "type": kind}
        if bounds:
            flat = array.reshape(len(array), -1)
            accessor |= {"min": flat.min(0).tolist(), "max": flat.max(0).tolist()}
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def write_glb(model: Model, path: str | Path | None = None, split: bool = False, moves: bool = True) -> bytes:
    """split keeps body, hair and every garment as separate meshes, so a game can show and hide them."""
    b, rig = Buffer(), model.rig
    names, parents, rest = rig.names, rig.parents(), rig.rest()
    root = len(names)

    def local(world: np.ndarray, i: int) -> np.ndarray:
        return world[i] if parents[i] < 0 else np.linalg.inv(world[parents[i]]) @ world[i]

    nodes = []
    for i, name in enumerate(names):
        matrix = local(rest, i)
        node = {"name": name, "translation": matrix[:3, 3].tolist(), "rotation": quaternion(matrix[:3, :3]).tolist()}
        children = [k for k in range(len(names)) if parents[k] == i]
        nodes.append({**node, "children": children} if children else node)

    texture = io.BytesIO()
    model.texture.save(texture, "PNG", optimize=False, compress_level=6)
    materials, slots = [], {}

    def material(shine: float) -> int:
        key = round(shine, 1)
        if key not in slots:
            slots[key] = len(materials)
            materials.append({"name": "Character" if not key else f"Character_shiny_{key:g}", "doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 0.92 - 0.62 * key}})
        return slots[key]

    groups: dict = {}
    for s in model.surfaces:
        groups.setdefault((s.piece.name if split else "Character", material(s.piece.shine)), []).append(s)
    by_name: dict = {}
    for (name, slot), surfaces in groups.items():
        by_name.setdefault(name, []).append(_primitive(b, surfaces, slot))

    meshes, mesh_nodes = [], []
    for name, primitives in by_name.items():
        meshes.append({"name": name, "primitives": primitives})
        nodes_index = root + 1 + len(mesh_nodes)
        mesh_nodes.append({"name": name, "mesh": len(meshes) - 1, "skin": 0})
        assert nodes_index == root + len(mesh_nodes)
    nodes.append({"name": "Armature", "children": [i for i in range(len(names)) if parents[i] < 0] + [root + 1 + k for k in range(len(mesh_nodes))]})
    nodes += mesh_nodes

    inverse = np.linalg.inv(rest).transpose(0, 2, 1).reshape(len(names), 16)
    skin = {"name": "Skeleton", "joints": list(range(len(names))), "inverseBindMatrices": b.add(inverse, "MAT4", FLOAT), "skeleton": 0}

    clips = []
    if moves:
        for name, clip in animations(model.measures).items():
            clips.append((name, [(t, model.in_motion(name, turns), move) for t, turns, move in clip["frames"]]))
        clips += [(name, [(0.0, model.turns(name), np.zeros(3)), (1.0, model.turns(name), np.zeros(3))]) for name in STILLS]
        clips.append(("pose", [(t, model.turns(model.character.pose), np.zeros(3)) for t in (0.0, 1.0)]))
    actions = [_animation(b, rig, name, frames, local) for name, frames in clips]

    image = b.view(texture.getvalue())
    document = {
        "asset": {"version": "2.0", "generator": "characterdesigner"}, "scene": 0, "scenes": [{"nodes": [root]}],
        "nodes": nodes, "meshes": meshes, "skins": [skin], "materials": materials,
        "textures": [{"source": 0, "sampler": 0}], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": image, "mimeType": "image/png", "name": "Character"}],
        "accessors": b.accessors, "bufferViews": b.views, "buffers": [{"byteLength": len(b.data) + (-len(b.data) % 4)}],
    }
    if actions:
        document["animations"] = actions
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary = bytes(b.data) + b"\0" * (-len(b.data) % 4)
    raw = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(binary)) + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(binary), 0x004E4942) + binary
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(raw)
    return raw


def _primitive(b: Buffer, surfaces: list, slot: int) -> dict:
    verts = np.concatenate([s.verts for s in surfaces])
    normals = unit(np.concatenate([s.normals for s in surfaces]))
    uv = np.concatenate([s.uv for s in surfaces])
    weights = np.concatenate([s.weights for s in surfaces])
    tris = np.arange(len(verts))

    key = np.round(np.c_[verts * 20000, normals * 200, uv * 16000]).astype(np.int64)
    _, first, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
    verts, normals, uv, weights, tris = verts[first], normals[first], uv[first], weights[first], index.ravel()[tris]

    joints = np.argsort(-weights, axis=1)[:, :4]
    strength = np.take_along_axis(weights, joints, 1)
    strength = strength / np.maximum(strength.sum(1, keepdims=True), 1e-9)
    joints = np.where(strength > 0, joints, 0)
    attributes = {
        "POSITION": b.add(verts, "VEC3", FLOAT, 34962, True), "NORMAL": b.add(normals, "VEC3", FLOAT, 34962), "TEXCOORD_0": b.add(uv, "VEC2", FLOAT, 34962),
        "JOINTS_0": b.add(joints, "VEC4", SHORT, 34962), "WEIGHTS_0": b.add(strength, "VEC4", FLOAT, 34962),
    }
    return {"attributes": attributes, "indices": b.add(tris, "SCALAR", UINT, 34963), "material": slot}


def _animation(b: Buffer, rig, name: str, frames: list, local) -> dict:
    times = b.add(np.array([f[0] for f in frames]), "SCALAR", FLOAT, bounds=True)
    worlds = [rig.pose(turns, move) for _, turns, move in frames]
    samplers, channels = [], []

    def channel(node: int, path: str, values: np.ndarray, kind: str) -> None:
        samplers.append({"input": times, "output": b.add(values, kind, FLOAT), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})

    for i, bone in enumerate(rig.bones):
        steps = np.array([quaternion(local(world, i)[:3, :3]) for world in worlds])
        for k in range(1, len(steps)):
            if steps[k] @ steps[k - 1] < 0:
                steps[k] *= -1
        channel(i, "rotation", steps, "VEC4")
        if bone.parent is None:
            channel(i, "translation", np.array([local(world, i)[:3, 3] for world in worlds]), "VEC3")
    return {"name": name, "samplers": samplers, "channels": channels}
