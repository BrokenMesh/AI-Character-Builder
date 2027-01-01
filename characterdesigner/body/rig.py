"""Skeleton with the bone names of Godot's humanoid profile, automatic weights and posing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.math3d import euler, smoothstep, unit
from ..core.mesh import Mesh
from .measures import Measures

FINGERS = ["Thumb", "Index", "Middle", "Ring"]


@dataclass
class Bone:
    name: str
    parent: str | None
    head: np.ndarray
    tail: np.ndarray


@dataclass
class Rig:
    bones: list[Bone] = field(default_factory=list)

    def add(self, name: str, parent: str | None, head, tail) -> None:
        self.bones.append(Bone(name, parent, np.asarray(head, float), np.asarray(tail, float)))

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def names(self) -> list[str]:
        return [b.name for b in self.bones]

    def parents(self) -> np.ndarray:
        names = self.names
        return np.array([names.index(b.parent) if b.parent else -1 for b in self.bones])

    def rest(self) -> np.ndarray:
        """Global rest matrices. The Y axis of a bone points to its end."""
        result = np.tile(np.eye(4), (len(self.bones), 1, 1))
        for i, bone in enumerate(self.bones):
            y = unit(bone.tail - bone.head)
            hint = np.array([0, 0, 1.0]) if abs(y[2]) < 0.8 else np.array([0, 1.0, 0])
            x = unit(np.cross(y, hint))
            result[i, :3, 0], result[i, :3, 1], result[i, :3, 2], result[i, :3, 3] = x, y, np.cross(x, y), bone.head
        return result

    def pose(self, turns: dict[str, tuple], move: np.ndarray | None = None) -> np.ndarray:
        """Global matrices for a pose. turns: bone name to degrees around the world axes x, y, z as seen in the rest pose."""
        rest, parents = self.rest(), self.parents()
        result = rest.copy()
        spin = np.tile(np.eye(3), (len(self.bones), 1, 1))
        for i, bone in enumerate(self.bones):
            p = parents[i]
            local = euler(*turns[bone.name]) if bone.name in turns else np.eye(3)
            if p < 0:
                spin[i] = local
                result[i, :3, 3] = bone.head + (move if move is not None else 0)
            else:
                spin[i] = spin[p] @ local
                result[i, :3, 3] = result[p, :3, 3] + spin[p] @ (bone.head - self.bones[p].head)
            result[i, :3, :3] = spin[i] @ rest[i, :3, :3]
        return result

    def skin_matrices(self, pose: np.ndarray) -> np.ndarray:
        return pose @ np.linalg.inv(self.rest())


def deform(verts: np.ndarray, normals: np.ndarray, weights: np.ndarray, matrices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    blended = np.einsum("vb,bij->vij", weights, matrices)
    moved = np.einsum("vij,vj->vi", blended[:, :3, :3], verts) + blended[:, :3, 3]
    return moved, unit(np.einsum("vij,vj->vi", blended[:, :3, :3], normals))


def build_rig(m: Measures) -> Rig:
    rig = Rig()
    at = lambda t: np.array([0, m.torso_y(t), float(m.torso_section(np.array(t))["center"])])
    rig.add("Hips", None, at(0.12), at(0.30))
    rig.add("Spine", "Hips", at(0.30), at(0.50))
    rig.add("Chest", "Spine", at(0.50), at(0.70))
    rig.add("UpperChest", "Chest", at(0.70), at(0.98))
    neck, head = at(1.0), np.array([0, m.head_y(0.06), at(1.0)[2] * 0.5])
    rig.add("Neck", "UpperChest", neck, head)
    rig.add("Head", "Neck", head, [0, m.height, head[2]])

    for name, side in (("Left", 1), ("Right", -1)):
        s = np.array([side, 1, 1])
        shoulder, elbow, wrist = m.shoulder, m.arm_center(0.5), m.arm_center(1.0)
        rig.add(f"{name}Shoulder", "UpperChest", np.array([0.022 * m.unit, m.torso_y(0.93), at(0.93)[2]]) * s, shoulder * s)
        rig.add(f"{name}UpperArm", f"{name}Shoulder", shoulder * s, elbow * s)
        rig.add(f"{name}LowerArm", f"{name}UpperArm", elbow * s, wrist * s)
        axis, front = m.arm_direction, np.array([0, 0, 1.0])
        rig.add(f"{name}Hand", f"{name}LowerArm", wrist * s, (wrist + axis * m.hand * 0.6) * s)
        thumb = wrist + axis * m.hand * 0.28 + front * m.hand * 0.40
        rig.add(f"{name}ThumbProximal", f"{name}Hand", thumb * s, (thumb + unit(front * 0.8 + axis * 0.62) * m.hand * 0.45) * s)
        if m.body["hands"] == "fingers":
            for finger, across in (("Index", 0.68), ("Middle", 0.0), ("Ring", -0.68)):
                base = wrist + axis * m.hand * 0.64 + front * across * m.hand * 0.44
                half = base + axis * m.hand * 0.22
                rig.add(f"{name}{finger}Proximal", f"{name}Hand", base * s, half * s)
                rig.add(f"{name}{finger}Intermediate", f"{name}{finger}Proximal", half * s, (half + axis * m.hand * 0.22) * s)
        else:
            base = wrist + axis * m.hand * 0.64
            rig.add(f"{name}MiddleProximal", f"{name}Hand", base * s, (base + axis * m.hand * 0.42) * s)

        hip, knee, ankle = m.hip, m.leg_center(0.51), m.ankle
        rig.add(f"{name}UpperLeg", "Hips", hip * s, knee * s)
        rig.add(f"{name}LowerLeg", f"{name}UpperLeg", knee * s, ankle * s)
        ball = np.array([ankle[0], ankle[1] * 0.35, ankle[2] + m.foot * 0.40])
        rig.add(f"{name}Foot", f"{name}LowerLeg", ankle * s, ball * s)
        rig.add(f"{name}Toes", f"{name}Foot", ball * s, (ball + [0, 0, m.foot * 0.3]) * s)
    return rig


def skin_weights(m: Measures, rig: Rig, mesh: Mesh) -> np.ndarray:
    """Weights from the position on the body (axial, arm, leg), so they are smooth and always symmetric."""
    names = rig.names
    w = np.zeros((len(mesh.verts), len(names)))
    axial, arm, leg, x = mesh.attrs["axial"], mesh.attrs["arm"], mesh.attrs["leg"], mesh.verts[:, 0]

    spine = [("Hips", None), ("Spine", 0.30), ("Chest", 0.50), ("UpperChest", 0.70), ("Neck", 1.02), ("Head", 1.17)]
    reach = [smoothstep(at - soft, at + soft, axial) if at else np.ones(len(axial)) for (_, at), soft in zip(spine, [0, 0.12, 0.12, 0.12, 0.05, 0.06])]
    for i, (name, _) in enumerate(spine):
        w[:, names.index(name)] = reach[i] - (reach[i + 1] if i + 1 < len(spine) else 0)

    for name, side in (("Left", 1), ("Right", -1)):
        here = x * side > 0

        def blend(bone: str, amount: np.ndarray) -> None:
            nonlocal w
            amount = np.where(here, amount, 0)[:, None]
            w *= 1 - amount
            w[:, names.index(f"{name}{bone}")] += amount[:, 0]

        on_body = axial > 0.45
        blend("Shoulder", np.where(on_body & (axial < 1.0), 0.65 * smoothstep(-0.22, -0.02, arm), 0))
        blend("UpperArm", np.where(on_body, smoothstep(-0.09, 0.13, arm), 0))
        blend("LowerArm", smoothstep(0.42, 0.58, arm))
        blend("Hand", smoothstep(0.94, 1.04, arm))

        if "digits" in mesh.attrs:
            digits = mesh.attrs["digits"]
            reached = mesh.attrs["arm"]
            blend("ThumbProximal", digits[:, 0])
            if m.body["hands"] == "fingers":
                for i, finger in enumerate(["Index", "Middle", "Ring"]):
                    blend(f"{finger}Proximal", digits[:, i + 1])
                    blend(f"{finger}Intermediate", digits[:, i + 1] * smoothstep(1.36, 1.44, reached))
            else:
                blend("MiddleProximal", digits[:, 2])

        soft = 0.012 * m.unit
        share = smoothstep(-soft, soft, x * side)
        amount = np.where(axial < 0.25, smoothstep(-0.10, 0.17, leg) * np.where(leg > 0.02, here * 1.0, share), 0)
        w *= 1 - amount[:, None]
        w[:, names.index(f"{name}UpperLeg")] += amount
        blend("LowerLeg", smoothstep(0.44, 0.58, leg))
        blend("Foot", smoothstep(0.94, 1.02, leg))
        ball = m.ankle[2] + m.foot * 0.40
        blend("Toes", np.where(leg > 0.97, smoothstep(ball - 0.02 * m.unit, ball + 0.02 * m.unit, mesh.verts[:, 2]), 0))
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


# poses and movements ---------------------------------------------------------------------------------------------------


def _hanging(m: Measures) -> float:
    """Arms of a round figure hang further away from the body."""
    return max(74 - 11 * m.body["belly"] - 16 * max(m.body["weight"] - 1, 0) - 4 * m.body["muscle"], 46)


def _arms_down(m: Measures, angle: float) -> float:
    """Turn around z that brings the left arm from the rest pose to an angle below horizontal."""
    return -(angle - m.body["arm_angle"])


def grip(hand: str) -> dict:
    """A closed hand."""
    side, z = ("Left", -1) if hand == "left" else ("Right", 1)
    turns = {f"{side}{f}{p}": (0, 0, z * a) for f in ("Index", "Middle", "Ring") for p, a in (("Proximal", 68), ("Intermediate", 82))}
    return {**turns, f"{side}ThumbProximal": (0, z * -38, z * 40)}


def hold(m: Measures, hand: str) -> dict:
    """The forearm points forward, a stick stands upright in the fist."""
    side, sign = ("Left", 1) if hand == "left" else ("Right", -1)
    return {f"{side}UpperArm": (-18, 0, sign * _arms_down(m, 60)), f"{side}LowerArm": (-72, 0, 0), **grip(hand)}


POSES = ["relaxed", "confident", "wave", "walk", "sneak", "hold", "sit", "t", "rest"]


STANCE = {"LeftUpperLeg": (0, 0, 5), "RightUpperLeg": (0, 0, -5), "LeftFoot": (0, 0, -5), "RightFoot": (0, 0, 5)}


def poses(m: Measures) -> dict[str, dict]:
    down = _arms_down(m, _hanging(m))
    relaxed = {"LeftUpperArm": (0, 0, down), "RightUpperArm": (0, 0, -down), "LeftLowerArm": (-14, 0, -3), "RightLowerArm": (-14, 0, 3), **STANCE}
    t = _arms_down(m, 0)
    return {
        "rest": {},
        "t": {"LeftUpperArm": (0, 0, t), "RightUpperArm": (0, 0, -t)},
        "relaxed": relaxed,
        "confident": {**relaxed, "LeftUpperArm": (14, 0, _arms_down(m, 42)), "LeftLowerArm": (-24, 0, -78), "RightUpperArm": (14, 0, -_arms_down(m, 42)), "RightLowerArm": (-24, 0, 78), "Head": (-4, 8, 0)},
        "wave": {**relaxed, "RightUpperArm": (0, 0, -_arms_down(m, -10)), "RightLowerArm": (-10, 0, -85), "Head": (0, -6, -6)},
        "walk": {"LeftUpperArm": (38, 0, down), "RightUpperArm": (-38, 0, -down), "LeftLowerArm": (-10, 0, 0), "RightLowerArm": (-45, 0, 0), "LeftUpperLeg": (-32, 0, 0), "LeftLowerLeg": (10, 0, 0),
                 "RightUpperLeg": (26, 0, 0), "RightLowerLeg": (28, 0, 0), "Chest": (0, 8, 0), "LeftFoot": (12, 0, 0), "RightFoot": (12, 0, 0)},
        "sneak": {"Hips": (18, 0, 0), "Spine": (10, 0, 0), "Head": (-24, 0, 0), "LeftUpperArm": (-40, 0, down), "RightUpperArm": (-40, 0, -down), "LeftLowerArm": (-80, 0, 0), "RightLowerArm": (-80, 0, 0),
                  "LeftUpperLeg": (-75, 0, 0), "LeftLowerLeg": (70, 0, 0), "RightUpperLeg": (-15, 0, 0), "RightLowerLeg": (60, 0, 0), "RightFoot": (-10, 0, 0), "LeftFoot": (-8, 0, 0)},
        "hold": {**relaxed, **hold(m, "right")},
        "sit": {**relaxed, "LeftFoot": (0, 0, 0), "RightFoot": (0, 0, 0), "LeftUpperLeg": (-88, 0, 4), "RightUpperLeg": (-88, 0, -4), "LeftLowerLeg": (88, 0, 0), "RightLowerLeg": (88, 0, 0), "LeftUpperArm": (-22, 0, down), "RightUpperArm": (-22, 0, -down), "LeftLowerArm": (-50, 0, -28), "RightLowerArm": (-50, 0, 28)},
    }


def animations(m: Measures) -> dict[str, dict]:
    """Loops as {name: {length, frames: [(time, turns, move)]}}."""
    down, wave = _arms_down(m, _hanging(m)), 2 * np.pi
    result = {}

    def loop(name: str, length: float, frame, steps: int = 16) -> None:
        result[name] = {"length": length, "frames": [(length * i / steps, *frame(i / steps * wave)) for i in range(steps + 1)]}

    def idle(p):
        breath = np.sin(p)
        turns = {"Chest": (-1.2 * breath, 0, 0), "Head": (1.4 * breath, 2.5 * np.sin(p + 1), 0), "LeftUpperArm": (2, 0, down + 1.6 * breath), "RightUpperArm": (2, 0, -down - 1.6 * breath),
                 "LeftLowerArm": (-14 - breath, 0, -3), "RightLowerArm": (-14 - breath, 0, 3), **STANCE}
        return turns, np.array([0, 0.0012 * m.height * breath, 0])

    def stride(swing, knee, arm, elbow, bounce, lean):
        def frame(p):
            s, c = np.sin(p), np.cos(p)
            lift_l, lift_r = max(c, 0), max(-c, 0)
            turns = {"Hips": (lean, 5 * s, 0), "Chest": (0, -9 * s, 0), "Head": (-lean, 4 * s, 0),
                     "LeftUpperLeg": (-swing * s, 0, 0), "RightUpperLeg": (swing * s, 0, 0), "LeftLowerLeg": (6 + knee * lift_l, 0, 0), "RightLowerLeg": (6 + knee * lift_r, 0, 0),
                     "LeftFoot": (6 * s, 0, 0), "RightFoot": (-6 * s, 0, 0),
                     "LeftUpperArm": (arm * s, 0, down), "RightUpperArm": (-arm * s, 0, -down), "LeftLowerArm": (-elbow - 8 * max(-s, 0), 0, 0), "RightLowerArm": (-elbow - 8 * max(s, 0), 0, 0)}
            return turns, np.array([0, bounce * m.height * (np.cos(2 * p) - 1) / 2, 0])
        return frame

    def greet(p):
        turns = dict(poses(m)["wave"])
        turns["RightLowerArm"] = (-10, 0, -85 + 22 * np.sin(2 * p))
        turns["Chest"] = (-1.2 * np.sin(p), 0, 0)
        return turns, np.zeros(3)

    loop("idle", 2.6, idle)
    loop("walk", 1.0, stride(30, 48, 28, 16, 0.014, 3))
    loop("run", 0.62, stride(48, 85, 48, 75, 0.028, 11))
    loop("wave", 2.0, greet, 24)
    return result
