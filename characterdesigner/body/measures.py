"""Turns the simple body settings into joints and cross sections in metres. Y is up, the figure looks to +Z, its left is +X."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.math3d import interpolate, spow, unit

TORSO_ROWS = np.array([0.0, 0.17, 0.33, 0.48, 0.65, 0.80, 0.93, 1.0])
ARM_ROWS = np.array([0.10, 0.24, 0.40, 0.50, 0.60, 0.78, 0.97])
LEG_ROWS = np.array([0.12, 0.28, 0.43, 0.51, 0.59, 0.74, 0.92])
HEAD_ROWS = np.array([0.0, 0.10, 0.24, 0.38, 0.51, 0.64, 0.78, 0.91, 0.985])


@dataclass
class Measures:
    """All sizes of one figure."""

    body: dict
    head: dict
    height: float
    head_height: float
    chin: float
    neck_base: float
    crotch: float
    unit: float
    girth: float

    @property
    def torso(self) -> float:
        return self.neck_base - self.crotch

    def torso_y(self, t):
        return self.crotch + self.torso * np.asarray(t, float)

    # torso ---------------------------------------------------------------------------------------------------------

    def torso_section(self, t: np.ndarray) -> dict[str, np.ndarray]:
        b, u, g = self.body, self.unit, self.girth
        fat = 0.5 + 0.5 * b["weight"]
        limb = b["limbs"] * g
        neck = 0.040 * b["neck_width"] * limb
        shoulder = 0.118 * b["shoulders"]

        width = [0.110 * b["hips"] * g, 0.110 * b["hips"] * g, 0.101 * (b["hips"] + b["waist"]) / 2 * g, 0.092 * b["waist"] * g, 0.104 * b["chest"] * (0.5 + b["shoulders"] / 2) * g,
                 0.112 * b["chest"] * (0.35 + b["shoulders"] * 0.65) * g, shoulder * 0.86, neck * 1.12]
        front = [0.056, 0.064, 0.064 * b["waist"], 0.061 * b["waist"], 0.068 * b["chest"], 0.070 * b["chest"], 0.050, neck * 1.02]
        back = [0.062, 0.076 * (0.6 + 0.4 * b["butt"]), 0.064 * b["waist"], 0.056 * b["waist"], 0.064 * b["chest"], 0.066 * b["chest"], 0.050, neck * 1.15]
        center = [0.0, -0.002, 0.004, 0.006, 0.002, -0.004, -0.010, -0.008]
        power = [2.3, 2.4, 2.4, 2.3, 2.5, 2.5, 2.4, 2.0]
        deep = g * b["depth"] * fat

        smooth = lambda values: interpolate(t, TORSO_ROWS, values)
        keep_neck = np.interp(t, [0.93, 1.0], [1, 0])
        depth_scale = deep * keep_neck + (1 - keep_neck)
        width_scale = fat * keep_neck + (1 - keep_neck)
        return {
            "width": smooth(width) * u * width_scale, "front": smooth(front) * u * depth_scale, "back": smooth(back) * u * depth_scale,
            "center": smooth(center) * u * b["posture"], "power": smooth(power),
        }

    def torso_point(self, t: np.ndarray, theta: np.ndarray, soft: bool = True) -> np.ndarray:
        """Point on the torso. t from crotch (0) to neck (1), theta from front (0) over the left side (90 degrees) to the back."""
        t, theta = np.broadcast_arrays(np.asarray(t, float), np.asarray(theta, float))
        s = self.torso_section(t)
        sin, cos, e = np.sin(theta), np.cos(theta), 2 / s["power"]
        x = s["width"] * spow(sin, e)
        z = s["center"] + np.where(cos > 0, s["front"], s["back"]) * spow(cos, e)
        lift = np.interp(t, [0, 0.17, 0.4], [0.11, 0.05, 0]) * self.torso * np.abs(sin) ** 1.5
        point = np.stack([x, self.torso_y(t) + lift, z], -1)
        return point + self.soft_shape(point) if soft else point

    def soft_shape(self, p: np.ndarray) -> np.ndarray:
        """Belly, bust and buttocks as soft bumps on top of the torso."""
        b, u, t = self.body, self.unit, (p[..., 1] - self.crotch) / self.torso
        front, x = p[..., 2] > 0, p[..., 0] / u
        move = np.zeros_like(p)

        belly = np.exp(-((t - 0.40) / 0.20) ** 2) * b["belly"]
        move[..., 2] += belly * 0.085 * u * np.where(front, np.exp(-(x / 0.09) ** 2), 0)
        move[..., 0] += belly * 0.030 * u * np.sign(x) * np.minimum(np.abs(x) / 0.08, 1)

        spread = 0.043 * b["chest"] * self.girth
        bust = sum(np.exp(-((x - side * spread) / 0.040) ** 2) for side in (-1, 1)) * np.exp(-((t - 0.735) / np.where(t > 0.735, 0.115, 0.075)) ** 2)
        move[..., 2] += np.where(front, bust, 0) * b["bust"] * 0.050 * u

        butt = sum(np.exp(-((x - side * 0.047) / 0.045) ** 2) for side in (-1, 1)) * np.exp(-((t - 0.14) / 0.13) ** 2)
        move[..., 2] -= np.where(front, 0, butt) * b["butt"] * 0.018 * u
        return move

    # limbs ---------------------------------------------------------------------------------------------------------

    @property
    def arm_direction(self) -> np.ndarray:
        a = np.radians(self.body["arm_angle"])
        return np.array([np.cos(a), -np.sin(a), 0.0])

    @property
    def shoulder(self) -> np.ndarray:
        u = self.unit
        radius = float(self.arm_radius(np.array(0.12)))
        width = 0.118 * self.body["shoulders"] * u
        return np.array([width, self.torso_y(0.94) - radius * 0.9, -0.006 * u])

    @property
    def arm_length(self) -> float:
        return 0.365 * self.unit * self.body["arm_length"]

    def arm_center(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        bend = np.sin(np.clip(t, 0, 1) * np.pi) * 0.012 * self.unit
        point = self.shoulder + np.multiply.outer(t * self.arm_length, self.arm_direction)
        point[..., 2] -= bend
        return point

    def arm_radius(self, t: np.ndarray) -> np.ndarray:
        b = self.body
        m = b["muscle"]
        base = interpolate(np.asarray(t, float), [0, 0.12, 0.27, 0.48, 0.62, 0.97, 1.4],
                           [0.042, 0.041 + 0.008 * m, 0.035 + 0.010 * m, 0.029, 0.031 + 0.005 * m, 0.022, 0.022])
        taper = np.interp(t, [0.3, 1.0], [1, b["taper"]])
        return base * self.unit * b["limbs"] * self.girth * (0.6 + 0.4 * b["weight"]) * taper

    @property
    def hip(self) -> np.ndarray:
        return np.array([0.054 * self.unit * self.body["hips"] * self.girth, self.torso_y(0.10), 0.0])

    @property
    def ankle(self) -> np.ndarray:
        return np.array([self.hip[0] * 0.95 + 0.012 * self.unit * self.body["stance"], 0.052 * self.unit * self.body["foot_size"] ** 0.5, -0.008 * self.unit])

    def leg_center(self, t: np.ndarray) -> np.ndarray:
        """From the crotch height (0) to the ankle (1)."""
        t = np.asarray(t, float)
        top = np.array([self.hip[0], self.crotch, 0.0])
        point = top + np.multiply.outer(t, self.ankle - top)
        point[..., 2] += np.sin(np.clip(t, 0, 1) * np.pi) * 0.006 * self.unit
        return point

    def leg_radius(self, t: np.ndarray) -> np.ndarray:
        b = self.body
        m = b["muscle"]
        base = interpolate(np.asarray(t, float), [0, 0.12, 0.30, 0.50, 0.58, 0.72, 0.94, 1.4],
                           [0.060, 0.0585, 0.052 + 0.005 * m, 0.0395, 0.0385, 0.0405 + 0.006 * m, 0.027, 0.027])
        upper = np.interp(t, [0.0, 0.5], [(b["hips"] + b["thighs"]) / 2, 1])
        taper = np.interp(t, [0.3, 1.0], [1, b["taper"]])
        return base * self.unit * b["limbs"] * self.girth * (0.6 + 0.4 * b["weight"]) * upper * taper

    @property
    def hand(self) -> float:
        return 0.098 * self.unit * self.body["hand_size"]

    @property
    def foot(self) -> float:
        return 0.150 * self.unit * self.body["foot_size"]

    # head ----------------------------------------------------------------------------------------------------------

    def head_y(self, h):
        return self.chin + self.head_height * np.asarray(h, float)

    def head_section(self, h: np.ndarray) -> dict[str, np.ndarray]:
        d, hh = self.head, self.head_height
        chin, jaw, cheek, crown = d["chin"], d["jaw"], d["cheeks"], d["crown"]
        half = 0.5 * hh * d["width"]
        width = [0.47 * jaw * chin, 0.70 * jaw, 0.885 * (jaw * 0.6 + 0.4) * (0.5 + 0.5 * cheek), 0.955 * cheek, 1.0, 1.0 * (0.5 + 0.5 * crown), 0.90 * crown, 0.63 * crown, 0.27 * crown]
        front = [0.60 * chin ** 0.5, 0.79, 0.91, 0.965, 0.965, 0.955, 0.86, 0.58, 0.22]
        back = [0.40, 0.62, 0.81, 0.93, 1.0, 1.02, 0.93, 0.65, 0.25]
        deep = 0.5 * hh * d["depth"]
        e = d["squareness"]
        smooth = lambda values: interpolate(h, HEAD_ROWS, values)
        return {
            "width": smooth(width) * half, "front": smooth(front) * deep, "back": smooth(back) * deep,
            "center": np.full(np.shape(h), 0.02 * hh * d["forward"]), "power": np.full(np.shape(h), 2 + 0.9 * e),
        }

    def head_point(self, h: np.ndarray, theta: np.ndarray) -> np.ndarray:
        h, theta = np.broadcast_arrays(np.asarray(h, float), np.asarray(theta, float))
        s = self.head_section(h)
        sin, cos, e = np.sin(theta), np.cos(theta), 2 / s["power"]
        x = s["width"] * spow(sin, e)
        z = s["center"] + np.where(cos > 0, s["front"], s["back"]) * spow(cos, e)
        tuck = np.interp(h, [0, 0.24], [0.06, 0]) * self.head_height * (1 - cos) / 2
        return np.stack([x, self.head_y(h) + tuck, z], -1)

    @property
    def head_center(self) -> np.ndarray:
        return np.array([0, self.head_y(0.52), self.head_section(np.array(0.5))["center"]])


def measure(body: dict, head: dict) -> Measures:
    height = body["height"]
    head_height = height / body["heads"]
    chin = height - head_height
    neck_base = chin - 0.040 * chin * body["neck_length"]
    crotch = neck_base * 0.52 * body["leg_length"]
    return Measures(body, head, height, head_height, chin, neck_base, crotch, neck_base, body["girth"])
