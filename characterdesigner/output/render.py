"""Pictures without a window: soft shadows, warm key light, cool fill. Runs on the graphics card through OpenGL."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import moderngl
import numpy as np
from PIL import Image

VERTEX = """
#version 330
uniform mat4 camera; uniform mat4 light; uniform float bias;
in vec3 position; in vec3 normal; in vec2 uv; in vec3 color;
out vec3 p; out vec3 n; out vec2 t; out vec3 c; out vec4 s;
void main() { p = position; n = normal; t = uv; c = color; s = light * vec4(position + normal * bias, 1); gl_Position = camera * vec4(position, 1); }
"""

FRAGMENT = """
#version 330
uniform sampler2D albedo; uniform sampler2DShadow shadow; uniform vec3 eye; uniform vec3 sun; uniform bool textured; uniform float ground; uniform vec3 background;
in vec3 p; in vec3 n; in vec2 t; in vec3 c; in vec4 s;
out vec4 result;
vec3 linear(vec3 x) { return pow(x, vec3(2.2)); }
void main() {
    vec3 N = normalize(gl_FrontFacing ? n : -n), V = normalize(eye - p);
    vec3 q = s.xyz / s.w * 0.5 + 0.5;
    float lit = 0.0;
    for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) lit += texture(shadow, vec3(q.xy + vec2(x, y) * 0.0022, q.z - 0.0016));
    lit /= 25.0;
    float d = dot(N, sun);
    float key = smoothstep(-0.45, 0.95, d) * mix(1.0, 0.60 + 0.40 * lit, smoothstep(-0.05, 0.2, d));
    if (ground > 0.0) {
        float r = length(p.xz) / ground;
        result = vec4(pow(mix(linear(background) * mix(0.45, 1.0, lit), linear(background), smoothstep(0.5, 1.0, r)), vec3(1 / 2.2)), 1);
        return;
    }
    vec3 base = textured ? linear(texture(albedo, t).rgb) : linear(c);
    vec3 sky = mix(vec3(0.60, 0.52, 0.50), vec3(0.68, 0.72, 0.82), N.y * 0.5 + 0.5);
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * max(N.y * 0.5 + 0.5, 0.0);
    vec3 light = sky * 0.66 + vec3(1.0, 0.95, 0.87) * key * 0.74;
    result = vec4(pow(base * light + base * rim * 0.35, vec3(1 / 2.2)), 1);
}
"""

SHADOW = "#version 330\nuniform mat4 light; in vec3 position; void main() { gl_Position = light * vec4(position, 1); }"


@dataclass
class Drawable:
    """Triangles with one entry per corner vertex."""

    verts: np.ndarray
    normals: np.ndarray
    tris: np.ndarray
    uv: np.ndarray | None = None
    color: np.ndarray | None = None


@dataclass
class View:
    """yaw 0 looks at the front, 90 at the left side of the figure. focus is the middle, extent the visible height."""

    yaw: float = 0
    pitch: float = 6
    focus: tuple = (0, 0.9, 0)
    extent: float = 2.0
    size: tuple = (600, 800)


@dataclass
class Renderer:
    context: moderngl.Context = field(default_factory=lambda: moderngl.create_standalone_context(require=330))

    def __post_init__(self):
        self.program = self.context.program(VERTEX, FRAGMENT)
        self.shadow_program = self.context.program(SHADOW, "#version 330\nvoid main() {}")
        self.shadow_map = self.context.depth_texture((2048, 2048))
        self.shadow_map.compare_func = "<="
        self.shadow_target = self.context.framebuffer(depth_attachment=self.shadow_map)

    def render(self, item: Drawable, texture: Image.Image | None, view: View, background=(0.90, 0.91, 0.92), wire: bool = False) -> Image.Image:
        gl = self.context
        gl.enable(moderngl.DEPTH_TEST)
        width, height = view.size
        focus = np.array(view.focus, float)
        reach = max(float(np.linalg.norm(item.verts - focus, axis=1).max()), 0.05)

        yaw, pitch = np.radians(view.yaw), np.radians(view.pitch)
        look = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        fov = np.radians(22)
        distance = view.extent / 2 / np.tan(fov / 2)
        eye = focus + look * distance
        camera = _perspective(fov, width / height, distance * 0.2, distance * 3 + 10) @ _look_at(eye, focus)

        sun_yaw = yaw - np.radians(35)
        sun = np.array([np.sin(sun_yaw) * 0.62, 0.78, np.cos(sun_yaw) * 0.62])
        sun /= np.linalg.norm(sun)
        light = _ortho(reach * 1.05, 0.1, reach * 6) @ _look_at(focus + sun * reach * 3, focus)

        corners = item.tris.ravel()
        data = np.zeros((len(corners), 11), "f4")
        data[:, :3], data[:, 3:6] = item.verts[corners], item.normals[corners]
        if item.uv is not None:
            data[:, 6:8] = item.uv[corners]
        data[:, 8:] = item.color[corners] if item.color is not None else 0.8
        buffer = gl.buffer(data.tobytes())

        self.shadow_target.use()
        self.shadow_target.clear(depth=1.0)
        self.shadow_program["light"].write(light.T.astype("f4").tobytes())
        gl.vertex_array(self.shadow_program, [(buffer, "3f 32x", "position")]).render()

        target = gl.framebuffer([gl.renderbuffer((width, height), 4, samples=8)], gl.depth_renderbuffer((width, height), samples=8))
        target.use()
        target.clear(*background, 1.0)
        p = self.program
        p["camera"].write(camera.T.astype("f4").tobytes())
        p["light"].write(light.T.astype("f4").tobytes())
        p["eye"], p["sun"], p["textured"], p["background"] = tuple(eye), tuple(sun), texture is not None and item.uv is not None, background
        p["shadow"], p["albedo"], p["bias"] = 1, 0, reach * 0.018
        self.shadow_map.use(1)
        if texture is not None:
            image = gl.texture(texture.size, 3, texture.convert("RGB").tobytes())
            image.build_mipmaps()
            image.anisotropy = 8
            image.use(0)

        layout = [(buffer, "3f 3f 2f 3f", "position", "normal", "uv", "color")]
        p["ground"] = 0.0
        array = gl.vertex_array(p, layout)
        array.render()
        if wire:
            self._wire(item, camera, gl)
        self._ground(focus, float(item.verts[:, 1].min()), reach, gl)

        flat = gl.simple_framebuffer((width, height), 4)
        gl.copy_framebuffer(flat, target)
        return Image.frombytes("RGB", (width, height), flat.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    def _ground(self, focus, y, reach, gl) -> None:
        if focus[1] - y > reach * 0.9:
            return
        size = reach * 1.0
        corners = np.array([[-size, y, -size], [size, y, size], [size, y, -size], [-size, y, -size], [-size, y, size], [size, y, size]])
        data = np.zeros((6, 11), "f4")
        data[:, :3], data[:, 4] = corners, 1
        self.program["ground"] = size
        gl.vertex_array(self.program, [(gl.buffer(data.tobytes()), "3f 3f 2f 3f", "position", "normal", "uv", "color")]).render()

    def _wire(self, item: Drawable, camera, gl) -> None:
        tris = item.tris
        lines = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).ravel()
        program = gl.program("#version 330\nuniform mat4 camera; in vec3 position; void main() { gl_Position = camera * vec4(position, 1); gl_Position.z -= 0.0015 * gl_Position.w; }",
                             "#version 330\nout vec4 c; void main() { c = vec4(0.1, 0.12, 0.2, 1); }")
        program["camera"].write(camera.T.astype("f4").tobytes())
        gl.vertex_array(program, [(gl.buffer(item.verts[lines].astype("f4").tobytes()), "3f", "position")]).render(moderngl.LINES)


@lru_cache(1)
def renderer() -> Renderer:
    return Renderer()


def _look_at(eye, target) -> np.ndarray:
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross([0, 1, 0], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, :3] = [x, y, z]
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _perspective(fov, aspect, near, far) -> np.ndarray:
    f = 1 / np.tan(fov / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def _ortho(size, near, far) -> np.ndarray:
    return np.array([[1 / size, 0, 0, 0], [0, 1 / size, 0, 0], [0, 0, -2 / (far - near), -(far + near) / (far - near)], [0, 0, 0, 1]])


def montage(images: list[Image.Image], columns: int, labels: list[str] | None = None) -> Image.Image:
    """Put pictures side by side, with a label in the corner."""
    from PIL import ImageDraw, ImageFont
    w, h = images[0].size
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * w, rows * h), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(max(14, h // 34))
    for i, image in enumerate(images):
        x, y = i % columns * w, i // columns * h
        sheet.paste(image, (x, y))
        if labels:
            draw.text((x + 10, y + 8), labels[i], fill=(40, 44, 52), font=font)
    return sheet
