const LOOPS = ["idle", "walk", "run", "wave"];
const BACKGROUND = [0.90, 0.91, 0.92];
const FOV = 22 * Math.PI / 180;
const SHADOW_SIZE = 2048;
const FADE = 0.28;
const HOME = { yaw: 28, pitch: 6, part: "all" };
const TYPES = { 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
const WIDTHS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

const VERTEX = `#version 300 es
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 uv;
layout(location = 3) in uvec4 joints;
layout(location = 4) in vec4 weights;
uniform highp sampler2D bones;
uniform mat4 camera; uniform mat4 light; uniform float bias; uniform bool skinned; uniform float lift;
out vec3 p; out vec3 n; out vec2 t; out vec4 s;
mat4 bone(uint index) {
  int row = int(index);
  return mat4(texelFetch(bones, ivec2(0, row), 0), texelFetch(bones, ivec2(1, row), 0),
    texelFetch(bones, ivec2(2, row), 0), texelFetch(bones, ivec2(3, row), 0));
}
void main() {
  mat4 m = mat4(1.0);
  if (skinned) m = weights.x * bone(joints.x) + weights.y * bone(joints.y) + weights.z * bone(joints.z) + weights.w * bone(joints.w);
  p = (m * vec4(position, 1.0)).xyz;
  n = normalize(mat3(m) * normal);
  t = uv;
  s = light * vec4(p + n * bias, 1.0);
  gl_Position = camera * vec4(p, 1.0);
  gl_Position.z -= lift * gl_Position.w;
}`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler2DShadow;
uniform sampler2D albedo; uniform sampler2DShadow shadow;
uniform vec3 eye; uniform vec3 sun; uniform vec3 background; uniform float ground; uniform float shine; uniform bool wire;
in vec3 p; in vec3 n; in vec2 t; in vec4 s;
out vec4 result;
vec3 linear(vec3 x) { return pow(x, vec3(2.2)); }
void main() {
  if (wire) { result = vec4(0.1, 0.12, 0.2, 1.0); return; }
  vec3 N = normalize(gl_FrontFacing ? n : -n), V = normalize(eye - p);
  vec3 q = s.xyz / s.w * 0.5 + 0.5;
  float lit = 0.0;
  for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) lit += texture(shadow, vec3(q.xy + vec2(x, y) * 0.0022, q.z - 0.0016));
  lit /= 25.0;
  float d = dot(N, sun);
  float key = smoothstep(-0.45, 0.95, d) * mix(1.0, 0.60 + 0.40 * lit, smoothstep(-0.05, 0.2, d));
  if (ground > 0.0) {
    float r = length(p.xz) / ground;
    result = vec4(pow(mix(linear(background) * mix(0.45, 1.0, lit), linear(background), smoothstep(0.5, 1.0, r)), vec3(1.0 / 2.2)), 1.0);
    return;
  }
  vec3 base = linear(texture(albedo, t).rgb);
  vec3 sky = mix(vec3(0.60, 0.52, 0.50), vec3(0.68, 0.72, 0.82), N.y * 0.5 + 0.5);
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * max(N.y * 0.5 + 0.5, 0.0);
  vec3 light = sky * 0.66 + vec3(1.0, 0.95, 0.87) * key * 0.74;
  float gloss = shine * pow(max(dot(N, normalize(sun + V)), 0.0), 36.0) * mix(0.3, 1.0, lit);
  result = vec4(pow(base * light + base * rim * 0.35 + gloss, vec3(1.0 / 2.2)), 1.0);
}`;

const DEPTH_ONLY = `#version 300 es
precision highp float;
void main() {}`;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a) => { const length = Math.hypot(...a) || 1; return a.map((value) => value / length); };
const radians = (degrees) => degrees * Math.PI / 180;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function multiply(a, b, out = new Float32Array(16), at = 0) {
  for (let column = 0; column < 4; column++) {
    const x = b[column * 4], y = b[column * 4 + 1], z = b[column * 4 + 2], w = b[column * 4 + 3];
    for (let row = 0; row < 4; row++) out[at + column * 4 + row] = a[row] * x + a[4 + row] * y + a[8 + row] * z + a[12 + row] * w;
  }
  return out;
}

function lookAt(eye, target) {
  const z = unit(sub(eye, target)), x = unit(cross([0, 1, 0], z)), y = cross(z, x);
  return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
}

function perspective(aspect, near, far) {
  const f = 1 / Math.tan(FOV / 2);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]);
}

function ortho(size, near, far) {
  return new Float32Array([1 / size, 0, 0, 0, 0, 1 / size, 0, 0, 0, 0, -2 / (far - near), 0, 0, 0, -(far + near) / (far - near), 1]);
}

function compose(rotations, positions, index, out) {
  const x = rotations[index * 4], y = rotations[index * 4 + 1], z = rotations[index * 4 + 2], w = rotations[index * 4 + 3];
  out.set([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 0,
    2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w), 0,
    2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y), 0,
    positions[index * 3], positions[index * 3 + 1], positions[index * 3 + 2], 1]);
  return out;
}

function slerp(a, i, b, j, share, out, at) {
  let cosine = a[i] * b[j] + a[i + 1] * b[j + 1] + a[i + 2] * b[j + 2] + a[i + 3] * b[j + 3];
  const sign = cosine < 0 ? -1 : 1;
  cosine *= sign;
  let first = 1 - share, second = share;
  if (cosine < 0.9995) {
    const angle = Math.acos(cosine), sine = Math.sin(angle);
    first = Math.sin((1 - share) * angle) / sine;
    second = Math.sin(share * angle) / sine;
  }
  for (let k = 0; k < 4; k++) out[at + k] = a[i + k] * first + b[j + k] * second * sign;
}

function chunks(buffer) {
  const head = new DataView(buffer);
  if (head.getUint32(0, true) !== 0x46546C67) throw new Error("not a GLB file");
  const length = head.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length)));
  return { json, binary: buffer.slice(28 + length) };
}

async function parse(buffer) {
  const { json, binary } = chunks(buffer);
  const view = (index) => new Uint8Array(binary, json.bufferViews[index].byteOffset || 0, json.bufferViews[index].byteLength);
  const read = (index) => {
    const accessor = json.accessors[index], place = json.bufferViews[accessor.bufferView].byteOffset || 0;
    return new TYPES[accessor.componentType](binary, place + (accessor.byteOffset || 0), accessor.count * WIDTHS[accessor.type]);
  };

  const primitives = json.meshes.flatMap((mesh) => mesh.primitives).map((primitive) => {
    const list = primitive.attributes;
    return {
      position: read(list.POSITION), normal: read(list.NORMAL), uv: read(list.TEXCOORD_0), joints: read(list.JOINTS_0), weights: read(list.WEIGHTS_0),
      indices: read(primitive.indices), roughness: json.materials?.[primitive.material]?.pbrMetallicRoughness?.roughnessFactor ?? 1,
    };
  });
  const image = json.images[0];
  const picture = await createImageBitmap(new Blob([view(image.bufferView)], { type: image.mimeType }),
    { imageOrientation: "none", premultiplyAlpha: "none", colorSpaceConversion: "none" });
  return { primitives, picture, skeleton: skeletonOf(json, read), clips: clipsOf(json, read) };
}

function skeletonOf(json, read) {
  const joints = json.skins[0].joints, slot = new Map(joints.map((node, index) => [node, index]));
  const parents = joints.map(() => -1), order = [];
  joints.forEach((node, index) => (json.nodes[node].children || []).forEach((child) => { if (slot.has(child)) parents[slot.get(child)] = index; }));
  const visit = (index) => {
    order.push(index);
    parents.forEach((parent, child) => { if (parent === index) visit(child); });
  };
  parents.forEach((parent, index) => { if (parent < 0) visit(index); });
  return {
    slot, parents, order, inverse: read(json.skins[0].inverseBindMatrices), names: joints.map((node) => json.nodes[node].name),
    rotations: new Float32Array(joints.flatMap((node) => json.nodes[node].rotation || [0, 0, 0, 1])),
    positions: new Float32Array(joints.flatMap((node) => json.nodes[node].translation || [0, 0, 0])),
  };
}

function clipsOf(json, read) {
  const clips = new Map();
  for (const animation of json.animations || []) {
    const channels = animation.channels.map((channel) => ({
      node: channel.target.node, path: channel.target.path,
        times: read(animation.samplers[channel.sampler].input), values: read(animation.samplers[channel.sampler].output),
    }));
    clips.set(animation.name, { channels, length: Math.max(...channels.map((channel) => channel.times.at(-1))) });
  }
  return clips;
}

function poseAt(data, name, time) {
  const { skeleton, clips } = data, clip = clips.get(name);
  const pose = { rotations: skeleton.rotations.slice(), positions: skeleton.positions.slice() };
  if (!clip) return pose;
  const now = LOOPS.includes(name) && clip.length ? time % clip.length : 0;
  for (const { node, path, times, values } of clip.channels) {
    const joint = skeleton.slot.get(node);
    let next = 1;
    while (next < times.length - 1 && times[next] < now) next++;
    const before = next - 1, share = clamp((now - times[before]) / (times[next] - times[before] || 1), 0, 1);
    if (path === "rotation") slerp(values, before * 4, values, next * 4, share, pose.rotations, joint * 4);
    else if (path === "translation") for (let k = 0; k < 3; k++)
      pose.positions[joint * 3 + k] = values[before * 3 + k] * (1 - share) + values[next * 3 + k] * share;
  }
  return pose;
}

function blend(from, to, share) {
  const out = { rotations: new Float32Array(to.rotations.length), positions: new Float32Array(to.positions.length) };
  for (let at = 0; at < out.rotations.length; at += 4) slerp(from.rotations, at, to.rotations, at, share, out.rotations, at);
  for (let at = 0; at < out.positions.length; at++) out.positions[at] = from.positions[at] * (1 - share) + to.positions[at] * share;
  return out;
}

function boneMatrices(skeleton, pose) {
  const count = skeleton.parents.length, worlds = [], out = new Float32Array(count * 16), local = new Float32Array(16);
  for (const index of skeleton.order) {
    compose(pose.rotations, pose.positions, index, local);
    const parent = skeleton.parents[index];
    worlds[index] = parent < 0 ? local.slice() : multiply(worlds[parent], local);
    multiply(worlds[index], skeleton.inverse.subarray(index * 16, index * 16 + 16), out, index * 16);
  }
  return out;
}

/** The posed points of the figure in its own pose, so the framing is the same as on the server pictures. */
function standing(data) {
  const matrices = boneMatrices(data.skeleton, poseAt(data, "pose", 0));
  const count = data.primitives.reduce((sum, primitive) => sum + primitive.position.length / 3, 0);
  const points = new Float32Array(count * 3);
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  let at = 0, reach = 0;
  for (const { position, joints, weights } of data.primitives) {
    for (let v = 0; v < position.length / 3; v++, at += 3) {
      const x = position[v * 3], y = position[v * 3 + 1], z = position[v * 3 + 2];
      for (let k = 0; k < 4; k++) {
        const weight = weights[v * 4 + k], m = joints[v * 4 + k] * 16;
        if (!weight) continue;
        for (let axis = 0; axis < 3; axis++)
          points[at + axis] += weight * (matrices[m + axis] * x + matrices[m + 4 + axis] * y + matrices[m + 8 + axis] * z + matrices[m + 12 + axis]);
      }
      for (let axis = 0; axis < 3; axis++) {
        low[axis] = Math.min(low[axis], points[at + axis]);
        high[axis] = Math.max(high[axis], points[at + axis]);
      }
      reach = Math.max(reach, Math.hypot(points[at], points[at + 2]));
    }
  }
  const head = data.skeleton.names.indexOf("Head");
  let headY = 0;
  for (let index = head; index >= 0; index = data.skeleton.parents[index]) headY += data.skeleton.positions[index * 3 + 1];
  return { points, low: low[1], high: high[1], wide: 2 * reach, headY };
}

const cache = new Map();

async function fetchModel(url) {
  if (!cache.has(url)) {
    const loading = fetch(url).then((reply) => {
      if (!reply.ok) throw new Error("the model is gone, reload the page");
      return reply.arrayBuffer();
    }).then(parse).then((data) => ({ ...data, bounds: standing(data) }));
    loading.catch(() => cache.delete(url));
    cache.set(url, loading);
    if (cache.size > 8) cache.delete(cache.keys().next().value);
  }
  const loading = cache.get(url);
  cache.delete(url);
  cache.set(url, loading);
  return loading;
}

export class Viewer {
  constructor(canvas, { wheel = true, ontap = () => {}, onturn = () => {} } = {}) {
    Object.assign(this, { canvas, wheel, ontap, onturn, models: [], clip: "pose", time: 0, fade: 1, previous: null, spin: false, wire: false });
    Object.assign(this, { yaw: HOME.yaw, pitch: HOME.pitch, part: HOME.part, home: HOME.yaw, zoom: 1, rise: 0,
      speed: 0, turn: 0, frame: 0, last: 0, pointers: new Map() });
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
    if (!this.gl) return;
    this.setUp();
    this.listen();
    new ResizeObserver(() => this.request()).observe(canvas);
  }

  get ok() { return Boolean(this.gl); }

  setUp() {
    const gl = this.gl;
    this.main = this.program(FRAGMENT, ["camera", "light", "bias", "skinned", "lift", "bones", "albedo",
      "shadow", "eye", "sun", "background", "ground", "shine", "wire"]);
    this.depth = this.program(DEPTH_ONLY, ["camera", "light", "bias", "skinned", "lift", "bones"]);
    this.anisotropy = gl.getExtension("EXT_texture_filter_anisotropic");

    this.shadowMap = gl.createTexture();
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowMap);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE);
    for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
      [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL]])
        gl.texParameteri(gl.TEXTURE_2D, name, value);
    this.shadowTarget = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowTarget);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowMap, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.floor = gl.createVertexArray();
    this.floorCorners = gl.createBuffer();
    gl.bindVertexArray(this.floor);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.floorCorners);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  program(fragment, names) {
    const gl = this.gl, program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(`shader: ${gl.getProgramInfoLog(program)}`);
    return { program, ...Object.fromEntries(names.map((name) => [name, gl.getUniformLocation(program, name)])) };
  }

  upload(data) {
    const gl = this.gl;
    const buffer = (target, array) => {
      const made = gl.createBuffer();
      gl.bindBuffer(target, made);
      gl.bufferData(target, array, gl.STATIC_DRAW);
      return made;
    };
    const meshes = data.primitives.map((primitive) => {
      const array = gl.createVertexArray();
      gl.bindVertexArray(array);
      const buffers = [["position", 3], ["normal", 3], ["uv", 2], ["joints", 4], ["weights", 4]].map(([name, size], location) => {
        const made = buffer(gl.ARRAY_BUFFER, primitive[name]);
        gl.enableVertexAttribArray(location);
        if (name === "joints") gl.vertexAttribIPointer(location, size, gl.UNSIGNED_SHORT, 0, 0);
        else gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
        return made;
      });
      buffers.push(buffer(gl.ELEMENT_ARRAY_BUFFER, primitive.indices));
      gl.bindVertexArray(null);
      return { array, buffers, primitive, count: primitive.indices.length, lines: null,
        shine: Math.max(0, 0.92 - primitive.roughness) * (primitive.roughness < 0.8 ? 0.45 : 0) };
    });

    gl.activeTexture(gl.TEXTURE0);
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, data.picture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.anisotropy) gl.texParameterf(gl.TEXTURE_2D, this.anisotropy.TEXTURE_MAX_ANISOTROPY_EXT, 8);

    gl.activeTexture(gl.TEXTURE2);
    const bones = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, bones);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 4, data.skeleton.parents.length);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    return { meshes, texture, bones };
  }

  release(model) {
    const gl = this.gl;
    for (const mesh of model.gpu.meshes) {
      gl.deleteVertexArray(mesh.array);
      for (const buffer of [...mesh.buffers, mesh.lines]) gl.deleteBuffer(buffer);
    }
    gl.deleteTexture(model.gpu.texture);
    gl.deleteTexture(model.gpu.bones);
  }

  /** items: [{url, heads}], side by side. Camera and animation stay. Resolves false if a newer call came first. */
  async show(items) {
    const turn = ++this.turn;
    const loaded = await Promise.all(items.map(async (item) => ({ ...item, data: await fetchModel(item.url) })));
    if (turn !== this.turn || !this.gl) return false;
    const old = this.models;
    this.models = loaded.map((item) => ({ ...item, gpu: this.upload(item.data) }));
    old.forEach((model) => this.release(model));
    if (this.previous && old[0]?.data.skeleton.parents.length !== this.models[0]?.data.skeleton.parents.length) this.previous = null;
    this.draw(0);
    this.request();
    return true;
  }

  clear() {
    this.turn++;
    this.models.forEach((model) => this.release(model));
    this.models = [];
  }

  play(clip, fade = true) {
    if (clip === this.clip) return;
    this.previous = fade && this.models.length ? this.models.map((model) => this.poseOf(model)) : null;
    this.fade = this.previous ? 0 : 1;
    this.clip = clip;
    this.time = 0;
    this.request();
  }

  view({ yaw = this.home, pitch = HOME.pitch, part = this.part } = {}) {
    Object.assign(this, { yaw, pitch, part, home: yaw, zoom: 1, rise: 0, speed: 0 });
    this.request();
  }

  set(name, value) {
    this[name] = value;
    this.request();
  }

  poseOf(model, index = this.models.indexOf(model)) {
    const pose = poseAt(model.data, this.clip, this.time);
    const before = this.previous?.[index];
    if (!before || this.fade >= 1 || before.rotations.length !== pose.rotations.length) return pose;
    return blend(before, pose, this.fade * this.fade * (3 - 2 * this.fade));
  }

  get moving() { return LOOPS.includes(this.clip) || this.fade < 1 || this.spin || (!this.pointers.size && Math.abs(this.speed) > 2); }

  request() {
    if (this.frame || !this.gl) return;
    this.frame = requestAnimationFrame((now) => {
      this.frame = 0;
      const passed = this.last ? Math.min(0.05, (now - this.last) / 1000) : 0;
      this.last = now;
      if (!this.canvas.isConnected || !this.canvas.clientWidth || !this.models.length) return void (this.last = 0);
      this.draw(passed);
      if (this.moving) this.request();
      else this.last = 0;
    });
  }

  advance(passed) {
    this.time += passed;
    if (this.fade < 1) this.fade = Math.min(1, this.fade + passed / FADE);
    if (this.pointers.size) return;
    if (this.spin) this.yaw += 24 * passed;
    this.yaw += this.speed * passed;
    this.speed *= Math.exp(-4 * passed);
  }

  framing(model) {
    const { bounds } = model.data, aspect = this.columnWidth / this.canvas.height;
    if (this.part === "head") {
      const height = bounds.headY / (1 - 0.94 / (model.heads || 5)), chin = height - height / (model.heads || 5);
      return { middle: (bounds.high + chin) / 2 - 0.02, extent: (bounds.high - chin) * 1.25 * 1.05 };
    }
    return { low: bounds.low, high: bounds.high, extent: Math.max((bounds.high - bounds.low) * 1.10, bounds.wide * 1.04 / aspect) };
  }

  /** One scale for all figures, so their sizes can be compared. */
  framings() {
    const each = this.models.map((model) => this.framing(model));
    if (this.part === "head") {
      const extent = Math.max(...each.map((frame) => frame.extent));
      return each.map((frame) => ({ middle: frame.middle, extent }));
    }
    const low = Math.min(...each.map((frame) => frame.low)), high = Math.max(...each.map((frame) => frame.high));
    const extent = Math.max(...each.map((frame) => frame.extent), (high - low) * 1.10);
    return each.map(() => ({ middle: (high + low) / 2, extent }));
  }

  draw(passed) {
    const gl = this.gl, canvas = this.canvas, ratio = devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * ratio), height = Math.round(canvas.clientHeight * ratio);
    if (!width || !height || gl.isContextLost()) return;
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    this.advance(passed);

    this.columnWidth = Math.floor(width / Math.max(1, this.models.length));
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(...BACKGROUND, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    const frames = this.framings();
    this.models.forEach((model, index) => this.drawModel(model, frames[index], index));
  }

  drawModel(model, { middle, extent }, index) {
    const gl = this.gl, focus = [0, middle + this.rise, 0], reach = this.reach(model, middle);
    const yaw = radians(this.yaw), pitch = radians(this.pitch);
    const distance = extent * this.zoom / 2 / Math.tan(FOV / 2);
    const eye = [focus[0] + Math.sin(yaw) * Math.cos(pitch) * distance,
      focus[1] + Math.sin(pitch) * distance, focus[2] + Math.cos(yaw) * Math.cos(pitch) * distance];
    const camera = multiply(perspective(this.columnWidth / this.canvas.height, distance * 0.2, distance * 3 + 10), lookAt(eye, focus));

    const sunYaw = yaw - radians(35), sun = unit([Math.sin(sunYaw) * 0.62, 0.78, Math.cos(sunYaw) * 0.62]);
    const aim = [0, middle, 0];
    const light = multiply(ortho(reach * 1.05, 0.1, reach * 6), lookAt(aim.map((value, axis) => value + sun[axis] * reach * 3), aim));

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, model.gpu.bones);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 4, model.data.skeleton.parents.length, gl.RGBA, gl.FLOAT,
      boneMatrices(model.data.skeleton, this.poseOf(model, index)));

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowTarget);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    this.use(this.depth, { camera: light, light });
    this.drawMeshes(model);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(index * this.columnWidth, 0, this.columnWidth, this.canvas.height);
    this.use(this.main, { camera, light });
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, model.gpu.texture);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowMap);
    gl.uniform1i(this.main.albedo, 0);
    gl.uniform1i(this.main.shadow, 1);
    gl.uniform3fv(this.main.eye, eye);
    gl.uniform3fv(this.main.sun, sun);
    gl.uniform3fv(this.main.background, BACKGROUND);
    gl.uniform1f(this.main.bias, reach * 0.018);
    gl.uniform1f(this.main.ground, 0);
    gl.uniform1i(this.main.wire, 0);
    this.drawMeshes(model, this.main);
    if (this.wire) this.drawWire(model);
    if (focus[1] - model.data.bounds.low <= reach * 0.9) this.drawFloor(model.data.bounds.low, reach);
  }

  reach(model, middle) {
    if (model.reachAt !== middle) {
      const points = model.data.bounds.points;
      let far = 0.0025;
      for (let at = 0; at < points.length; at += 3) far = Math.max(far, points[at] ** 2 + (points[at + 1] - middle) ** 2 + points[at + 2] ** 2);
      Object.assign(model, { reachAt: middle, reachIs: Math.sqrt(far) });
    }
    return model.reachIs;
  }

  use(shader, { camera, light }) {
    const gl = this.gl;
    gl.useProgram(shader.program);
    gl.uniformMatrix4fv(shader.camera, false, camera);
    gl.uniformMatrix4fv(shader.light, false, light);
    gl.uniform1i(shader.bones, 2);
    gl.uniform1i(shader.skinned, 1);
    gl.uniform1f(shader.lift, 0);
    gl.uniform1f(shader.bias, 0);
  }

  drawMeshes(model, shader) {
    const gl = this.gl;
    for (const mesh of model.gpu.meshes) {
      if (shader) gl.uniform1f(shader.shine, mesh.shine);
      gl.bindVertexArray(mesh.array);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.buffers.at(-1));
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
  }

  drawWire(model) {
    const gl = this.gl;
    gl.uniform1i(this.main.wire, 1);
    gl.uniform1f(this.main.lift, 0.0015);
    for (const mesh of model.gpu.meshes) {
      gl.bindVertexArray(mesh.array);
      if (!mesh.lines) {
        const tris = mesh.primitive.indices, edges = new Uint32Array(tris.length * 2);
        for (let i = 0; i < tris.length; i += 3) edges.set([tris[i], tris[i + 1], tris[i + 1], tris[i + 2], tris[i + 2], tris[i]], i * 2);
        mesh.lines = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.lines);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, edges, gl.STATIC_DRAW);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.lines);
      gl.drawElements(gl.LINES, mesh.count * 2, gl.UNSIGNED_INT, 0);
    }
    gl.bindVertexArray(null);
    gl.uniform1i(this.main.wire, 0);
    gl.uniform1f(this.main.lift, 0);
  }

  drawFloor(y, size) {
    const gl = this.gl, s = size;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.floorCorners);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-s, y, -s, s, y, s, s, y, -s, -s, y, -s, -s, y, s, s, y, s]), gl.DYNAMIC_DRAW);
    gl.bindVertexArray(this.floor);
    gl.vertexAttrib3f(1, 0, 1, 0);
    gl.vertexAttribI4ui(3, 0, 0, 0, 0);
    gl.uniform1i(this.main.skinned, 0);
    gl.uniform1f(this.main.ground, size);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.bindVertexArray(null);
  }

  zoomBy(factor, clientY) {
    const next = clamp(this.zoom * factor, 0.3, 1.6), box = this.canvas.getBoundingClientRect();
    if (clientY !== undefined && this.models.length && this.columnWidth) {
      const extent = this.framings()[0].extent;
      this.rise = clamp(this.rise + (0.5 - (clientY - box.top) / box.height) * extent * (this.zoom - next), -extent / 2, extent / 2);
    }
    this.zoom = next;
    this.request();
  }

  listen() {
    const canvas = this.canvas;
    let travelled = 0, moved = 0;
    const spread = () => { const [a, b] = [...this.pointers.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };

    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      if (!this.pointers.size) travelled = 0;
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      this.speed = 0;
    });
    canvas.addEventListener("pointermove", (event) => {
      const last = this.pointers.get(event.pointerId);
      if (!last) return;
      const dx = event.clientX - last.x, dy = event.clientY - last.y, apart = this.pointers.size === 2 ? spread() : 0;
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      travelled += Math.abs(dx) + Math.abs(dy);
      if (this.pointers.size === 2) return this.zoomBy(apart / (spread() || 1));

      this.yaw -= dx * 0.6;
      this.pitch = clamp(this.pitch + dy * 0.3, -12, 40);
      const passed = Math.max(8, event.timeStamp - moved);
      this.speed = clamp(-dx * 0.6 / passed * 1000, -540, 540);
      moved = event.timeStamp;
      if (travelled > 4) this.onturn();
      this.request();
    });
    const release = (event) => {
      if (!this.pointers.delete(event.pointerId) || this.pointers.size) return;
      if (event.timeStamp - moved > 80) this.speed = 0;
      if (event.type === "pointerup" && travelled <= 4) this.ontap(event);
      this.request();
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("dblclick", () => this.view());
    canvas.addEventListener("wheel", (event) => {
      if (!this.wheel && !event.ctrlKey) return;
      event.preventDefault();
      this.zoomBy(Math.exp(event.deltaY * (event.ctrlKey ? 0.006 : 0.0012)), event.clientY);
    }, { passive: false });
    canvas.addEventListener("webglcontextlost", (event) => event.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => {
      const items = this.models.map(({ url, heads }) => ({ url, heads }));
      this.models = [];
      this.setUp();
      this.show(items);
    });
  }
}
