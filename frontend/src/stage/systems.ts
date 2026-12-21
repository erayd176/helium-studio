// The stage is a handful of small systems. Each owns one draw call, pre-allocates everything
// it needs, and exposes update() (called once per frame, after conduct()).
// Everything is additive and depth-free, so draw order never matters and nothing sorts.

import * as THREE from "three";
import { live } from "../lib/live";
import { chordColor, GLOW, ROLE_COLOR } from "../lib/theme";
import type { Trigger } from "../types";
import { BEND_GLSL, F, R, RING_COUNT, SPACING, TUNNEL_LEN, bendX, bendY, hideInstance, writeBasis } from "./shared";

const TAU = Math.PI * 2;
const tmp = new THREE.Color();
const tmp2 = new THREE.Color();

const additive = {
  transparent: true,
  depthWrite: false,
  depthTest: false,
  blending: THREE.AdditiveBlending,
  side: THREE.DoubleSide,
} as const;

function smooth(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

// ============================================================================ rings

const RING_OUTER = R + 1.0;

const RING_VERT = /* glsl */ `
  attribute vec4 aParams; // x energy, y dash count (0 = solid), z dash rotation, w fade
  varying vec2 vUv;
  varying vec3 vColor;
  varying vec4 vParams;
  void main() {
    vUv = uv;
    vParams = aParams;
    #ifdef USE_INSTANCING_COLOR
      vColor = instanceColor;
    #else
      vColor = vec3(1.0);
    #endif
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  }
`;

const RING_FRAG = /* glsl */ `
  uniform float uR0;
  varying vec2 vUv;
  varying vec3 vColor;
  varying vec4 vParams;
  void main() {
    vec2 p = (vUv - 0.5) * 2.0;
    float r = length(p);
    float d = abs(r - uR0);
    float aa = fwidth(r);
    float core = 1.0 - smoothstep(aa * 0.5, aa * 1.6 + 0.0015, d);
    float halo = exp(-d * d / 0.0007) * 0.2;
    float dash = 1.0;
    if (vParams.y > 0.5) {
      float s = fract((atan(p.y, p.x) / 6.2831853 + 0.5) * vParams.y + vParams.z);
      dash = mix(0.1, 1.0, smoothstep(0.0, 0.05, s) * (1.0 - smoothstep(0.55, 0.6, s)));
    }
    float e = vParams.x;
    float a = (core * (0.34 + e * 1.15) * dash + halo * (0.12 + e * 1.1)) * vParams.w;
    gl_FragColor = vec4(vColor * a, 1.0);
    #include <colorspace_fragment>
  }
`;

function ringMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    vertexShader: RING_VERT,
    fragmentShader: RING_FRAG,
    uniforms: { uR0: { value: R / RING_OUTER } },
    ...additive,
  });
}

function ringMesh(count: number): { mesh: THREE.InstancedMesh; params: Float32Array; colors: Float32Array } {
  const geo = new THREE.RingGeometry(R - 1.0, RING_OUTER, 96, 1);
  const params = new Float32Array(count * 4);
  geo.setAttribute("aParams", new THREE.InstancedBufferAttribute(params, 4).setUsage(THREE.DynamicDrawUsage));
  const mesh = new THREE.InstancedMesh(geo, ringMaterial(), count);
  mesh.frustumCulled = false;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.setColorAt(0, tmp.set("#000"));
  const colors = mesh.instanceColor!.array as Float32Array;
  mesh.instanceColor!.setUsage(THREE.DynamicDrawUsage);
  for (let i = 0; i < count; i++) hideInstance(mesh.instanceMatrix.array as Float32Array, i);
  return { mesh, params, colors };
}

export class Tunnel {
  readonly object: THREE.InstancedMesh;
  private params: Float32Array;
  private colors: Float32Array;
  private near = new THREE.Color(GLOW);
  private far = new THREE.Color("#7c6cff");
  private hush = new THREE.Color("#2c2466");

  constructor() {
    const { mesh, params, colors } = ringMesh(RING_COUNT);
    this.object = mesh;
    this.params = params;
    this.colors = colors;
  }

  update(): void {
    const m = this.object.instanceMatrix.array as Float32Array;
    const t = F.t;
    const front = F.beatPhase * 80;
    const tint = F.playing ? 0.24 : 0.08;
    for (let i = 0; i < RING_COUNT; i++) {
      const d = (((i * SPACING - F.travel) % TUNNEL_LEN) + TUNNEL_LEN) % TUNNEL_LEN;
      const dn = d / TUNNEL_LEN;
      const band = F.bands[Math.min(15, Math.floor(dn * 24))];
      const wave = F.playing ? Math.exp(-(((d - front) / 13) ** 2)) : 0;
      const idle = 0.12 + 0.08 * Math.sin(t * 0.9 - d * 0.075);
      let e = idle + band * 0.85 + wave * (0.22 + F.bass * 0.7) + F.kick * 0.4 * Math.exp(-d / 34);
      e = e * (1 - 0.72 * F.listen) + F.listen * F.mic * 1.6 * Math.exp(-d / 46);

      const s = 1 + band * 0.045 + F.kick * 0.03 * Math.exp(-d / 40);
      writeBasis(m, i, s, 0, 0, 0, s, 0, 0, 0, 1, bendX(d, t), bendY(d, t), -d);

      const o = i * 4;
      this.params[o] = e;
      const dashed = i % 4 === 2;
      this.params[o + 1] = dashed ? 40 : 0;
      this.params[o + 2] = dashed ? t * 0.035 * (i % 8 === 2 ? 1 : -1) + i * 0.37 : 0;
      this.params[o + 3] = smooth(1.2, 10, d) * (1 - smooth(TUNNEL_LEN * 0.28, TUNNEL_LEN * 0.9, d));

      tmp.copy(this.near).lerp(this.far, Math.pow(dn, 0.62)).lerp(F.chord, tint).lerp(this.hush, F.listen * 0.7);
      const c = i * 3;
      this.colors[c] = tmp.r;
      this.colors[c + 1] = tmp.g;
      this.colors[c + 2] = tmp.b;
    }
    this.object.instanceMatrix.needsUpdate = true;
    this.object.instanceColor!.needsUpdate = true;
    (this.object.geometry.getAttribute("aParams") as THREE.BufferAttribute).needsUpdate = true;
  }
}

// ============================================================================ drum shockwaves

const SHOCKS = 18;

export class Shocks {
  readonly object: THREE.InstancedMesh;
  private params: Float32Array;
  private colors: Float32Array;
  private d = new Float32Array(SHOCKS);
  private r0 = new Float32Array(SHOCKS);
  private r1 = new Float32Array(SHOCKS);
  private life = new Float32Array(SHOCKS);
  private dur = new Float32Array(SHOCKS);
  private power = new Float32Array(SHOCKS);
  private dash = new Float32Array(SHOCKS);
  private rgb = new Float32Array(SHOCKS * 3);
  private next = 0;

  constructor() {
    const { mesh, params, colors } = ringMesh(SHOCKS);
    this.object = mesh;
    this.params = params;
    this.colors = colors;
  }

  spawn(depth: number, from: number, to: number, dur: number, power: number, dash: number, color: THREE.Color): void {
    const i = this.next;
    this.next = (i + 1) % SHOCKS;
    this.d[i] = depth;
    this.r0[i] = from;
    this.r1[i] = to;
    this.life[i] = dur;
    this.dur[i] = dur;
    this.power[i] = power;
    this.dash[i] = dash;
    this.rgb[i * 3] = color.r;
    this.rgb[i * 3 + 1] = color.g;
    this.rgb[i * 3 + 2] = color.b;
  }

  update(): void {
    const m = this.object.instanceMatrix.array as Float32Array;
    const quiet = 1 - 0.6 * F.listen;
    for (let i = 0; i < SHOCKS; i++) {
      const o = i * 4;
      if (this.life[i] <= 0) {
        if (this.params[o + 3] !== 0) {
          this.params[o + 3] = 0;
          hideInstance(m, i);
        }
        continue;
      }
      this.life[i] -= F.dt;
      this.d[i] -= F.speed * F.dt;
      const p = 1 - Math.max(0, this.life[i]) / this.dur[i];
      const out = 1 - (1 - p) ** 3;
      const s = this.r0[i] + (this.r1[i] - this.r0[i]) * out;
      const d = Math.max(0.5, this.d[i]);
      writeBasis(m, i, s, 0, 0, 0, s, 0, 0, 0, 1, bendX(d, F.t), bendY(d, F.t), -d);
      this.params[o] = this.power[i] * (1 - p) * (1 - p) * quiet;
      this.params[o + 1] = this.dash[i];
      this.params[o + 2] = i * 0.21;
      this.params[o + 3] = 1;
      const c = i * 3;
      this.colors[c] = this.rgb[c];
      this.colors[c + 1] = this.rgb[c + 1];
      this.colors[c + 2] = this.rgb[c + 2];
    }
    this.object.instanceMatrix.needsUpdate = true;
    this.object.instanceColor!.needsUpdate = true;
    (this.object.geometry.getAttribute("aParams") as THREE.BufferAttribute).needsUpdate = true;
  }
}

// ============================================================================ bass highway

const HIGHWAY_Y = -5.6;
const PULSES = 8;

export class Highway {
  readonly object: THREE.Mesh;
  private mat: THREE.ShaderMaterial;
  private pulses = new Float32Array(PULSES * 4);
  private next = 0;

  constructor() {
    const geo = new THREE.PlaneGeometry(7.2, 120, 1, 90);
    geo.rotateX(-Math.PI / 2);
    geo.translate(0, 0, -60);
    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        uT: { value: 0 },
        uTravel: { value: 0 },
        uLevel: { value: 0 },
        uQuiet: { value: 1 },
        uY: { value: HIGHWAY_Y },
        uColor: { value: new THREE.Color(ROLE_COLOR.bass) },
        uPulse: { value: this.pulses },
      },
      vertexShader: /* glsl */ `
        uniform float uT;
        uniform float uY;
        varying vec2 vUv;
        varying float vD;
        ${BEND_GLSL}
        void main() {
          vUv = uv;
          float d = -position.z;
          vD = d;
          vec3 p = position;
          p.xy += bend(d, uT);
          p.y += uY;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uTravel;
        uniform float uLevel;
        uniform float uQuiet;
        uniform vec3 uColor;
        uniform vec4 uPulse[${PULSES}]; // x depth, y strength, z lane (-1..1), w lane width
        varying vec2 vUv;
        varying float vD;
        void main() {
          float x = (vUv.x - 0.5) * 2.0;
          float ax = abs(x);
          float rail = smoothstep(0.05, 0.0, abs(ax - 0.93));
          float lane = smoothstep(0.022, 0.0, abs(ax - 0.31)) * 0.3;
          float s = fract((vD + uTravel) / ${(SPACING / 2).toFixed(1)});
          float bar = smoothstep(0.07, 0.0, abs(s - 0.5)) * step(ax, 0.93);
          float body = (1.0 - ax) * 0.09;
          float hits = 0.0;
          for (int i = 0; i < ${PULSES}; i++) {
            vec4 pz = uPulse[i];
            float dz = vD - pz.x;
            float along = exp(-dz * dz / 3.4);
            float across = exp(-pow((x - pz.z) / pz.w, 2.0));
            hits += along * across * pz.y;
          }
          float fade = smoothstep(0.5, 7.0, vD) * (1.0 - smoothstep(40.0, 112.0, vD));
          float a = rail * (0.3 + uLevel * 1.3) + lane * (0.2 + uLevel * 0.8) + bar * (0.1 + uLevel * 0.8)
                  + body * (0.2 + uLevel * 1.5) + hits * 1.5;
          gl_FragColor = vec4(uColor * a * fade * uQuiet, 1.0);
          #include <colorspace_fragment>
        }
      `,
      ...additive,
    });
    this.object = new THREE.Mesh(geo, this.mat);
    this.object.frustumCulled = false;
  }

  /** A bass note: a bright cell that lands on the road and rides toward you. */
  pulse(pitch: number, vel: number): void {
    const o = this.next * 4;
    this.next = (this.next + 1) % PULSES;
    const lane = Math.max(-0.72, Math.min(0.72, ((pitch % 12) - 5.5) / 7.5));
    this.pulses[o] = 40;
    this.pulses[o + 1] = 0.45 + (vel / 127) * 0.75;
    this.pulses[o + 2] = lane;
    this.pulses[o + 3] = 0.34;
  }

  update(): void {
    for (let i = 0; i < PULSES; i++) {
      const o = i * 4;
      if (this.pulses[o + 1] <= 0.001) continue;
      this.pulses[o] -= F.speed * F.dt;
      this.pulses[o + 1] *= Math.exp(-F.dt * 0.9);
      if (this.pulses[o] < -4) this.pulses[o + 1] = 0;
    }
    const u = this.mat.uniforms;
    u.uT.value = F.t;
    u.uTravel.value = F.travel;
    u.uLevel.value = Math.max(F.role.bass, F.bass * 0.55);
    u.uQuiet.value = 1 - 0.65 * F.listen;
  }
}

// ============================================================================ quads (chord slabs + note ribbons)

const QUAD_VERT = /* glsl */ `
  attribute vec4 aStyle; // x alpha, y softness across, z softness along, w mode (0 slab, 1 ribbon)
  varying vec2 vUv;
  varying vec3 vColor;
  varying vec4 vStyle;
  void main() {
    vUv = uv;
    vStyle = aStyle;
    #ifdef USE_INSTANCING_COLOR
      vColor = instanceColor;
    #else
      vColor = vec3(1.0);
    #endif
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
  }
`;

const QUAD_FRAG = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vColor;
  varying vec4 vStyle;
  void main() {
    vec2 q = abs(vUv - 0.5) * 2.0;
    float ex = 1.0 - smoothstep(1.0 - vStyle.y, 1.0, q.x);
    float ey = 1.0 - smoothstep(1.0 - vStyle.z, 1.0, q.y);
    float a;
    if (vStyle.w < 0.5) {
      float rim = max(smoothstep(0.955, 0.99, q.x), smoothstep(0.88, 0.97, q.y));
      a = (0.42 + rim * 1.5) * ex * ey;
    } else {
      float head = pow(vUv.y, 2.4);
      a = (0.12 + head * 1.35) * exp(-q.x * q.x * 7.0) * ey;
    }
    gl_FragColor = vec4(vColor * a * vStyle.x, 1.0);
    #include <colorspace_fragment>
  }
`;

function quadMesh(count: number): { mesh: THREE.InstancedMesh; style: Float32Array; colors: Float32Array } {
  const geo = new THREE.PlaneGeometry(1, 1);
  const style = new Float32Array(count * 4);
  geo.setAttribute("aStyle", new THREE.InstancedBufferAttribute(style, 4).setUsage(THREE.DynamicDrawUsage));
  const mat = new THREE.ShaderMaterial({ vertexShader: QUAD_VERT, fragmentShader: QUAD_FRAG, ...additive });
  const mesh = new THREE.InstancedMesh(geo, mat, count);
  mesh.frustumCulled = false;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  mesh.setColorAt(0, tmp.set("#000"));
  mesh.instanceColor!.setUsage(THREE.DynamicDrawUsage);
  for (let i = 0; i < count; i++) hideInstance(mesh.instanceMatrix.array as Float32Array, i);
  return { mesh, style, colors: mesh.instanceColor!.array as Float32Array };
}

function flush(mesh: THREE.InstancedMesh): void {
  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor!.needsUpdate = true;
  (mesh.geometry.getAttribute("aStyle") as THREE.BufferAttribute).needsUpdate = true;
}

const SLABS = 48;
const WHITE = new THREE.Color("#ffffff");

/** Chords: stacked translucent planes under the ceiling, one per chord tone, tinted by quality. */
export class Slabs {
  readonly object: THREE.InstancedMesh;
  private style: Float32Array;
  private colors: Float32Array;
  private d = new Float32Array(SLABS);
  private y = new Float32Array(SLABS);
  private w = new Float32Array(SLABS);
  private flash = new Float32Array(SLABS);
  private alive = new Uint8Array(SLABS);
  private next = 0;
  private pending: number[] = [];

  constructor() {
    const { mesh, style, colors } = quadMesh(SLABS);
    this.object = mesh;
    this.style = style;
    this.colors = colors;
  }

  note(pitch: number): void {
    if (this.pending.length < 6) this.pending.push(pitch);
  }

  private stack(): void {
    const p = this.pending;
    if (!p.length) return;
    p.sort((a, b) => a - b);
    tmp2.set(chordColor(live.chord));
    const n = Math.min(5, p.length);
    for (let k = 0; k < n; k++) {
      const i = this.next;
      this.next = (i + 1) % SLABS;
      this.d[i] = 44;
      this.y[i] = 4.1 + k * 0.82;
      this.w[i] = 11 - k * 1.55;
      this.flash[i] = 1;
      this.alive[i] = 1;
      tmp.copy(tmp2).lerp(WHITE, k * 0.09);
      const c = i * 3;
      this.colors[c] = tmp.r;
      this.colors[c + 1] = tmp.g;
      this.colors[c + 2] = tmp.b;
    }
    p.length = 0;
  }

  update(): void {
    this.stack();
    const m = this.object.instanceMatrix.array as Float32Array;
    const quiet = 1 - 0.6 * F.listen;
    const sustain = F.role.chords;
    for (let i = 0; i < SLABS; i++) {
      if (!this.alive[i]) continue;
      this.d[i] -= F.speed * F.dt;
      this.flash[i] *= Math.exp(-F.dt * 4.2);
      const d = this.d[i];
      if (d < -3) {
        this.alive[i] = 0;
        this.style[i * 4] = 0;
        hideInstance(m, i);
        continue;
      }
      const len = 5.2;
      writeBasis(m, i, this.w[i], 0, 0, 0, 0, len, 0, -1, 0, bendX(d, F.t), this.y[i] + bendY(d, F.t), -d);
      const o = i * 4;
      const recency = smooth(18, 44, d);
      this.style[o] = (0.07 + this.flash[i] * 0.4 + sustain * 0.13 * recency) * smooth(3, 24, d) * quiet;
      this.style[o + 1] = 0.02;
      this.style[o + 2] = 0.03;
      this.style[o + 3] = 0;
    }
    flush(this.object);
  }
}

const RIBBONS = 128;
const ARP = new THREE.Color(ROLE_COLOR.arp);
const MELODY = new THREE.Color(ROLE_COLOR.melody);

/** Arp + melody: neon ribbons on the tunnel wall, placed around the axis by pitch, slowly orbiting. */
export class Ribbons {
  readonly object: THREE.InstancedMesh;
  private style: Float32Array;
  private colors: Float32Array;
  private d = new Float32Array(RIBBONS);
  private ang = new Float32Array(RIBBONS);
  private rad = new Float32Array(RIBBONS);
  private w = new Float32Array(RIBBONS);
  private len = new Float32Array(RIBBONS);
  private spin = new Float32Array(RIBBONS);
  private flash = new Float32Array(RIBBONS);
  private alive = new Uint8Array(RIBBONS);
  private next = 0;

  constructor() {
    const { mesh, style, colors } = quadMesh(RIBBONS);
    this.object = mesh;
    this.style = style;
    this.colors = colors;
  }

  spawn(t: Trigger): void {
    const i = this.next;
    this.next = (i + 1) % RIBBONS;
    const lead = t.role === "melody";
    const v = t.vel / 127;
    this.d[i] = 46;
    this.ang[i] = TAU * ((t.pitch % 12) / 12) + Math.floor(t.pitch / 12) * 0.27 + F.t * (lead ? -0.12 : 0.16);
    this.rad[i] = lead ? 4.2 : 6.5;
    this.w[i] = lead ? 0.5 : 0.3;
    this.len[i] = (lead ? 3.4 : 2.3) + v * 2.2;
    this.spin[i] = lead ? -0.3 : 0.42;
    this.flash[i] = 0.6 + v * 0.6;
    this.alive[i] = 1;
    const col = lead ? MELODY : ARP;
    const c = i * 3;
    this.colors[c] = col.r;
    this.colors[c + 1] = col.g;
    this.colors[c + 2] = col.b;
  }

  update(): void {
    const m = this.object.instanceMatrix.array as Float32Array;
    const quiet = 1 - 0.6 * F.listen;
    for (let i = 0; i < RIBBONS; i++) {
      if (!this.alive[i]) continue;
      this.d[i] -= F.speed * F.dt * 1.12;
      this.ang[i] += this.spin[i] * F.dt;
      this.flash[i] *= Math.exp(-F.dt * 3.4);
      const d = this.d[i];
      if (d < -6) {
        this.alive[i] = 0;
        this.style[i * 4] = 0;
        hideInstance(m, i);
        continue;
      }
      const cs = Math.cos(this.ang[i]);
      const sn = Math.sin(this.ang[i]);
      const w = this.w[i];
      writeBasis(
        m, i,
        -sn * w, cs * w, 0,
        0, 0, this.len[i],
        -cs, -sn, 0,
        cs * this.rad[i] + bendX(d, F.t), sn * this.rad[i] + bendY(d, F.t), -d,
      );
      const o = i * 4;
      this.style[o] = (0.36 + this.flash[i] * 1.2) * smooth(-5, 4, d) * quiet;
      this.style[o + 1] = 1;
      this.style[o + 2] = 0.35;
      this.style[o + 3] = 1;
    }
    flush(this.object);
  }
}

// ============================================================================ points (rim sparks + drifting dust)

function dotTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.25, "rgba(255,255,255,0.65)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const SPARKS = 240;

/** Hats and percussion: short-lived sparks thrown off the tunnel rim. */
export class Sparks {
  readonly object: THREE.Points;
  private pos = new Float32Array(SPARKS * 3);
  private col = new Float32Array(SPARKS * 3);
  private base = new Float32Array(SPARKS * 3);
  private d = new Float32Array(SPARKS);
  private ang = new Float32Array(SPARKS);
  private rad = new Float32Array(SPARKS);
  private vr = new Float32Array(SPARKS);
  private life = new Float32Array(SPARKS);
  private dur = new Float32Array(SPARKS);
  private next = 0;

  constructor(tex: THREE.Texture) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("color", new THREE.BufferAttribute(this.col, 3).setUsage(THREE.DynamicDrawUsage));
    const mat = new THREE.PointsMaterial({
      size: 0.62,
      map: tex,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    this.object = new THREE.Points(geo, mat);
    this.object.frustumCulled = false;
  }

  burst(n: number, color: THREE.Color, power: number, depthMin: number, depthMax: number): void {
    const centre = Math.random() * TAU;
    for (let k = 0; k < n; k++) {
      const i = this.next;
      this.next = (i + 1) % SPARKS;
      this.d[i] = depthMin + Math.random() * (depthMax - depthMin);
      this.ang[i] = centre + (Math.random() - 0.5) * 1.5 + (k % 2 ? Math.PI : 0);
      this.rad[i] = R - 0.9 + Math.random() * 0.8;
      this.vr[i] = -1.5 - Math.random() * 5;
      this.dur[i] = 0.2 + Math.random() * 0.26;
      this.life[i] = this.dur[i];
      const c = i * 3;
      this.base[c] = color.r * power;
      this.base[c + 1] = color.g * power;
      this.base[c + 2] = color.b * power;
    }
  }

  update(): void {
    const quiet = 1 - 0.6 * F.listen;
    for (let i = 0; i < SPARKS; i++) {
      const c = i * 3;
      if (this.life[i] <= 0) {
        this.col[c] = this.col[c + 1] = this.col[c + 2] = 0;
        continue;
      }
      this.life[i] -= F.dt;
      this.d[i] -= F.speed * F.dt;
      this.rad[i] += this.vr[i] * F.dt;
      const d = Math.max(0.5, this.d[i]);
      const k = Math.max(0, this.life[i] / this.dur[i]);
      const a = k * k * quiet;
      this.pos[c] = Math.cos(this.ang[i]) * this.rad[i] + bendX(d, F.t);
      this.pos[c + 1] = Math.sin(this.ang[i]) * this.rad[i] + bendY(d, F.t);
      this.pos[c + 2] = -d;
      this.col[c] = this.base[c] * a;
      this.col[c + 1] = this.base[c + 1] * a;
      this.col[c + 2] = this.base[c + 2] * a;
    }
    const g = this.object.geometry;
    (g.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    (g.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
  }
}

const DUST = 260;

/** Slow motes in the tunnel volume: depth cue, and the reason the stage looks alive when stopped. */
export class Dust {
  readonly object: THREE.Points;
  private pos = new Float32Array(DUST * 3);
  private col = new Float32Array(DUST * 3);
  private d0 = new Float32Array(DUST);
  private ang = new Float32Array(DUST);
  private rad = new Float32Array(DUST);
  private mat: THREE.PointsMaterial;

  constructor(tex: THREE.Texture) {
    for (let i = 0; i < DUST; i++) {
      this.d0[i] = Math.random() * TUNNEL_LEN;
      this.ang[i] = Math.random() * TAU;
      this.rad[i] = 1.4 + Math.sqrt(Math.random()) * 7;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage));
    geo.setAttribute("color", new THREE.BufferAttribute(this.col, 3).setUsage(THREE.DynamicDrawUsage));
    this.mat = new THREE.PointsMaterial({
      size: 0.15,
      map: tex,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
    this.object = new THREE.Points(geo, this.mat);
    this.object.frustumCulled = false;
  }

  update(): void {
    const travel = F.travel * 0.82;
    const power = Math.min(1, 0.4 + F.high * 0.9) * (1 - 0.5 * F.listen);
    for (let i = 0; i < DUST; i++) {
      const d = (((this.d0[i] - travel) % TUNNEL_LEN) + TUNNEL_LEN) % TUNNEL_LEN;
      const a = this.ang[i] + F.t * 0.03;
      const c = i * 3;
      this.pos[c] = Math.cos(a) * this.rad[i] + bendX(d, F.t);
      this.pos[c + 1] = Math.sin(a) * this.rad[i] + bendY(d, F.t);
      this.pos[c + 2] = -d;
      const k = smooth(7, 26, d) * (1 - smooth(TUNNEL_LEN * 0.5, TUNNEL_LEN, d)) * power;
      this.col[c] = k;
      this.col[c + 1] = 0.82 * k;
      this.col[c + 2] = 0.76 * k;
    }
    const g = this.object.geometry;
    (g.getAttribute("position") as THREE.BufferAttribute).needsUpdate = true;
    (g.getAttribute("color") as THREE.BufferAttribute).needsUpdate = true;
  }
}

// ============================================================================ voice ring + far glow

const FLAT_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * The ring at the centre of the tunnel. With a vocal loop playing it is an iridescent
 * waveform; while push-to-talk is held it turns helium-peach and breathes with the mic.
 */
export class VoiceRing {
  readonly object: THREE.Mesh;
  private mat: THREE.ShaderMaterial;
  static readonly DEPTH = 24;

  constructor() {
    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        uT: { value: 0 },
        uLevel: { value: 0 },
        uListen: { value: 0 },
        uMic: { value: 0 },
        uBands: { value: F.bands },
      },
      vertexShader: FLAT_VERT,
      fragmentShader: /* glsl */ `
        uniform float uT;
        uniform float uLevel;
        uniform float uListen;
        uniform float uMic;
        uniform float uBands[16];
        varying vec2 vUv;
        void main() {
          vec2 p = (vUv - 0.5) * 2.0;
          float r = length(p);
          float a = atan(p.x, p.y);              // 0 at the top, mirrored left/right
          float u = abs(a) / 3.14159265;
          float fi = u * 15.0;
          int i0 = int(floor(fi));
          int i1 = i0 < 15 ? i0 + 1 : 15;
          float band = mix(uBands[i0], uBands[i1], fract(fi));
          float voice = clamp(uLevel * 1.6, 0.0, 1.0);
          float amp = voice * (0.3 + band * 1.3) + uListen * uMic * 0.8;
          float wob = sin(a * 3.0 + uT * 1.3) * 0.012 + sin(a * 7.0 - uT * 0.9) * 0.008;
          float ripple = sin(a * 14.0 + uT * 9.0) * 0.03 * uListen * uMic;
          float r0 = 0.46 + wob + ripple + amp * 0.24 * (0.55 + 0.45 * sin(a * 5.0 + uT * 2.0));
          float d = abs(r - r0);
          float line = exp(-d * d / 0.00007) * 0.75 + exp(-d * d / 0.004) * 0.16;
          float d2 = abs(r - (r0 * 0.8 - amp * 0.06));
          float inner = exp(-d2 * d2 / 0.00012) * 0.3;
          float d3 = abs(r - (r0 * 1.24 + amp * 0.1));
          float outer = exp(-d3 * d3 / 0.0002) * 0.16;
          vec3 irid = 0.5 + 0.5 * cos(6.2831853 * (vec3(0.0, 0.33, 0.67) + u * 0.9 + uT * 0.07 + r * 0.8));
          irid = mix(irid, vec3(0.94, 0.55, 1.0), 0.25);
          vec3 col = mix(irid, vec3(1.0, 0.66, 0.55), uListen);
          float vis = max(voice, uListen);
          gl_FragColor = vec4(col * (line + inner + outer) * vis, 1.0);
          #include <colorspace_fragment>
        }
      `,
      ...additive,
    });
    this.object = new THREE.Mesh(new THREE.PlaneGeometry(11, 11), this.mat);
    this.object.frustumCulled = false;
  }

  update(): void {
    const u = this.mat.uniforms;
    u.uT.value = F.t;
    u.uLevel.value = F.role.vocal;
    u.uListen.value = F.listen;
    u.uMic.value = F.mic;
    const d = VoiceRing.DEPTH;
    this.object.visible = F.role.vocal > 0.01 || F.listen > 0.01;
    this.object.position.set(bendX(d, F.t), bendY(d, F.t), -d);
    const s = 1 + F.listen * 0.12;
    this.object.scale.set(s, s, 1);
  }
}

/** Soft light at the end of the tunnel, in the colour of the current chord. */
export class Halo {
  readonly object: THREE.Mesh;
  private mat: THREE.ShaderMaterial;
  static readonly DEPTH = 108;

  constructor() {
    this.mat = new THREE.ShaderMaterial({
      uniforms: { uColor: { value: new THREE.Color(GLOW) }, uPower: { value: 0.3 } },
      vertexShader: FLAT_VERT,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor;
        uniform float uPower;
        varying vec2 vUv;
        void main() {
          vec2 p = (vUv - 0.5) * 2.0;
          float r2 = dot(p, p);
          float a = exp(-r2 * 14.0) * 0.32 + exp(-r2 * 110.0) * 0.4;
          gl_FragColor = vec4(uColor * a * uPower, 1.0);
          #include <colorspace_fragment>
        }
      `,
      ...additive,
    });
    this.object = new THREE.Mesh(new THREE.PlaneGeometry(150, 150), this.mat);
    this.object.frustumCulled = false;
  }

  update(): void {
    const d = Halo.DEPTH;
    this.object.position.set(bendX(d, F.t), bendY(d, F.t), -d);
    (this.mat.uniforms.uColor.value as THREE.Color).copy(F.chord);
    const breath = 0.16 + 0.04 * Math.sin(F.t * 0.6);
    this.mat.uniforms.uPower.value = (breath + F.master * 0.4 + F.kick * 0.1) * (1 - 0.55 * F.listen);
  }
}

// ============================================================================ routing

const DRUMS = new THREE.Color(ROLE_COLOR.drums);
const PERC = new THREE.Color(ROLE_COLOR.percussion);
const SNARE = new THREE.Color("#ffd9c9");

export interface Systems {
  tunnel: Tunnel;
  shocks: Shocks;
  highway: Highway;
  slabs: Slabs;
  ribbons: Ribbons;
  sparks: Sparks;
  dust: Dust;
  voice: VoiceRing;
  halo: Halo;
  dispose(): void;
}

export function createSystems(): Systems {
  const tex = dotTexture();
  const s = {
    tunnel: new Tunnel(),
    shocks: new Shocks(),
    highway: new Highway(),
    slabs: new Slabs(),
    ribbons: new Ribbons(),
    sparks: new Sparks(tex),
    dust: new Dust(tex),
    voice: new VoiceRing(),
    halo: new Halo(),
  };
  return {
    ...s,
    dispose() {
      tex.dispose();
      for (const sys of Object.values(s)) {
        const o = sys.object as THREE.Mesh | THREE.Points;
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
      }
    },
  };
}

/** One note-on → the geometry its role owns. */
export function route(s: Systems, t: Trigger): void {
  const v = t.vel / 127;
  switch (t.role) {
    case "bass":
      s.highway.pulse(t.pitch, t.vel);
      break;
    case "chords":
      s.slabs.note(t.pitch);
      break;
    case "arp":
    case "melody":
      s.ribbons.spawn(t);
      break;
    case "drums": {
      const p = t.pitch;
      if (p === 35 || p === 36) {
        F.kick = Math.max(F.kick, 0.5 + v * 0.5);
        s.shocks.spawn(20, 0.1, 1.0, 0.46, 1.1 + v * 1.2, 0, DRUMS);
      } else if (p >= 37 && p <= 40) {
        s.shocks.spawn(31, 0.52, 1.03, 0.3, 0.9 + v, 28, SNARE);
        s.sparks.burst(8, SNARE, 0.9, 20, 40);
      } else if (p === 41 || p === 43 || p === 45 || p === 47 || p === 48 || p === 50) {
        s.shocks.spawn(26, 0.3, 0.8, 0.34, 0.7 + v * 0.8, 12, DRUMS);
      } else if (p === 49 || p === 57 || p === 52 || p === 55) {
        s.sparks.burst(34, DRUMS, 1.1, 6, 60);
        s.shocks.spawn(40, 0.7, 1.08, 0.7, 0.9, 64, DRUMS);
      } else {
        s.sparks.burst(p === 46 ? 12 : 5, DRUMS, 0.45 + v * 0.7, 8, 46);
      }
      break;
    }
    case "percussion":
      s.sparks.burst(4 + Math.round(v * 5), PERC, 0.6 + v * 0.8, 10, 52);
      if (v > 0.72) s.shocks.spawn(38, 0.78, 1.02, 0.24, 0.5 + v * 0.5, 48, PERC);
      break;
    default:
      break;
  }
}
