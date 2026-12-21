// Shared constants + the per-frame "conductor" state every stage system reads.

import * as THREE from "three";
import { live, livePos, triggerQueue } from "../lib/live";
import { getState } from "../lib/store";
import { chordColor, GLOW } from "../lib/theme";
import type { Trigger } from "../types";

export const R = 9; // tunnel radius
export const SPACING = 4; // distance between rings
export const UNITS_PER_BEAT = 8; // two rings pass per beat
export const RING_COUNT = 30;
export const TUNNEL_LEN = RING_COUNT * SPACING;
export const IDLE_SPEED = 2.4;

/** The tunnel snakes more the deeper you look. Mirrored in GLSL (see BEND_GLSL). */
export function bendX(d: number, t: number): number {
  const s = d / 120;
  return Math.sin(t * 0.21 + d * 0.021) * 10 * s * s;
}
export function bendY(d: number, t: number): number {
  const s = d / 120;
  return Math.cos(t * 0.17 + d * 0.017) * 6 * s * s;
}

export const BEND_GLSL = /* glsl */ `
  vec2 bend(float d, float t) {
    float s = d / 120.0;
    return vec2(sin(t * 0.21 + d * 0.021) * 10.0, cos(t * 0.17 + d * 0.017) * 6.0) * s * s;
  }
`;

export interface Frame {
  t: number;
  dt: number;
  travel: number;
  speed: number;
  beatPhase: number;
  playing: boolean;
  bands: Float32Array;
  bass: number;
  mid: number;
  high: number;
  master: number;
  listen: number;
  mic: number;
  kick: number;
  chord: THREE.Color;
  role: Record<string, number>;
}

export const F: Frame = {
  t: 0,
  dt: 0,
  travel: 0,
  speed: IDLE_SPEED,
  beatPhase: 0,
  playing: false,
  bands: new Float32Array(16),
  bass: 0,
  mid: 0,
  high: 0,
  master: 0,
  listen: 0,
  mic: 0,
  kick: 0,
  chord: new THREE.Color(GLOW),
  role: { bass: 0, chords: 0, arp: 0, melody: 0, drums: 0, percussion: 0, vocal: 0 },
};

const chordTarget = new THREE.Color(GLOW);
const ROLES = ["bass", "chords", "arp", "melody", "drums", "percussion", "vocal"];

function ease(rate: number, dt: number): number {
  return 1 - Math.exp(-rate * dt);
}

/** Advance the shared frame state and hand every queued note-on to `onTrigger`. */
export function conduct(dtRaw: number, onTrigger: (t: Trigger) => void): void {
  const now = performance.now();
  const dt = Math.min(0.05, dtRaw);
  const fresh = live.seen && now - live.t < 600;
  const playing = fresh && live.playing;

  F.dt = dt;
  F.t += dt;
  F.playing = playing;

  // --- energies
  let bass = 0;
  let mid = 0;
  let high = 0;
  for (let i = 0; i < 16; i++) {
    const target = fresh ? live.bands[i] : 0;
    const cur = F.bands[i];
    F.bands[i] = cur + (target - cur) * ease(target > cur ? 34 : 9, dt);
    if (i < 3) bass += F.bands[i];
    else if (i >= 5 && i < 10) mid += F.bands[i];
    else if (i >= 11) high += F.bands[i];
  }
  F.bass = bass / 3;
  F.mid = mid / 5;
  F.high = high / 5;
  F.master += ((fresh ? live.master : 0) - F.master) * ease(14, dt);
  // the local key state leads, so the stage reacts before the backend's duck ramps in
  const listening = Math.max(fresh ? live.duck : 0, getState().ptt ? 1 : 0);
  F.listen += (listening - F.listen) * ease(9, dt);
  F.mic += ((fresh ? live.mic : 0) - F.mic) * ease(22, dt);
  F.kick *= Math.exp(-dt * 7);

  // --- per-role level (max over that role's tracks)
  const tracks = getState().song?.tracks;
  for (let i = 0; i < ROLES.length; i++) F.role[ROLES[i]] *= Math.exp(-dt * 10);
  if (fresh && tracks) {
    for (const id in live.levels) {
      const role = tracks[id]?.role;
      if (role && live.levels[id] > F.role[role]) F.role[role] = live.levels[id];
    }
  }

  // --- forward motion, phase-locked to the beat while playing
  const targetSpeed = (playing ? (live.bpm / 60) * UNITS_PER_BEAT : IDLE_SPEED) * (1 - 0.55 * F.listen);
  F.speed += (targetSpeed - F.speed) * ease(3.2, dt);
  F.travel += F.speed * dt;
  const pos = livePos(now);
  F.beatPhase = playing ? pos - Math.floor(pos) : 0;
  if (playing && F.listen < 0.04) {
    let err = (pos * UNITS_PER_BEAT - F.travel) % SPACING;
    if (err > SPACING / 2) err -= SPACING;
    else if (err < -SPACING / 2) err += SPACING;
    F.travel += err * ease(5, dt);
  }

  // --- harmony colour
  chordTarget.set(playing && live.chord ? chordColor(live.chord) : GLOW);
  F.chord.lerp(chordTarget, ease(4, dt));

  // --- note-ons
  if (triggerQueue.length) {
    for (let i = 0; i < triggerQueue.length; i++) onTrigger(triggerQueue[i]);
    triggerQueue.length = 0;
  }
}

/** Write a column-major basis + position straight into an instance matrix array. */
export function writeBasis(
  out: Float32Array,
  i: number,
  xx: number, xy: number, xz: number,
  yx: number, yy: number, yz: number,
  zx: number, zy: number, zz: number,
  px: number, py: number, pz: number,
): void {
  const o = i * 16;
  out[o] = xx; out[o + 1] = xy; out[o + 2] = xz; out[o + 3] = 0;
  out[o + 4] = yx; out[o + 5] = yy; out[o + 6] = yz; out[o + 7] = 0;
  out[o + 8] = zx; out[o + 9] = zy; out[o + 10] = zz; out[o + 11] = 0;
  out[o + 12] = px; out[o + 13] = py; out[o + 14] = pz; out[o + 15] = 1;
}

export function hideInstance(out: Float32Array, i: number): void {
  const o = i * 16;
  out.fill(0, o, o + 15);
  out[o + 15] = 1;
}
