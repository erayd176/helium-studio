// 30 Hz telemetry lives here, outside React. The 3D stage reads it inside useFrame;
// HUD meters subscribe and write straight to the DOM.

import { useEffect, useRef } from "react";
import type { Telemetry, Trigger } from "../types";

export interface Live {
  /** performance.now() when the last frame arrived */
  t: number;
  seen: boolean;
  playing: boolean;
  bpm: number;
  bar: number;
  beat: number;
  pos: number;
  chord: string | null;
  levels: Record<string, number>;
  master: number;
  bands: Float32Array;
  duck: number;
  mic: number;
  cpu: number;
  underruns: number;
  pending: boolean;
}

export const live: Live = {
  t: 0,
  seen: false,
  playing: false,
  bpm: 120,
  bar: 0,
  beat: 0,
  pos: 0,
  chord: null,
  levels: {},
  master: 0,
  bands: new Float32Array(16),
  duck: 0,
  mic: 0,
  cpu: 0,
  underruns: 0,
  pending: false,
};

/** Note-ons waiting for the stage to pick them up (drained once per rendered frame). */
export const triggerQueue: Trigger[] = [];
const MAX_QUEUE = 256;

type Listener = (l: Live) => void;
const listeners = new Set<Listener>();

export function pushTelemetry(m: Telemetry): void {
  live.t = performance.now();
  live.seen = true;
  live.playing = m.playing;
  live.bpm = m.bpm;
  live.bar = m.bar;
  live.beat = m.beat;
  live.pos = m.pos;
  live.chord = m.chord;
  live.levels = m.levels ?? {};
  live.master = m.master ?? 0;
  const b = m.bands;
  if (b) for (let i = 0; i < 16; i++) live.bands[i] = b[i] ?? 0;
  live.duck = m.duck ?? 0;
  live.mic = m.mic ?? 0;
  live.cpu = m.cpu ?? 0;
  live.underruns = m.underruns ?? 0;
  live.pending = !!m.pending;
  const tr = m.triggers;
  if (tr && tr.length) {
    for (let i = 0; i < tr.length && triggerQueue.length < MAX_QUEUE; i++) triggerQueue.push(tr[i]);
  }
  listeners.forEach((l) => l(live));
}

export function resetLive(): void {
  live.playing = false;
  live.master = 0;
  live.levels = {};
  live.bands.fill(0);
  live.duck = 0;
  live.mic = 0;
  triggerQueue.length = 0;
  listeners.forEach((l) => l(live));
}

/** Beat position extrapolated between telemetry frames, so 60 fps motion stays smooth. */
export function livePos(now: number): number {
  if (!live.playing) return live.pos;
  const dt = Math.min(0.25, (now - live.t) / 1000);
  return live.pos + (dt * live.bpm) / 60;
}

export function onTelemetry(l: Listener): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

/** Run `fn` on every telemetry frame without re-rendering. Use it to write styles through refs. */
export function useTelemetry(fn: Listener): void {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    const off = onTelemetry((l) => ref.current(l));
    ref.current(live);
    return off;
  }, []);
}
