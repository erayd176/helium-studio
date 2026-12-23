// One connection to the studio backend (or the in-browser mock), shared by the whole app.

import type { AiAction, ClientMsg, Countdown, ServerMsg, SongState, Track } from "../types";
import { pushTelemetry, resetLive } from "./live";
import { getState, setState, toast } from "./store";

export interface Link {
  send(msg: ClientMsg): void;
  sendBinary(buf: ArrayBufferLike): void;
  close(): void;
}

const MAX_ACTIONS = 60;
const openListeners = new Set<() => void>();
let link: Link | null = null;
let countdownTimer = 0;

export const IS_MOCK = new URLSearchParams(location.search).has("mock");

/** Called every time the socket (re)opens: the mic uses it to re-announce its format. */
export function onStudioOpen(fn: () => void): () => void {
  openListeners.add(fn);
  return () => openListeners.delete(fn);
}

function upsertAction(a: AiAction): void {
  setState((s) => {
    const i = s.actions.findIndex((x) => x.id === a.id);
    if (i >= 0) {
      const next = s.actions.slice();
      next[i] = a;
      return { actions: next };
    }
    return { actions: [...s.actions, a].slice(-MAX_ACTIONS) };
  });
}

// Every `state` message carries the whole song. Tracks (and their note lists) that did not
// change keep their old object identity, so a fader or knob drag re-renders one strip, not all.
const seenTracks = new Map<string, { rest: string; notes: string; track: Track }>();
let seenProgression = "";
let seenScenes = "";

function shareSong(prev: SongState | null, next: SongState): SongState {
  const tracks: Record<string, Track> = {};
  const alive = new Set<string>();
  for (const [id, t] of Object.entries(next.tracks ?? {})) {
    alive.add(id);
    const { notes, ...restObj } = t;
    const rest = JSON.stringify(restObj);
    const notesJson = JSON.stringify(notes ?? []);
    const old = seenTracks.get(id);
    if (old && old.rest === rest && old.notes === notesJson) {
      tracks[id] = old.track;
      continue;
    }
    const track: Track = old && old.notes === notesJson ? { ...t, notes: old.track.notes } : { ...t, notes: notes ?? [] };
    seenTracks.set(id, { rest, notes: notesJson, track });
    tracks[id] = track;
  }
  for (const id of seenTracks.keys()) if (!alive.has(id)) seenTracks.delete(id);

  const out: SongState = { ...next, tracks, scenes: next.scenes ?? [], scene: next.scene ?? null };
  const prog = JSON.stringify(next.progression ?? []);
  if (prev && prog === seenProgression) out.progression = prev.progression;
  seenProgression = prog;
  const scenes = JSON.stringify(out.scenes);
  if (prev && scenes === seenScenes) out.scenes = prev.scenes;
  seenScenes = scenes;
  return out;
}

function setCountdown(c: Countdown): void {
  window.clearTimeout(countdownTimer);
  setState({ countdown: c });
  if (c.phase === "done" || c.phase === "error") {
    countdownTimer = window.setTimeout(
      () => {
        if (getState().countdown === c) setState({ countdown: null });
      },
      c.phase === "error" ? 3200 : 1500,
    );
  }
}

export function handleServerMessage(msg: ServerMsg): void {
  switch (msg.type) {
    case "telemetry":
      pushTelemetry(msg);
      break;
    case "state":
      setState((s) => ({ song: shareSong(s.song, msg.song), rev: msg.rev, canUndo: msg.can_undo, canRedo: msg.can_redo }));
      break;
    case "ai_action":
      upsertAction(msg);
      break;
    case "hello":
      setState((s) => ({
        version: msg.version,
        config: msg.config,
        catalog: msg.catalog,
        devices: msg.devices ?? { inputs: [], outputs: [] },
        sessions: msg.sessions ?? [],
        // the studio remembers recent commands and the undo timeline across reloads
        actions: msg.actions ? msg.actions.slice(-MAX_ACTIONS) : s.actions,
        history: msg.history ? (msg.history.entries ?? []) : s.history,
        historyIndex: msg.history ? (msg.history.index ?? 0) : s.historyIndex,
        midi: msg.midi ?? s.midi,
        exports: msg.files ?? s.exports,
      }));
      break;
    case "history":
      setState({ history: msg.entries ?? [], historyIndex: msg.index ?? 0 });
      break;
    case "config":
      setState({ config: msg.config });
      break;
    case "midi":
      setState({ midi: msg });
      break;
    case "key_result":
      setState({ keyResult: { ok: msg.ok, message: msg.message } });
      if (msg.ok) toast("success", msg.message);
      break;
    case "countdown":
      setCountdown(msg);
      break;
    case "toast":
      toast(msg.level, msg.message);
      break;
    case "export":
      setState((s) => ({ exports: msg.files ?? [], exportsRev: s.exportsRev + 1 }));
      break;
    case "ptt_state":
      setState({ ptt: msg.on, handsFree: msg.on && msg.hands_free });
      break;
    case "ai_cancel":
      setState((s) => ({ actions: s.actions.filter((a) => a.id !== msg.id) }));
      break;
    case "sessions":
      setState({ sessions: msg.names ?? [] });
      break;
  }
}

class SocketLink implements Link {
  private ws: WebSocket | null = null;
  private attempts = 0;
  private timer = 0;
  private dead = false;

  constructor() {
    this.open();
  }

  private open(): void {
    if (this.dead) return;
    setState({ conn: "connecting" });
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    this.ws = ws;
    ws.onopen = () => {
      this.attempts = 0;
      setState({ conn: "open" });
      openListeners.forEach((l) => l());
    };
    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      try {
        handleServerMessage(JSON.parse(ev.data) as ServerMsg);
      } catch (err) {
        console.warn("bad studio message", err);
      }
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      resetLive();
      setState({ conn: "closed", ptt: false, handsFree: false });
      if (this.dead) return;
      const delay = Math.min(4000, 400 * 2 ** this.attempts++);
      this.timer = window.setTimeout(() => this.open(), delay);
    };
    ws.onerror = () => ws.close();
  }

  send(msg: ClientMsg): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  sendBinary(buf: ArrayBufferLike): void {
    const ws = this.ws;
    // Mic frames are disposable: never let them pile up behind a stalled socket.
    if (ws?.readyState === WebSocket.OPEN && ws.bufferedAmount < 1_000_000) ws.send(buf as ArrayBuffer);
  }

  close(): void {
    this.dead = true;
    window.clearTimeout(this.timer);
    this.ws?.close();
  }
}

export function connectStudio(): () => void {
  let cancelled = false;
  if (IS_MOCK) {
    setState({ mock: true });
    void import("./mock").then(({ MockLink }) => {
      if (cancelled) return;
      link = new MockLink(handleServerMessage);
      setState({ conn: "open" });
      openListeners.forEach((l) => l());
    });
  } else {
    link = new SocketLink();
  }
  return () => {
    cancelled = true;
    link?.close();
    link = null;
  };
}

export function send(msg: ClientMsg): void {
  link?.send(msg);
}

export function sendBinary(buf: ArrayBufferLike): void {
  link?.sendBinary(buf);
}

export interface ToolOpts {
  /** keep it out of the command feed (slider drags, auditioning) */
  quiet?: boolean;
  /** repeats with the same key become one undo step */
  coalesce?: string;
  /** apply a sound change right away instead of on the next bar */
  now?: boolean;
}

/** Call a studio tool from the UI: the same tools Helium uses. */
export function tool(name: string, args: Record<string, unknown>, opts: ToolOpts = {}): void {
  send({ type: "tool", name, args, ...opts });
}

/** While stopped nothing is heard after a sound change, so ask for a short audition. */
export function previewIfStopped(trackId: string): void {
  if (!getState().song?.playing) send({ type: "preview", track_id: trackId });
}
