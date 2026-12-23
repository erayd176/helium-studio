import { useSyncExternalStore } from "react";
import type { AiAction, Catalog, Countdown, DeviceInfo, ExportFile, HistoryEntry, MidiMsg, SongState, StudioConfig, ToastLevel } from "../types";

export interface ToastItem {
  id: number;
  level: ToastLevel;
  message: string;
}

export type ConnState = "connecting" | "open" | "closed";
export type MicState = "off" | "starting" | "on" | "denied";
/** What the sound browser is open for: a new track, or another sound for an existing one. */
export type BrowserTarget = { mode: "add" } | { mode: "swap"; trackId: string };

/** A take that waits while the studio asks whether to measure the recording delay first. */
export interface PendingTake {
  kind: "hum" | "vocal" | "beatbox" | "sample";
  bars: number | "loop";
  trackId?: string;
}

export interface AppState {
  conn: ConnState;
  mock: boolean;
  version: string;
  config: StudioConfig | null;
  catalog: Catalog | null;
  devices: { inputs: DeviceInfo[]; outputs: DeviceInfo[] };
  sessions: string[];
  song: SongState | null;
  rev: number;
  canUndo: boolean;
  canRedo: boolean;
  actions: AiAction[];
  /** the undo timeline: history[0..historyIndex) is applied, the rest was undone */
  history: HistoryEntry[];
  historyIndex: number;
  browser: BrowserTarget | null;
  countdown: Countdown | null;
  toasts: ToastItem[];
  exports: ExportFile[];
  exportsRev: number;
  ptt: boolean;
  /** talk was started by tap (T / global hotkey): it sends by itself after a pause */
  handsFree: boolean;
  mic: MicState;
  midi: Omit<MidiMsg, "type">;
  /** what the studio said about the key that was just typed in */
  keyResult: { ok: boolean; message: string } | null;
  askCalibrate: PendingTake | null;
  /** the list of all keys is open */
  keysOpen: boolean;
  /** tempo of the running tap, shown until the studio has it */
  tapBpm: number | null;
}

let state: AppState = {
  conn: "connecting",
  mock: false,
  version: "",
  config: null,
  catalog: null,
  devices: { inputs: [], outputs: [] },
  sessions: [],
  song: null,
  rev: 0,
  canUndo: false,
  canRedo: false,
  actions: [],
  history: [],
  historyIndex: 0,
  browser: null,
  countdown: null,
  toasts: [],
  exports: [],
  exportsRev: 0,
  ptt: false,
  handsFree: false,
  mic: "off",
  midi: { inputs: [], map: {}, learning: null, armed: null },
  keyResult: null,
  askCalibrate: null,
  keysOpen: false,
  tapBpm: null,
};

const listeners = new Set<() => void>();

export function getState(): AppState {
  return state;
}

export function setState(patch: Partial<AppState> | ((s: AppState) => Partial<AppState>)): void {
  const p = typeof patch === "function" ? patch(state) : patch;
  state = { ...state, ...p };
  listeners.forEach((l) => l());
}

function subscribe(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

/** Select a slice. Selectors must return a stable reference (a field, not a fresh object). */
export function useStore<T>(selector: (s: AppState) => T): T {
  return useSyncExternalStore(subscribe, () => selector(state));
}

let toastSeq = 1;

export function toast(level: ToastLevel, message: string): void {
  const id = toastSeq++;
  setState((s) => ({ toasts: [...s.toasts.slice(-3), { id, level, message }] }));
  window.setTimeout(() => dismissToast(id), level === "error" ? 8000 : level === "warn" ? 6000 : 4200);
}

export function dismissToast(id: number): void {
  setState((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) }));
}
