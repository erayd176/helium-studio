// The sound library: looking a track's sound up in the catalog, and the favourites list.

import { useSyncExternalStore } from "react";
import type { Catalog, EngineInfo, SoundEntry, SynthPatch, Track, VocalPresetInfo } from "../types";
import { engineLabel, titled } from "./theme";

const byId = new WeakMap<Catalog, Map<string, SoundEntry>>();

function index(c: Catalog): Map<string, SoundEntry> {
  let m = byId.get(c);
  if (!m) {
    m = new Map();
    for (const s of c.sounds ?? []) m.set(s.id, s);
    byId.set(c, m);
  }
  return m;
}

/** The library entry a patch came from, if it is one of the catalog's sounds. */
export function findSound(c: Catalog | null, p: SynthPatch): SoundEntry | undefined {
  if (!c) return undefined;
  const hit = index(c).get(`${p.engine}/${p.preset}`);
  if (p.engine !== "sf2") return hit;
  if (hit && (hit.sf2_program == null || hit.sf2_program === p.sf2_program)) return hit;
  return (c.sounds ?? []).find(
    (s) =>
      s.engine === "sf2" &&
      (s.sf2_program ?? null) === p.sf2_program &&
      (s.sf2_bank ?? 0) === (p.sf2_bank ?? 0) &&
      (!s.sf2_file || !p.sf2_file || s.sf2_file === p.sf2_file),
  );
}

export function engineInfo(c: Catalog | null, engine: string): EngineInfo | undefined {
  return c?.engine_info?.find((e) => e.id === engine);
}

export function engineName(c: Catalog | null, engine: string): string {
  return engineInfo(c, engine)?.name ?? titled(engineLabel(engine));
}

export function vocalPreset(c: Catalog | null, id: string): VocalPresetInfo | undefined {
  return c?.vocal_library?.find((v) => v.id === id);
}

/** What a strip calls its sound: the library name, the vocal chain, or a plain fallback. */
export function soundLabel(c: Catalog | null, t: Track): string {
  if (t.role === "vocal" || (t.patch.engine === "audio_loop" && t.vocal)) {
    const id = t.vocal?.vocal_preset ?? "dry_studio";
    return vocalPreset(c, id)?.name ?? titled(id);
  }
  if (t.patch.engine === "audio_loop") return "Audio loop";
  if (t.patch.engine === "midi_out") return "MIDI out";
  return findSound(c, t.patch)?.name ?? titled(t.patch.preset);
}

/** The arguments that put a library sound on a track. */
export function soundArgs(s: SoundEntry): Record<string, unknown> {
  const a: Record<string, unknown> = { engine: s.engine, preset: s.preset };
  if (s.engine === "sf2") {
    if (s.sf2_file != null) a.sf2_file = s.sf2_file;
    if (s.sf2_bank != null) a.sf2_bank = s.sf2_bank;
    if (s.sf2_program != null) a.sf2_program = s.sf2_program;
  }
  return a;
}

// ------------------------------------------------------------------ favourites (this browser)

const KEY = "helium.favourite-sounds";

function load(): ReadonlySet<string> {
  try {
    const raw = localStorage.getItem(KEY);
    const list: unknown = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(list) ? list.filter((x): x is string => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

let favourites: ReadonlySet<string> = load();
const subs = new Set<() => void>();

export function toggleFavourite(id: string): void {
  const next = new Set(favourites);
  if (!next.delete(id)) next.add(id);
  favourites = next;
  try {
    localStorage.setItem(KEY, JSON.stringify([...next]));
  } catch {
    // private mode: favourites last until the tab closes
  }
  subs.forEach((l) => l());
}

export function useFavourites(): ReadonlySet<string> {
  return useSyncExternalStore(
    (l) => {
      subs.add(l);
      return () => subs.delete(l);
    },
    () => favourites,
  );
}
