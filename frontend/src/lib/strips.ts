// The order of the channel strips, top to bottom: the band, what came from your mouth as notes,
// then sung loops. The number of a strip is what M+1, S+1 and a MIDI fader 1 mean
// (backend/studio.py, _strip).

import type { SongState, Track } from "../types";
import { getState } from "./store";
import { send } from "./studio";

export interface Groups {
  band: Track[];
  hummed: Track[];
  voice: Track[];
}

export function groupTracks(song: SongState | null | undefined): Groups {
  const all = song ? Object.values(song.tracks) : [];
  return {
    band: all.filter((t) => t.role !== "vocal" && !t.origin),
    hummed: all.filter((t) => t.role !== "vocal" && !!t.origin),
    voice: all.filter((t) => t.role === "vocal"),
  };
}

export function stripNumber(n: number): Track | undefined {
  const { band, hummed, voice } = groupTracks(getState().song);
  return [...band, ...hummed, ...voice][n - 1];
}

export function toggleStrip(n: number, what: "mute" | "solo"): void {
  const t = stripNumber(n);
  if (t) send({ type: "mix", track_id: t.id, ...(what === "mute" ? { muted: !t.muted } : { solo: !t.solo }) });
}
