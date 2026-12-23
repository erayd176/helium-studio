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

/** What was just sent and may not have come back yet, so that a quick double press counts twice. */
const sent = new Map<string, { value: boolean; at: number }>();

export function toggleStrip(n: number, what: "mute" | "solo"): void {
  const t = stripNumber(n);
  if (!t) return;
  const now = performance.now();
  const last = sent.get(`${what}:${t.id}`);
  const was = last && now - last.at < 400 ? last.value : what === "mute" ? t.muted : t.solo;
  sent.set(`${what}:${t.id}`, { value: !was, at: now });
  send({ type: "mix", track_id: t.id, ...(what === "mute" ? { muted: !was } : { solo: !was }) });
}
