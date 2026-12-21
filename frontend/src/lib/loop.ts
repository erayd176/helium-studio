// How long the loop that is playing is. The studio decides this itself when a take is armed
// (backend/ai/tools.py, loop_bars); this copy only labels the menu and drives the demo mode.

import type { SongState } from "../types";

export const MAX_VOCAL_BARS = 16;

const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);

/** Bars until every part you hear is back at its start: the longest part when the lengths are
 *  1, 2, 4, 8 and 16. 0 when nothing is playing. */
export function loopBars(song: SongState | null | undefined, excludeId = ""): number {
  if (!song) return 0;
  let heard = Object.values(song.tracks).filter((t) => t.id !== excludeId && (t.notes.length > 0 || !!t.audio_clip_path) && !t.muted);
  const soloed = heard.filter((t) => t.solo);
  if (soloed.length) heard = soloed;
  if (!heard.length) return 0;
  const lengths = heard.map((t) => Math.max(1, Math.round(t.length_bars)));
  const cycle = lengths.reduce((n, len) => (n * len) / gcd(n, len), 1);
  return cycle <= MAX_VOCAL_BARS ? cycle : Math.min(MAX_VOCAL_BARS, Math.max(...lengths));
}
