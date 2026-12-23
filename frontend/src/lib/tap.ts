// Tap tempo: four taps on the beat set the tempo, every further tap refines it.

import { getState, setState, toast } from "./store";
import { tool } from "./studio";

const NEED = 4;
/** taps that count: the last two bars */
const KEEP = 9;
const PAUSE_MS = 2000;

let taps: number[] = [];
let timer = 0;

/** Tempo of a row of tap times, or null when there are too few. The line through all taps is
 *  used, not first to last: one sloppy tap at either end moves it far less. */
export function tapTempo(times: number[]): number | null {
  const n = times.length;
  if (n < NEED) return null;
  const mi = (n - 1) / 2;
  const mt = times.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let den = 0;
  times.forEach((t, i) => {
    num += (i - mi) * (t - mt);
    den += (i - mi) ** 2;
  });
  const bpm = Math.round(60000 / (num / den));
  return bpm >= 40 && bpm <= 220 ? bpm : null;
}

export function tap(now = performance.now()): void {
  if (getState().conn !== "open") return;
  const gap = taps.length ? now - taps[taps.length - 1] : 0;
  if (gap > PAUSE_MS) taps = [];
  taps = [...taps, now].slice(-KEEP);
  window.clearTimeout(timer);
  timer = window.setTimeout(() => {
    const few = taps.length > 1 && taps.length < NEED;
    taps = [];
    setState({ tapBpm: null });
    if (few) toast("info", "Tap four times or more, on the beat.");
  }, PAUSE_MS);
  const bpm = tapTempo(taps);
  if (bpm === null) return;
  setState({ tapBpm: bpm });
  if (bpm !== getState().song?.bpm) tool("set_session", { bpm }, { quiet: true, coalesce: "tap" });
}
