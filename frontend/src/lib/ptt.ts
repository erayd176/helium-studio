// Push-to-talk: hold to speak, release to send. Shared by the spacebar and the talk orb.

import { startMic } from "./mic";
import { getState, setState, toast, type PendingTake } from "./store";
import { send } from "./studio";

const MIN_HOLD_MS = 280;

let held = false;
let sent = false;
let startedAt = 0;

export function pttDown(): void {
  if (held) return;
  const { config, mic, conn, countdown } = getState();
  if (conn !== "open") {
    toast("warn", "Not connected to the studio yet.");
    return;
  }
  if (countdown && (countdown.phase === "count_in" || countdown.phase === "recording")) return;

  if (config?.mic_source === "browser" && mic !== "on") {
    // The first press only asks for the microphone; there is nothing to send yet.
    if (mic !== "starting") {
      void startMic(config.sample_rate).then((ok) => {
        if (ok) toast("success", "Microphone is on. Hold space and talk.");
      });
    }
    return;
  }

  held = true;
  sent = true;
  startedAt = performance.now();
  setState({ ptt: true });
  send({ type: "ptt", action: "start" });
}

export function pttUp(cancel = false): void {
  if (!held) return;
  held = false;
  setState({ ptt: false });
  if (!sent) return;
  sent = false;
  const tooShort = performance.now() - startedAt < MIN_HOLD_MS;
  if (cancel || tooShort) {
    send({ type: "ptt", action: "cancel" });
    // Drop the "listening" line the backend may have opened for this press.
    setState((s) => {
      const last = s.actions[s.actions.length - 1];
      return last && last.status === "listening" ? { actions: s.actions.slice(0, -1) } : {};
    });
    if (tooShort && !cancel) toast("info", "Keep space held while you talk, and let go when you are done.");
    return;
  }
  send({ type: "ptt", action: "stop" });
}

/** Make sure a microphone is live; in browser-mic mode the first press only turns it on. */
function micReady(): boolean {
  const { config, mic, conn } = getState();
  if (conn !== "open") {
    toast("warn", "Not connected to the studio yet.");
    return false;
  }
  if (config?.mic_source === "browser" && mic !== "on") {
    if (mic !== "starting") {
      void startMic(config.sample_rate).then((ok) => {
        if (ok) toast("success", "Microphone is on. Press the key again.");
      });
    }
    return false;
  }
  return true;
}

function busyRecording(): boolean {
  const c = getState().countdown;
  return !!c && (c.phase === "armed" || c.phase === "count_in" || c.phase === "recording");
}

/** Tap to talk, hands free: tap, speak, and it sends itself when you pause. Tap again to send now. */
export function talkTap(): void {
  if (held || busyRecording()) return;
  if (!getState().ptt && !micReady()) return;
  send({ type: "ptt", action: "toggle" });
}

export type TakeKind = PendingTake["kind"];

/**
 * One-key takes: count-in, then hum a melody (becomes notes), beatbox a beat (becomes drums),
 * sample one voice note (becomes an instrument) or sing a loop. With `trackId` the take
 * replaces that slot; without, it lands in a new one.
 */
/** bars = "loop" (vocals): as many bars as the loop that is playing; the studio works it out. */
export function quickTake(kind: TakeKind, bars: number | "loop", trackId?: string): void {
  if (held || busyRecording() || !micReady()) return;
  // A take only sits on the beat when the studio knows how late the sound comes back. Asked once
  // for each set of devices. A sampled note has no beat to sit on.
  if (kind !== "sample" && getState().config?.calibrated === false) {
    setState({ askCalibrate: { kind, bars, trackId } });
    return;
  }
  startTake({ kind, bars, trackId });
}

export function startTake({ kind, bars, trackId }: PendingTake): void {
  if (getState().ptt) send({ type: "ptt", action: "cancel" });
  send(trackId ? { type: "hotkey", action: kind, bars, track_id: trackId } : { type: "hotkey", action: kind, bars });
}

/** Escape: drop whatever is listening or recording. */
export function cancelAll(): void {
  const { ptt, countdown } = getState();
  if (held) pttUp(true);
  if (ptt || busyRecording() || countdown?.phase === "processing") send({ type: "hotkey", action: "cancel" });
}

export function pttHeld(): boolean {
  return held;
}
