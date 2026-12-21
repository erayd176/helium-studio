import { useStore } from "../lib/store";
import type { Countdown } from "../types";
import { CheckIcon } from "./icons";

const TITLE: Record<Countdown["mode"], string> = {
  vocal_record: "Vocal loop",
  hum_capture: "Hum a melody",
  beatbox_capture: "Beatbox a beat",
  sample_capture: "Sample your voice",
  calibrate: "Latency check",
};

const RECORDING: Record<Countdown["mode"], string> = {
  vocal_record: "Recording",
  hum_capture: "Recording. Hum or sing the line",
  beatbox_capture: "Recording. Boom for the kick, kah for the snare, ts for the hats",
  sample_capture: "Recording. Hold one steady note",
  calibrate: "Clap on each click, or just let the speakers play",
};

const PROCESSING: Record<Countdown["mode"], string> = {
  vocal_record: "Building the loop",
  hum_capture: "Turning your hum into notes",
  beatbox_capture: "Turning your beatbox into drums",
  sample_capture: "Turning your voice into an instrument",
  calibrate: "Measuring",
};

const RING = 2 * Math.PI * 86;

/** Count-in and recording take over the centre of the stage: big number, then a filling ring. */
export function CountdownOverlay() {
  const c = useStore((s) => s.countdown);
  if (!c) return null;

  const bars = `${c.bars} ${c.bars === 1 ? "bar" : "bars"}`;
  const beats = Math.max(0, Math.ceil(c.beats_left));
  // while waiting for the loop to come round: bars until the recording starts (count-in included)
  const barsToGo = Math.ceil(c.beats_left / 4 - 0.01);
  const waiting = c.phase === "armed" && barsToGo > 1;
  const barNow = Math.min(c.bars, Math.floor(c.progress * c.bars + 1e-6) + 1);
  let caption = "";
  if (c.phase === "armed") caption = waiting ? "Recording starts at the top of the loop" : "Starts on the next bar";
  else if (c.phase === "count_in") caption = c.mode === "calibrate" ? "Clicks are coming" : "Get ready";
  else if (c.phase === "recording") caption = RECORDING[c.mode] ?? "Recording";
  else if (c.phase === "processing") caption = PROCESSING[c.mode] ?? "Working on it";
  else if (c.phase === "done") caption = c.message || "Done";
  else if (c.phase === "error") caption = c.message || "The recording failed. Check the microphone and try again.";

  return (
    <div className="pointer-events-none absolute inset-0 z-20 grid place-items-center" role="status" aria-live="assertive">
      <div className="relative flex flex-col items-center text-center">
        <div
          className="absolute left-1/2 top-1/2 h-[380px] w-[380px] -translate-x-1/2 -translate-y-1/2 rounded-full"
          style={{ background: "rgba(7,6,13,0.82)", filter: "blur(30px)" }}
          aria-hidden="true"
        />
        <p className="relative m-0 text-[14px] text-mid">
          {TITLE[c.mode] ?? "Recording"}
          {c.mode !== "calibrate" && <span className="text-low">, {bars}</span>}
        </p>

        <div className="relative my-3 grid h-[200px] w-[200px] place-items-center">
          {c.phase === "count_in" && (
            <span key={beats} className="display count-pop text-[150px] font-extralight leading-none text-glow" style={{ textShadow: "0 0 60px rgba(255,160,130,0.55)" }}>
              {beats}
            </span>
          )}

          {c.phase === "armed" && !waiting && <span className="h-4 w-4 rounded-full bg-glow lamp-blink" />}
          {waiting && (
            <div className="flex flex-col items-center">
              <span key={barsToGo} className="display tnum count-pop text-[84px] font-extralight leading-none text-mid">
                {barsToGo}
              </span>
              <span className="mt-1 text-[12px] text-low">bars to go</span>
            </div>
          )}

          {(c.phase === "recording" || c.phase === "processing") && (
            <>
              <svg viewBox="0 0 200 200" className="absolute inset-0 -rotate-90" aria-hidden="true">
                <circle cx="100" cy="100" r="86" fill="none" stroke="rgba(255,255,255,0.1)" strokeWidth="3" />
                <circle
                  cx="100"
                  cy="100"
                  r="86"
                  fill="none"
                  stroke={c.phase === "recording" ? "var(--color-err)" : "var(--color-glow)"}
                  strokeWidth="4"
                  strokeLinecap="round"
                  strokeDasharray={RING}
                  strokeDashoffset={RING * (1 - Math.min(1, Math.max(0, c.progress)))}
                  style={{ transition: "stroke-dashoffset 120ms linear", filter: "drop-shadow(0 0 8px currentColor)" }}
                />
              </svg>
              {c.phase === "recording" && c.bars > 1 ? (
                <div className="flex flex-col items-center">
                  <span className="display tnum text-[64px] font-extralight leading-none text-hi">{barNow}</span>
                  <span className="mt-1 text-[12px] text-low">of {c.bars} bars</span>
                </div>
              ) : c.phase === "recording" ? (
                <div className="flex flex-col items-center">
                  <span className="display tnum text-[64px] font-extralight leading-none text-hi">{beats}</span>
                  <span className="mt-1 text-[12px] text-low">{beats === 1 ? "beat left" : "beats left"}</span>
                </div>
              ) : (
                <span className="dots text-glow" aria-hidden="true">
                  <i />
                  <i />
                  <i />
                </span>
              )}
            </>
          )}

          {c.phase === "done" && (
            <span className="count-pop grid h-20 w-20 place-items-center rounded-full border border-ok/50 bg-ok/15 text-ok">
              <CheckIcon size={34} />
            </span>
          )}
          {c.phase === "error" && (
            <span className="display count-pop grid h-20 w-20 place-items-center rounded-full border border-err/50 bg-err/15 text-[34px] text-err">!</span>
          )}
        </div>

        <p className={`relative m-0 flex max-w-[34ch] items-center gap-2 text-[15px] ${c.phase === "error" ? "text-err" : "text-hi"}`}>
          {c.phase === "recording" && <i className="lamp-blink block h-2.5 w-2.5 shrink-0 rounded-full bg-err" aria-hidden="true" />}
          {caption}
        </p>
      </div>
    </div>
  );
}
