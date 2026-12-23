import { useRef } from "react";
import { useTelemetry } from "../lib/live";
import { pttDown, pttUp, talkTap } from "../lib/ptt";
import { useStore } from "../lib/store";
import { MicIcon } from "./icons";

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/**
 * Push-to-talk. Idle it is a quiet glass bead; held, it fills with a helium-peach
 * discharge that swells with your voice. Works with pointer, touch and the spacebar.
 */
export function TalkOrb() {
  const ptt = useStore((s) => s.ptt);
  const handsFree = useStore((s) => s.handsFree);
  const mic = useStore((s) => s.mic);
  const browserMic = useStore((s) => s.config?.mic_source === "browser");
  const status = useStore((s) => s.actions[s.actions.length - 1]?.status);
  const recording = useStore((s) => s.countdown?.phase === "count_in" || s.countdown?.phase === "recording");
  const btn = useRef<HTMLButtonElement>(null);
  const note = useRef<HTMLSpanElement>(null);
  const held = useRef(false);
  held.current = ptt;

  useTelemetry((l) => {
    const el = btn.current;
    if (!el) return;
    const listen = Math.max(held.current ? 1 : 0, l.duck);
    el.style.setProperty("--listen", listen.toFixed(3));
    el.style.setProperty("--mic", (listen > 0.05 ? Math.min(1, l.mic * 1.4) : 0).toFixed(3));
    const n = note.current;
    if (!n) return;
    // the note you are on, and how far beside it (the bar moves a semitone from edge to edge)
    const midi = held.current && l.voice && l.voice.clarity > 0.8 ? l.voice.midi : null;
    n.style.opacity = midi === null ? "0" : "1";
    if (midi === null) return;
    const near = Math.round(midi);
    const text = NAMES[((near % 12) + 12) % 12] + (Math.floor(near / 12) - 1);
    if (n.firstChild!.nodeValue !== text) n.firstChild!.nodeValue = text;
    n.style.setProperty("--off", (midi - near).toFixed(2));
  });

  const busy = !ptt && (status === "thinking" || status === "acting");
  const needsMic = browserMic && mic !== "on";

  let label = "Hold space to talk";
  if (recording) label = "Talk is paused while recording";
  else if (ptt && handsFree) label = "Listening. Pause and it sends";
  else if (ptt) label = "Listening. Let go to send";
  else if (mic === "starting") label = "Waiting for the microphone";
  else if (needsMic && mic === "denied") label = "Microphone is blocked";
  else if (needsMic) label = "Press space to turn on the mic";
  else if (status === "thinking") label = "Helium is thinking";
  else if (status === "acting") label = "Changing the loop";

  return (
    <div className="pointer-events-auto flex flex-col items-center gap-2">
      <button
        ref={btn}
        type="button"
        className="orb"
        aria-label={needsMic ? "Turn on the microphone" : "Hold to talk"}
        aria-pressed={ptt}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          if (handsFree) {
            talkTap(); // already listening hands free: a tap sends it now
            return;
          }
          e.currentTarget.setPointerCapture(e.pointerId);
          pttDown();
        }}
        onPointerUp={() => pttUp()}
        onPointerCancel={() => pttUp(true)}
        onContextMenu={(e) => e.preventDefault()}
      >
        <span className="orb-ring" />
        <span className="orb-body" />
        {busy && <span className="orb-spin" />}
        <MicIcon size={24} className={`relative ${ptt ? "text-[#2a1420]" : "text-hi"}`} style={{ transition: "color .15s" }} />
        <span ref={note} className="orb-note" aria-hidden="true">
          {"A3"}
          <i />
        </span>
      </button>
      <p className="m-0 h-[18px] text-[13px] text-mid" aria-live="polite">
        {label}
      </p>
    </div>
  );
}
