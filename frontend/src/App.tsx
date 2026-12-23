import { useEffect, useState } from "react";
import { CommandFeed, PromptBox, focusPrompt } from "./components/CommandHUD";
import { CalibrateAsk } from "./components/CalibrateAsk";
import { CountdownOverlay } from "./components/CountdownOverlay";
import { EmptyState } from "./components/EmptyState";
import { FeedIcon, TracksIcon } from "./components/icons";
import { Key, KeysHelp } from "./components/KeysHelp";
import { Mixer } from "./components/Mixer";
import { Banners, Toasts } from "./components/Notices";
import { SoundBrowser } from "./components/SoundBrowser";
import Stage3D from "./components/Stage3D";
import { TalkOrb } from "./components/TalkOrb";
import { TopBar } from "./components/TopBar";
import { useMediaQuery } from "./hooks/useMediaQuery";
import { useStudioWS } from "./hooks/useStudioWS";
import { stopMic } from "./lib/mic";
import { cancelAll, pttDown, pttUp, quickTake, talkTap } from "./lib/ptt";
import { sceneKey } from "./lib/scenes";
import { getState, setState, toast, useStore } from "./lib/store";
import { toggleStrip } from "./lib/strips";
import { tap } from "./lib/tap";

type Sheet = "tracks" | "feed" | null;

const NOT_TEXT = new Set(["range", "checkbox", "radio", "button", "submit"]);

/** True while the keyboard belongs to a text field. A slider that kept focus after a drag
 *  does not count: space must still talk and the one-key takes must still work. */
function isTyping(el: EventTarget | null): boolean {
  const t = el as HTMLElement | null;
  if (!t || !t.tagName) return false;
  if (t.tagName === "INPUT") return !NOT_TEXT.has((t as HTMLInputElement).type);
  return t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable;
}

/**
 * Global keys. Voice: hold space = talk, T = tap to talk hands free. Takes, each into a new
 * track: H = hum a melody, B = beatbox a beat, V = sing a loop (shift doubles the length).
 * 1-8 = launch a scene, shift+1-8 = save one, M or S held + 1-9 = mute or solo that strip.
 * R = record the performance, G = tap tempo, C = metronome. Esc = cancel. Also / or Enter = type,
 * P = play/stop, Ctrl/Cmd+Z = undo, ? = the whole list. Single keys stay quiet while a menu or dialog has focus.
 */
function useStudioKeys(send: ReturnType<typeof useStudioWS>["send"]) {
  useEffect(() => {
    let strip: "mute" | "solo" | null = null; // M or S is down: the next digit names a strip
    const down = (e: KeyboardEvent) => {
      const typing = isTyping(e.target);
      const mod = e.metaKey || e.ctrlKey;
      if (e.code === "Space" && !typing && !mod && !e.altKey) {
        e.preventDefault(); // also stops a focused button from "clicking"
        if (!e.repeat) pttDown();
        return;
      }
      if (typing) return;
      const overlay = !!(e.target as HTMLElement).closest?.("[role='dialog'], [role='menu']");
      if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        send({ type: e.shiftKey ? "redo" : "undo" });
      } else if (mod && e.key.toLowerCase() === "y") {
        e.preventDefault();
        send({ type: "redo" });
      } else if (!mod && !e.altKey && e.key === "/") {
        e.preventDefault();
        focusPrompt();
      } else if (!mod && e.key === "Enter" && !(e.target as HTMLElement).closest?.("button, a, [role='button'], [role='dialog']")) {
        e.preventDefault();
        focusPrompt();
      } else if (e.key === "Escape") {
        if (!overlay) cancelAll();
      } else if (e.altKey && !mod && !overlay && e.code === "KeyV") {
        // e.code: with alt held, e.key is a symbol on some layouts
        e.preventDefault();
        if (!e.repeat) quickTake("vocal", "loop");
      } else if (mod || e.altKey || overlay) {
        return;
      } else if (e.key.toLowerCase() === "p") {
        send({ type: "transport", action: "toggle" });
      } else if (e.repeat) {
        return;
      } else if (e.key.toLowerCase() === "t") {
        e.preventDefault();
        talkTap();
      } else if (e.key.toLowerCase() === "h") {
        e.preventDefault();
        quickTake("hum", e.shiftKey ? 4 : 2);
      } else if (e.key.toLowerCase() === "b") {
        e.preventDefault();
        quickTake("beatbox", e.shiftKey ? 4 : 2);
      } else if (e.key.toLowerCase() === "v") {
        e.preventDefault();
        quickTake("vocal", e.shiftKey ? 8 : 4);
      } else if (e.key.toLowerCase() === "m") {
        strip = "mute";
      } else if (e.key.toLowerCase() === "s") {
        strip = "solo";
      } else if (e.key.toLowerCase() === "r") {
        send({ type: "hotkey", action: "record" });
      } else if (e.key.toLowerCase() === "g") {
        tap();
      } else if (e.key.toLowerCase() === "c") {
        const on = !getState().config?.metronome;
        send({ type: "hotkey", action: "metronome" }); // the studio flips it: a quick double press counts twice
        toast("info", on ? "Metronome on. It stays out of live recordings, C turns it off." : "Metronome off.");
      } else if (e.key === "?") {
        e.preventDefault();
        setState({ keysOpen: true });
      } else if (strip && /^Digit[1-9]$/.test(e.code)) {
        e.preventDefault();
        toggleStrip(Number(e.code.slice(5)), strip);
      } else if (/^Digit[1-8]$/.test(e.code)) {
        // e.code, not e.key: with shift held the key is "!" or "@", and it differs per layout
        e.preventDefault();
        sceneKey(Number(e.code.slice(5)), e.shiftKey);
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        if (!isTyping(e.target)) e.preventDefault();
        pttUp();
      }
      const k = e.key.toLowerCase();
      if ((k === "m" && strip === "mute") || (k === "s" && strip === "solo")) strip = null;
    };
    const drop = () => {
      strip = null;
      pttUp(true);
    };
    const hidden = () => {
      if (document.hidden) drop();
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", drop);
    document.addEventListener("visibilitychange", hidden);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", drop);
      document.removeEventListener("visibilitychange", hidden);
    };
  }, [send]);
}

function Hints() {
  return (
    <p className="m-0 flex max-w-[452px] flex-wrap items-center justify-center gap-x-4 gap-y-1.5 whitespace-nowrap text-[12px] text-low">
      <span className="flex items-center gap-1.5" title="Hold space, say what you want, let go">
        <Key>space</Key> hold to talk
      </span>
      <span className="flex items-center gap-1.5" title="Tap T, talk, and it sends when you pause. Hands stay free.">
        <Key>T</Key> tap to talk
      </span>
      <span className="flex items-center gap-1.5" title="Count-in, then hum 2 bars: it becomes notes on a new track. Shift+H for 4 bars.">
        <Key>H</Key> hum a melody
      </span>
      <span className="flex items-center gap-1.5" title="Count-in, then beatbox 2 bars: it becomes a drum track. Shift+B for 4 bars.">
        <Key>B</Key> beatbox a beat
      </span>
      <span className="flex items-center gap-1.5" title="Count-in, then sing a 4 bar loop on a new track. Shift+V for 8 bars, Alt+V for as long as the loop that is playing.">
        <Key>V</Key> sing a loop
      </span>
      <span className="flex items-center gap-1.5" title="1 to 8 launch a scene. With shift, save what is playing as that scene.">
        <Key>1–8</Key> scenes
      </span>
      <span className="flex items-center gap-1.5" title="Records what the room hears to a WAV, from the next bar">
        <Key>R</Key> record live
      </span>
      <button
        type="button"
        className="pointer-events-auto flex items-center gap-1.5 border-none bg-transparent p-0 text-[12px] text-low transition-colors hover:text-glow"
        onClick={() => setState({ keysOpen: true })}
      >
        <Key>?</Key> all keys
      </button>
    </p>
  );
}

/** Small screens: one line about the latest command, so the feed can stay closed. */
function LastLine() {
  const a = useStore((s) => s.actions[s.actions.length - 1]);
  const [show, setShow] = useState(false);
  useEffect(() => {
    if (!a) return;
    setShow(true);
    if (a.status !== "done" && a.status !== "error") return;
    const t = window.setTimeout(() => setShow(false), 7000);
    return () => window.clearTimeout(t);
  }, [a]);
  if (!a || !show) return null;
  const last = a.tool_calls[a.tool_calls.length - 1];
  const text = a.status === "error" ? a.error || "That command failed." : a.reply || last?.result || (a.transcript ? `“${a.transcript}”` : "");
  if (!text) return null;
  return (
    <p className={`glass pop-in m-0 max-w-full truncate rounded-full px-4 py-1.5 text-[12.5px] ${a.status === "error" ? "text-err" : "text-mid"}`}>
      {text}
    </p>
  );
}

function SheetButton({ kind, sheet, setSheet, count }: { kind: "tracks" | "feed"; sheet: Sheet; setSheet: (s: Sheet) => void; count?: number }) {
  const on = sheet === kind;
  return (
    <button
      type="button"
      className={`glass pointer-events-auto relative mb-[26px] grid h-12 w-12 place-items-center rounded-full transition-colors ${on ? "border-glow/60 text-glow" : "text-mid hover:text-hi"}`}
      aria-label={kind === "tracks" ? "Tracks" : "Command feed"}
      aria-pressed={on}
      onClick={() => setSheet(on ? null : kind)}
    >
      {kind === "tracks" ? <TracksIcon size={20} /> : <FeedIcon size={20} />}
      {count ? (
        <span className="tnum absolute -right-1 -top-1 grid h-[18px] min-w-[18px] place-items-center rounded-full bg-white/20 px-1 text-[10.5px] font-semibold text-hi backdrop-blur">
          {count}
        </span>
      ) : null}
    </button>
  );
}

export default function App() {
  const { send } = useStudioWS();
  useStudioKeys(send);

  const wide = useMediaQuery("(min-width: 1280px)");
  const narrow = useMediaQuery("(max-width: 767px)");
  const trackCount = useStore((s) => (s.song ? Object.keys(s.song.tracks).length : 0));
  const ready = useStore((s) => s.song !== null);
  const recording = useStore((s) => s.countdown !== null);
  const micSource = useStore((s) => s.config?.mic_source);
  const [sheet, setSheet] = useState<Sheet>(null);

  useEffect(() => {
    if (micSource === "studio") stopMic();
  }, [micSource]);
  useEffect(() => {
    if (wide) setSheet(null);
  }, [wide]);

  const showEmpty = ready && trackCount === 0 && !recording && !sheet;

  return (
    <div className="fixed inset-0 overflow-hidden bg-ink">
      <Stage3D />
      <div className="vignette absolute inset-0" />

      <TopBar compact={!wide} narrow={narrow} />
      <Banners />
      <Toasts />
      <CountdownOverlay />
      <SoundBrowser />
      <CalibrateAsk />
      <KeysHelp />

      {wide ? (
        <>
          {/* anchored at the top: opening a track's inspector grows the panel downward,
              so the strip you clicked never moves away from the pointer */}
          <div className="pointer-events-none absolute left-5 z-10" style={{ top: "calc(var(--safe-t) + 88px)" }}>
            <Mixer />
          </div>
          <div className="pointer-events-none absolute bottom-5 right-5 z-10">
            <CommandFeed />
          </div>
        </>
      ) : (
        sheet && (
          <div className="pop-in pointer-events-none absolute inset-x-3 z-20 mx-auto max-w-[520px]" style={{ bottom: "calc(var(--safe-b) + 208px)" }}>
            {sheet === "tracks" ? <Mixer sheet /> : <CommandFeed sheet />}
          </div>
        )
      )}

      {showEmpty && (
        <div className="pointer-events-none absolute inset-x-3 z-10" style={{ bottom: `calc(var(--safe-b) + ${wide ? 268 : 216}px)` }}>
          <EmptyState />
        </div>
      )}

      <div
        className="pointer-events-none absolute bottom-0 left-1/2 z-10 flex w-full max-w-[468px] -translate-x-1/2 flex-col items-center gap-3 px-3"
        style={{ paddingBottom: "calc(var(--safe-b) + 18px)" }}
      >
        {!wide && !sheet && !showEmpty && <LastLine />}
        <div className="flex w-full items-end justify-center gap-7">
          {!wide && <SheetButton kind="tracks" sheet={sheet} setSheet={setSheet} count={trackCount} />}
          <TalkOrb />
          {!wide && <SheetButton kind="feed" sheet={sheet} setSheet={setSheet} />}
        </div>
        <PromptBox />
        {wide && <Hints />}
      </div>
    </div>
  );
}
