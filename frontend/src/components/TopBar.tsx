import { useEffect, useRef, useState } from "react";
import { useTelemetry } from "../lib/live";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { chordColor } from "../lib/theme";
import type { ChordSlot } from "../types";
import { ExportBody, ExportMenu } from "./ExportMenu";
import { MoreIcon, PlayIcon, RedoIcon, StopIcon, UndoIcon } from "./icons";
import { Popover } from "./Popover";
import { Scenes } from "./Scenes";
import { SessionBody, SessionMenu } from "./SessionMenu";
import { SettingsBody, SettingsPanel } from "./SettingsPanel";

function Brand({ compact }: { compact: boolean }) {
  return (
    <div className="flex items-center gap-3">
      {/* periodic-table tile: helium, element 2 */}
      <div
        className="relative grid h-10 w-10 shrink-0 place-items-center rounded-[12px] border border-white/15 bg-white/[0.04]"
        style={{ boxShadow: "inset 0 0 18px rgba(255,177,153,0.22), 0 0 22px -6px rgba(255,177,153,0.5)" }}
        aria-hidden="true"
      >
        <span className="display text-[15px] font-normal leading-none text-glow">He</span>
        <span className="absolute left-[5px] top-[3px] text-[8px] leading-none text-mid">2</span>
      </div>
      {!compact && (
        <div className="leading-tight">
          <h1 className="display m-0 text-[15px] font-normal tracking-[0.01em] text-hi">helium studio</h1>
          <p className="m-0 text-[12px] text-low">say it, hear it on the next bar</p>
        </div>
      )}
    </div>
  );
}

function BpmField({ bpm }: { bpm: number }) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState("");
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (editing) input.current?.select();
  }, [editing]);

  const commit = () => {
    const v = Number(text);
    if (Number.isFinite(v) && v >= 40 && v <= 220 && v !== bpm) send({ type: "tool", name: "set_session", args: { bpm: v } });
    setEditing(false);
  };

  return (
    <div className="flex items-baseline gap-1.5">
      {editing ? (
        <input
          ref={input}
          className="display tnum w-[62px] rounded-md border border-white/20 bg-black/30 px-1 text-center text-[22px] text-hi"
          inputMode="decimal"
          aria-label="Tempo in beats per minute"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Enter") commit();
            if (e.key === "Escape") setEditing(false);
          }}
        />
      ) : (
        <button
          type="button"
          className="display tnum rounded-md border-none bg-transparent p-0 text-[22px] leading-none text-hi hover:text-glow"
          title="Change tempo"
          aria-label={`Tempo ${Math.round(bpm)} beats per minute. Change`}
          onClick={() => {
            setText(String(Math.round(bpm * 10) / 10));
            setEditing(true);
          }}
        >
          {Math.round(bpm * 10) / 10}
        </button>
      )}
      <span className="text-[12px] text-low">bpm</span>
    </div>
  );
}

/** Current chord + four beat lamps, written straight from telemetry. */
function Pulse({ showChord }: { showChord: boolean }) {
  const chord = useRef<HTMLSpanElement>(null);
  const lamps = useRef<HTMLDivElement>(null);
  const bar = useRef<HTMLSpanElement>(null);
  const queued = useRef<HTMLSpanElement>(null);
  const last = useRef({ chord: "", beat: -2, bar: -2, pending: false });

  useTelemetry((l) => {
    const c = l.playing && l.chord ? l.chord : "";
    const m = last.current;
    if (c !== m.chord && chord.current) {
      m.chord = c;
      chord.current.textContent = c || "–";
      chord.current.style.color = c ? chordColor(c) : "var(--color-low)";
    }
    const b = l.playing ? Math.floor(l.beat) : -1;
    if (b !== m.beat && lamps.current) {
      m.beat = b;
      const kids = lamps.current.children;
      for (let i = 0; i < kids.length; i++) (kids[i] as HTMLElement).dataset.on = i === b ? "1" : "0";
    }
    const br = l.playing ? l.bar : -1;
    if (br !== m.bar && bar.current) {
      m.bar = br;
      bar.current.textContent = br >= 0 ? `bar ${br + 1}` : "stopped";
    }
    if (l.pending !== m.pending && queued.current) {
      m.pending = l.pending;
      queued.current.style.visibility = l.pending ? "visible" : "hidden";
    }
  });

  return (
    <>
      {showChord && (
        <>
          <span ref={chord} className="display min-w-[58px] text-center text-[19px] font-normal leading-none text-low" aria-label="Current chord">
            –
          </span>
        </>
      )}
      <div className="flex items-center gap-2.5">
        <div ref={lamps} className="flex items-center gap-[7px]" aria-hidden="true">
          {[0, 1, 2, 3].map((i) => (
            <i
              key={i}
              data-on="0"
              className={`block rounded-full bg-white/15 transition-[background,box-shadow,transform] duration-75 data-[on='1']:scale-125 data-[on='1']:bg-glow data-[on='1']:shadow-[0_0_10px_2px_rgba(255,177,153,0.7)] ${i === 0 ? "h-2.5 w-2.5" : "h-2 w-2"}`}
            />
          ))}
        </div>
        <span className="relative hidden text-[12px] text-low sm:block">
          <span ref={bar} className="tnum inline-block min-w-[52px]">
            stopped
          </span>
          <span
            ref={queued}
            className="lamp-blink absolute left-0 top-full whitespace-nowrap pt-0.5 text-[11px] text-glow"
            style={{ visibility: "hidden" }}
          >
            lands next bar
          </span>
        </span>
      </div>
    </>
  );
}

/** Progression as a bar line: each chord is as wide as it is long, with a moving playhead. */
function ProgressionStrip({ progression }: { progression: ChordSlot[] }) {
  const root = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const total = progression.reduce((a, s) => a + s.bars, 0) || 1;
  const active = useRef(-1);

  useTelemetry((l) => {
    if (!root.current || !head.current) return;
    if (!l.playing) {
      head.current.style.opacity = "0";
      if (active.current !== -1) {
        active.current = -1;
        root.current.querySelectorAll<HTMLElement>("[data-slot]").forEach((el) => (el.dataset.on = "0"));
      }
      return;
    }
    const at = (l.pos / 4) % total;
    head.current.style.opacity = "1";
    head.current.style.left = `${(at / total) * 100}%`;
    let acc = 0;
    let idx = 0;
    for (let i = 0; i < progression.length; i++) {
      acc += progression[i].bars;
      if (at < acc) {
        idx = i;
        break;
      }
    }
    if (idx !== active.current) {
      active.current = idx;
      root.current.querySelectorAll<HTMLElement>("[data-slot]").forEach((el, i) => (el.dataset.on = i === idx ? "1" : "0"));
    }
  });

  if (!progression.length) return null;
  return (
    <div ref={root} className="pointer-events-auto relative mx-auto mt-2 flex w-full max-w-[460px] gap-[3px]" aria-label="Chord progression">
      {progression.map((s, i) => {
        const col = chordColor(s.chord);
        return (
          <div
            key={`${i}-${s.chord}`}
            data-slot
            data-on="0"
            title={`${s.chord}, ${s.bars} ${s.bars === 1 ? "bar" : "bars"}`}
            className="glass group relative h-[26px] min-w-0 overflow-hidden rounded-[8px] text-center text-[12px] leading-[24px] text-mid transition-colors data-[on='1']:text-hi"
            style={{ flexGrow: s.bars, flexBasis: 0, ["--q" as string]: col }}
          >
            <span className="absolute inset-0 opacity-0 transition-opacity duration-150 group-data-[on='1']:opacity-100" style={{ background: `linear-gradient(180deg, color-mix(in srgb, ${col} 30%, transparent), color-mix(in srgb, ${col} 10%, transparent))` }} />
            <span className="absolute inset-x-0 bottom-0 h-[2px] opacity-40 group-data-[on='1']:opacity-100" style={{ background: col }} />
            <span className="relative truncate px-1 font-medium">{s.chord}</span>
          </div>
        );
      })}
      <div
        ref={head}
        className="pointer-events-none absolute -bottom-[3px] -top-[3px] w-[2px] -translate-x-1/2 rounded-full bg-hi opacity-0 shadow-[0_0_8px_1px_rgba(255,255,255,0.7)]"
        style={{ transition: "left 60ms linear, opacity 200ms" }}
      />
    </div>
  );
}

function Transport({ compact }: { compact: boolean }) {
  const song = useStore((s) => s.song);
  const playing = !!song?.playing;
  return (
    <div className="glass pointer-events-auto mx-auto flex h-[52px] w-fit max-w-full items-center gap-3 rounded-full pl-1.5 pr-5 sm:gap-4">
      <button
        type="button"
        className={`grid h-10 w-10 shrink-0 place-items-center rounded-full border transition-colors ${
          playing ? "border-white/15 bg-white/10 text-hi hover:bg-white/15" : "border-glow/50 bg-glow/20 text-[#ffe3d8] hover:bg-glow/30"
        }`}
        aria-label={playing ? "Stop" : "Play"}
        title={playing ? "Stop (P)" : "Play (P)"}
        onClick={() => send({ type: "transport", action: "toggle" })}
      >
        {playing ? <StopIcon size={20} /> : <PlayIcon size={20} />}
      </button>
      <BpmField bpm={song?.bpm ?? 120} />
      {!compact && (
        <>
          <span className="h-5 w-px bg-white/10" aria-hidden="true" />
          <span className="whitespace-nowrap text-[13px] text-mid">{song ? `${song.key} ${song.mode}` : "no key yet"}</span>
        </>
      )}
      <span className="h-5 w-px bg-white/10" aria-hidden="true" />
      <Pulse showChord={!compact} />
    </div>
  );
}

function Health() {
  const conn = useStore((s) => s.conn);
  const mock = useStore((s) => s.mock);
  const text = useRef<HTMLSpanElement>(null);
  const tick = useRef(0);
  useTelemetry((l) => {
    if (!text.current || tick.current++ % 15) return;
    text.current.textContent = `${Math.round(l.cpu * 100)}% cpu${l.underruns ? `, ${l.underruns} dropouts` : ""}`;
    text.current.style.color = l.cpu > 0.8 || l.underruns > 0 ? "var(--color-warn)" : "";
  });
  const dot = conn === "open" ? "bg-ok" : conn === "connecting" ? "bg-warn lamp-blink" : "bg-err";
  return (
    <div className="hidden items-center gap-2 pr-1 text-[12px] text-low lg:flex" title="Audio engine load">
      <i className={`block h-1.5 w-1.5 rounded-full ${dot}`} />
      <span ref={text} className="tnum whitespace-nowrap">
        {conn === "open" ? (mock ? "mock studio" : "connected") : conn === "connecting" ? "connecting" : "offline"}
      </span>
    </div>
  );
}

function UndoRedo({ only }: { only?: "undo" }) {
  const canUndo = useStore((s) => s.canUndo);
  const canRedo = useStore((s) => s.canRedo);
  return (
    <>
      <button type="button" className="icon-btn" aria-label="Undo" title="Undo (Ctrl/Cmd+Z)" disabled={!canUndo} onClick={() => send({ type: "undo" })}>
        <UndoIcon />
      </button>
      {!only && (
        <button type="button" className="icon-btn" aria-label="Redo" title="Redo (Shift+Ctrl/Cmd+Z)" disabled={!canRedo} onClick={() => send({ type: "redo" })}>
          <RedoIcon />
        </button>
      )}
    </>
  );
}

const MORE_TABS = [
  { id: "settings", label: "Settings" },
  { id: "export", label: "Export" },
  { id: "sessions", label: "Sessions" },
] as const;

/** Small screens: the three panels share one popover instead of three buttons. */
function MoreMenu() {
  const [tab, setTab] = useState<(typeof MORE_TABS)[number]["id"]>("settings");
  return (
    <Popover label="Settings, export and sessions" icon={<MoreIcon />} width={348}>
      {(close) => (
        <div>
          <div className="seg mb-4" role="group" aria-label="Section">
            {MORE_TABS.map((t) => (
              <button key={t.id} type="button" aria-pressed={tab === t.id} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </div>
          {tab === "export" ? <ExportBody /> : tab === "sessions" ? <SessionBody close={close} /> : <SettingsBody />}
          <div className="mt-3 flex items-center justify-between border-t border-white/10 pt-2 text-[12.5px] text-low">
            <span>History</span>
            <span className="flex">
              <UndoRedo />
            </span>
          </div>
        </div>
      )}
    </Popover>
  );
}

function Utilities({ compact }: { compact: boolean }) {
  if (compact) {
    return (
      <div className="pointer-events-auto flex h-[52px] items-center justify-end">
        <div className="glass flex items-center rounded-[14px] p-1">
          <UndoRedo only="undo" />
          <MoreMenu />
        </div>
      </div>
    );
  }
  return (
    <div className="pointer-events-auto flex h-[52px] items-center justify-end gap-3">
      <Health />
      <div className="glass flex items-center gap-0.5 rounded-[14px] p-1">
        <UndoRedo />
        <span className="mx-1 h-5 w-px bg-white/10" aria-hidden="true" />
        <ExportMenu />
        <SessionMenu />
        <SettingsPanel />
      </div>
    </div>
  );
}

export function TopBar({ compact, narrow }: { compact: boolean; narrow: boolean }) {
  const progression = useStore((s) => s.song?.progression);
  return (
    <header
      className="pointer-events-none absolute inset-x-0 top-0 z-30 grid grid-cols-[auto_minmax(0,1fr)_auto] items-start gap-x-3 px-3 sm:px-5 lg:grid-cols-[1fr_auto_1fr]"
      style={{ paddingTop: "calc(var(--safe-t) + 14px)" }}
    >
      <div className="pointer-events-auto flex h-[52px] items-center">
        <Brand compact={compact} />
      </div>
      <Transport compact={narrow} />
      <Utilities compact={narrow} />
      {/* the row spans the screen but only the strips themselves take clicks: panels live beside them */}
      <div className="col-span-3">
        <ProgressionStrip progression={progression ?? EMPTY} />
        <Scenes />
      </div>
    </header>
  );
}

const EMPTY: ChordSlot[] = [];
