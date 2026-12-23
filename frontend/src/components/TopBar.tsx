import { useEffect, useRef, useState } from "react";
import { useTelemetry } from "../lib/live";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { chordColor } from "../lib/theme";
import { ChordStrip } from "./ChordStrip";
import { ExportBody, ExportMenu } from "./ExportMenu";
import { MoreIcon, PlayIcon, RedoIcon, StopIcon, UndoIcon } from "./icons";
import { Popover } from "./Popover";
import { RecordButton } from "./RecordButton";
import { Scenes } from "./Scenes";
import { SessionBody, SessionMenu } from "./SessionMenu";
import { SettingsBody, SettingsPanel } from "./SettingsPanel";
import { KeyButton, SongBody } from "./SongPanel";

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
  const tapped = useStore((s) => s.tapBpm);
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
          title="Change tempo, or tap it with G"
          aria-label={`Tempo ${Math.round(bpm)} beats per minute. Change`}
          onClick={() => {
            setText(String(Math.round(bpm * 10) / 10));
            setEditing(true);
          }}
        >
          {tapped ?? Math.round(bpm * 10) / 10}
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
            on the next bar
          </span>
        </span>
      </div>
    </>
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
      {!compact && <RecordButton />}
      <BpmField bpm={song?.bpm ?? 120} />
      {!compact && (
        <>
          <span className="h-5 w-px bg-white/10" aria-hidden="true" />
          <KeyButton />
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
  { id: "song", label: "Song" },
  { id: "settings", label: "Settings" },
  { id: "export", label: "Export" },
  { id: "sessions", label: "Sessions" },
] as const;

/** Small screens: the four panels share one popover instead of three buttons. */
function MoreMenu() {
  const [tab, setTab] = useState<(typeof MORE_TABS)[number]["id"]>("song");
  return (
    <Popover label="Song, settings, export and sessions" icon={<MoreIcon />} width={348}>
      {(close) => (
        <div>
          <div className="seg mb-4" role="group" aria-label="Section">
            {MORE_TABS.map((t) => (
              <button key={t.id} type="button" aria-pressed={tab === t.id} onClick={() => setTab(t.id)}>
                {t.label}
              </button>
            ))}
          </div>
          {tab === "song" ? <SongBody /> : tab === "export" ? <ExportBody /> : tab === "sessions" ? <SessionBody close={close} /> : <SettingsBody />}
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
        <ChordStrip />
        <Scenes />
      </div>
    </header>
  );
}
