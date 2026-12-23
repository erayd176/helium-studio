import { useRef, useState } from "react";
import { KEYS, MODES, keyName } from "../lib/harmony";
import { loopBars } from "../lib/loop";
import { useStore } from "../lib/store";
import { send, tool } from "../lib/studio";
import { tap } from "../lib/tap";
import { ParamSlider, Row, Select, Switch } from "./controls";
import { Floating } from "./Menu";

const BARS = [1, 2, 4, 8, 12, 16, 24, 32];
const bars = (n: number) => `${n} ${n === 1 ? "bar" : "bars"}`;

/** One length for the whole loop: shorter parts repeat, longer ones are cut. */
export function LoopLength({ className = "" }: { className?: string }) {
  const now = useStore((s) => loopBars(s.song));
  const options = BARS.map((n) => ({ value: String(n), label: bars(n) }));
  if (!now) return null;
  if (!BARS.includes(now)) options.unshift({ value: String(now), label: bars(now) });
  return <Select label="Loop length" className={className} value={String(now)} options={options} onChange={(v) => tool("set_loop_length", { bars: Number(v) })} />;
}

/** Tempo, key, swing and length of the song. */
export function SongBody() {
  const song = useStore((s) => s.song);
  const metronome = useStore((s) => !!s.config?.metronome);
  const tapped = useStore((s) => s.tapBpm);
  if (!song) return <p className="m-0 text-[13px] text-low">Waiting for the studio…</p>;
  const hasTracks = Object.keys(song.tracks).length > 0;
  const modes = MODES.map(([value, label]) => ({ value, label }));
  if (!MODES.some(([m]) => m === song.mode)) modes.push({ value: song.mode, label: song.mode.replace(/_/g, " ") });
  return (
    <div className="space-y-1">
      <Row label="Key">
        <div className="grid w-full grid-cols-[72px_minmax(0,1fr)] gap-1.5">
          <Select label="Key" value={keyName(song.key)} options={KEYS.map((k) => ({ value: k, label: k }))} onChange={(key) => tool("set_session", { key })} />
          <Select label="Mode" value={song.mode} options={modes} onChange={(mode) => tool("set_session", { mode })} />
        </div>
      </Row>
      {hasTracks && <p className="m-0 pb-1 text-[11.5px] leading-snug text-low">A new key moves everything along: chords, written lines and sung loops.</p>}
      <ParamSlider
        label="Swing"
        hint="Delays every second sixteenth. 33% is a triplet shuffle"
        value={song.swing}
        min={0}
        max={0.5}
        step={0.01}
        interval={140}
        reset={0}
        format={(v) => (v < 0.005 ? "none" : `${Math.round(v * 100)}%`)}
        onSend={(swing) => tool("set_session", { swing }, { quiet: true, coalesce: "swing" })}
      />
      {hasTracks && (
        <Row label="Loop length" hint="Shorter parts repeat, longer ones are cut">
          <LoopLength />
        </Row>
      )}
      <Row label="Tempo">
        <button type="button" className="btn btn-sm w-full" title="Tap here, or the G key, four times or more on the beat" onPointerDown={() => tap()} onKeyDown={(e) => e.key === "Enter" && !e.repeat && tap()}>
          {tapped ? `${tapped} bpm` : "Tap the beat"}
          <span className="font-normal text-low">G</span>
        </button>
      </Row>
      <Row label="Metronome" hint="It stays out of live recordings">
        <Switch label="Metronome" on={metronome} onChange={(on) => send({ type: "setting", key: "metronome", value: on })} />
        <span className="ml-2.5 text-[12px] text-low">C</span>
      </Row>
    </div>
  );
}

/** The key in the transport. It opens the song panel. */
export function KeyButton() {
  const btn = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const text = useStore((s) => (s.song ? `${s.song.key} ${s.song.mode.replace(/_/g, " ")}` : "no key yet"));
  return (
    <>
      <button
        ref={btn}
        type="button"
        className="whitespace-nowrap rounded-md border-none bg-transparent p-0 text-[13px] text-mid transition-colors hover:text-glow"
        title="Key, swing, loop length and metronome"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        {text}
      </button>
      {open && btn.current && (
        <Floating anchor={btn.current} label="Song" role="dialog" width={308} onClose={() => setOpen(false)}>
          <div className="p-2">
            <SongBody />
          </div>
        </Floating>
      )}
    </>
  );
}
