import { useEffect, useMemo, useRef, useState } from "react";
import { diatonic, looksLikeChord, tidyChord } from "../lib/harmony";
import { useTelemetry } from "../lib/live";
import { useStore } from "../lib/store";
import { tool } from "../lib/studio";
import { chordColor } from "../lib/theme";
import type { ChordSlot } from "../types";
import { PlusIcon } from "./icons";
import { Floating } from "./Menu";

const BARS: [number, string][] = [
  [0.5, "½"],
  [1, "1"],
  [2, "2"],
  [4, "4"],
];
const barsText = (n: number) => (n === 0.5 ? "half a bar" : `${n} ${n === 1 ? "bar" : "bars"}`);

const write = (progression: ChordSlot[]) => tool("set_session", { progression: progression.map(({ chord, bars }) => ({ chord, bars })) });

function ChordEditor({ anchor, progression, index, onClose, onMove }: { anchor: HTMLElement; progression: ChordSlot[]; index: number; onClose: () => void; onMove: (i: number) => void }) {
  const slot = progression[index];
  const key = useStore((s) => s.song?.key ?? "C");
  const mode = useStore((s) => s.song?.mode ?? "major");
  const [text, setText] = useState(slot.chord);
  const [sevenths, setSevenths] = useState(true);
  useEffect(() => setText(slot.chord), [slot.chord, index]);
  const choices = useMemo(() => diatonic(key, mode, sevenths), [key, mode, sevenths]);

  const change = (patch: Partial<ChordSlot>) => write(progression.map((s, i) => (i === index ? { ...s, ...patch } : s)));
  const good = looksLikeChord(text);
  const commit = () => {
    const chord = tidyChord(text);
    if (good && chord !== slot.chord) change({ chord });
  };

  return (
    <Floating anchor={anchor} label={`Chord ${index + 1}`} role="dialog" width={300} onClose={onClose}>
      <div className="space-y-2.5 p-2">
        <form
          className="flex gap-1.5"
          onSubmit={(e) => {
            e.preventDefault();
            commit();
          }}
        >
          <input
            className="field field-sm"
            aria-label="Chord"
            aria-invalid={!good}
            placeholder="Dm7, Fmaj7, Bb/D"
            maxLength={12}
            spellCheck={false}
            autoComplete="off"
            value={text}
            onFocus={(e) => e.currentTarget.select()}
            onChange={(e) => setText(e.target.value)}
          />
          <button type="submit" className="btn btn-sm btn-glow" disabled={!good || tidyChord(text) === slot.chord}>
            Set
          </button>
        </form>

        <div>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11.5px] text-low">
              In {key} {mode.replace(/_/g, " ")}
            </span>
            <button type="button" className="border-none bg-transparent p-0 text-[11.5px] text-low hover:text-glow" onClick={() => setSevenths(!sevenths)}>
              {sevenths ? "show triads" : "show sevenths"}
            </button>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {choices.map((c) => (
              <button key={c} type="button" className="chip" aria-pressed={c === slot.chord} style={{ ["--tint" as string]: chordColor(c) }} onClick={() => c !== slot.chord && change({ chord: c })}>
                {c}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-[12px] text-mid">Bars</span>
          <div className="seg seg-sm flex-1" role="group" aria-label="How long the chord lasts">
            {BARS.map(([n, label]) => (
              <button key={n} type="button" aria-pressed={slot.bars === n} aria-label={barsText(n)} onClick={() => slot.bars !== n && change({ bars: n })}>
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex gap-1.5 border-t border-white/10 pt-2.5">
          <button
            type="button"
            className="btn btn-sm flex-1"
            onClick={() => {
              write([...progression.slice(0, index + 1), { ...slot }, ...progression.slice(index + 1)]);
              onMove(index + 1);
            }}
          >
            Add one after it
          </button>
          <button
            type="button"
            className="btn btn-sm btn-ghost hover:!bg-err/15 hover:!text-[#ffd5db]"
            disabled={progression.length < 2}
            title={progression.length < 2 ? "A song needs one chord" : undefined}
            onClick={() => {
              write(progression.filter((_, i) => i !== index));
              onClose();
            }}
          >
            Remove
          </button>
        </div>
      </div>
    </Floating>
  );
}

/** Progression as a bar line: each chord is as wide as it is long, with a moving playhead.
 *  A click on a chord edits it. */
export function ChordStrip() {
  const progression = useStore((s) => s.song?.progression) ?? EMPTY;
  const hasTracks = useStore((s) => !!s.song && Object.keys(s.song.tracks).length > 0);
  const songKey = useStore((s) => s.song?.key ?? "C");
  const mode = useStore((s) => s.song?.mode ?? "major");
  const root = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const total = progression.reduce((a, s) => a + s.bars, 0) || 1;
  const active = useRef(-1);
  const [edit, setEdit] = useState<number | null>(null);
  const [, setMounted] = useState(0);

  useEffect(() => {
    active.current = -1; // the slots were drawn anew: light the right one again
    // the editor hangs on the button of its chord, and a chord that was just added has none yet
    setMounted((n) => n + 1);
  }, [progression]);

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

  if (!progression.length) {
    if (!hasTracks) return null;
    return (
      <div className="mt-2 flex justify-center">
        <button type="button" className="chip glass pointer-events-auto" onClick={() => write([{ chord: diatonic(songKey, mode)[0], bars: 1 }])}>
          <PlusIcon size={13} /> Add chords
        </button>
      </div>
    );
  }
  const anchor = edit === null ? null : (root.current?.querySelectorAll<HTMLElement>("[data-slot]")[edit] ?? null);
  return (
    <div ref={root} className="pointer-events-auto relative mx-auto mt-2 flex w-full max-w-[460px] gap-[3px] min-[1440px]:max-w-[540px]" role="group" aria-label="Chord progression">
      {progression.map((s, i) => {
        const col = chordColor(s.chord);
        return (
          <button
            key={i}
            type="button"
            data-slot
            data-on="0"
            aria-haspopup="dialog"
            aria-expanded={edit === i}
            title={`${s.chord}, ${barsText(s.bars)}. Click to change it`}
            className="glass group relative h-[26px] min-w-0 overflow-hidden rounded-[8px] p-0 text-center text-[12px] leading-[24px] text-mid transition-colors hover:text-hi data-[on='1']:text-hi"
            style={{ flexGrow: s.bars, flexBasis: 0, ["--q" as string]: col }}
            onClick={() => setEdit(edit === i ? null : i)}
          >
            <span className="absolute inset-0 opacity-0 transition-opacity duration-150 group-data-[on='1']:opacity-100" style={{ background: `linear-gradient(180deg, color-mix(in srgb, ${col} 30%, transparent), color-mix(in srgb, ${col} 10%, transparent))` }} />
            <span className="absolute inset-x-0 bottom-0 h-[2px] opacity-40 group-data-[on='1']:opacity-100" style={{ background: col }} />
            <span className="relative block truncate px-1 font-medium">{s.chord}</span>
          </button>
        );
      })}
      <div
        ref={head}
        className="pointer-events-none absolute -bottom-[3px] -top-[3px] w-[2px] -translate-x-1/2 rounded-full bg-hi opacity-0 shadow-[0_0_8px_1px_rgba(255,255,255,0.7)]"
        style={{ transition: "left 60ms linear, opacity 200ms" }}
      />
      {edit !== null && progression[edit] && anchor && (
        <ChordEditor anchor={anchor} progression={progression} index={edit} onMove={setEdit} onClose={() => setEdit(null)} />
      )}
    </div>
  );
}

const EMPTY: ChordSlot[] = [];
