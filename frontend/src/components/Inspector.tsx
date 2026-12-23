// What opens under a track strip: the sound, the line it plays, its effects, or (for a sung
// loop) the voice chain. Every control calls the same studio tools Helium uses.

import { useState, type CSSProperties } from "react";
import { quickTake } from "../lib/ptt";
import { engineInfo, engineName, soundLabel, vocalPreset } from "../lib/sounds";
import { setState, useStore } from "../lib/store";
import { previewIfStopped, send, tool } from "../lib/studio";
import { titled } from "../lib/theme";
import type { FXConfig, ParamSpec, Track, VocalConfig } from "../types";
import { BeatSelect, ParamSlider, Row, Section, Segmented, Select, Stepper, Switch, hz, pct, secs, signed } from "./controls";
import { DiceIcon } from "./icons";
import { TrackMoves } from "./Moves";

export type InspectorTab = "sound" | "line" | "fx" | "voice";

const TAB_LABEL: Record<InspectorTab, string> = { sound: "Sound", line: "Line", fx: "Effects", voice: "Voice" };

export function tabsFor(track: Track): InspectorTab[] {
  if (track.role === "vocal") return ["voice", "fx"];
  if (track.patch.engine === "audio_loop") return ["fx"];
  return ["sound", "line", "fx"];
}

const bars = (n: number) => `${n} ${n === 1 ? "bar" : "bars"}`;

// ------------------------------------------------------------------ sound

const KNOBS = ["attack", "decay", "sustain", "release", "cutoff", "resonance", "detune"] as const;
type Knob = (typeof KNOBS)[number];

const KNOB_LABEL: Record<Knob, string> = {
  attack: "Fade in",
  decay: "Decay",
  sustain: "Hold level",
  release: "Fade out",
  cutoff: "Brightness",
  resonance: "Resonance",
  detune: "Richness",
};
const TIMED: ReadonlySet<Knob> = new Set<Knob>(["attack", "decay", "release"]);

function ParamControl({ spec, track }: { spec: ParamSpec; track: Track }) {
  const id = track.id;
  const raw = track.patch_view?.[spec.key] ?? track.patch.params?.[spec.key];
  const set = (value: number | string | boolean) => {
    tool("change_instrument_patch", { track_id: id, params: { [spec.key]: value } }, { now: true });
    previewIfStopped(id);
  };

  if (spec.kind === "choice") {
    const choices = spec.choices ?? [];
    return (
      <Row label={spec.label} hint={spec.hint}>
        <Select label={spec.label} value={String(raw ?? choices[0] ?? "")} options={choices.map((c) => ({ value: c, label: titled(c) }))} onChange={set} />
      </Row>
    );
  }
  if (spec.kind === "bool") {
    return (
      <Row label={spec.label} hint={spec.hint}>
        <Switch label={spec.label} on={raw === true} onChange={set} />
      </Row>
    );
  }
  const int = spec.kind === "int";
  const span = spec.max - spec.min;
  const format = int
    ? (v: number) => String(Math.round(v))
    : spec.min >= 0 && spec.max <= 1.0001
      ? pct
      : (v: number) => v.toFixed(span < 10 ? 2 : span < 100 ? 1 : 0);
  return (
    <ParamSlider
      label={spec.label}
      hint={spec.hint}
      value={typeof raw === "number" ? raw : spec.min}
      min={spec.min}
      max={spec.max}
      step={int ? 1 : undefined}
      format={format}
      onSend={(v, final) => {
        tool("change_instrument_patch", { track_id: id, params: { [spec.key]: v } }, { quiet: true, coalesce: `patch:${id}:${spec.key}`, now: final });
        if (final) previewIfStopped(id);
      }}
    />
  );
}

function SoundTab({ track }: { track: Track }) {
  const catalog = useStore((s) => s.catalog);
  const id = track.id;
  const p = track.patch;
  const info = engineInfo(catalog, p.engine);
  const knobs = info ? KNOBS.filter((k) => info.knobs?.[k]) : p.engine === "midi_out" ? [] : KNOBS;
  const edited = Object.keys(p.params ?? {}).length > 0;

  const reshape = (args: Record<string, unknown>) => {
    tool("change_instrument_patch", { track_id: id, ...args }, { now: true });
    previewIfStopped(id);
  };

  return (
    <div>
      <div className="flex items-center gap-2.5">
        <div className="min-w-0 flex-1 leading-tight">
          <div className="truncate text-[13px] font-medium text-hi">
            {soundLabel(catalog, track)}
            {edited && <span className="ml-1.5 text-[11.5px] font-normal text-low">edited</span>}
          </div>
          <div className="truncate text-[11.5px] text-low" title={info?.about}>
            {engineName(catalog, p.engine)}
            {info?.about ? `: ${info.about}` : ""}
          </div>
        </div>
        <button type="button" className="btn btn-sm btn-glow" onClick={() => setState({ browser: { mode: "swap", trackId: id } })}>
          Browse
        </button>
      </div>

      {p.engine === "midi_out" ? (
        <p className="mb-0 mt-2.5 text-[12px] leading-snug text-low">This track plays an instrument outside Helium, over MIDI. Shape the sound there.</p>
      ) : (
        <>
          <div className="mt-2.5 grid grid-cols-3 gap-1.5">
            <button type="button" className="btn btn-sm" title="Nudge every setting a little: a cousin of this sound" onClick={() => reshape({ mutate: 0.35 })}>
              Mutate
            </button>
            <button type="button" className="btn btn-sm" title="Roll a new sound on this instrument" onClick={() => reshape({ randomize: true })}>
              <DiceIcon size={14} /> Surprise
            </button>
            <button type="button" className="btn btn-sm" title="Back to the sound as it came" onClick={() => reshape({ reset: true })}>
              Reset
            </button>
          </div>

          {knobs.length > 0 && (
            <div className="mt-2">
              {knobs.map((k) => (
                <ParamSlider
                  key={k}
                  label={info?.knobs?.[k] ?? KNOB_LABEL[k]}
                  value={p[k]}
                  min={TIMED.has(k) ? 0.001 : 0}
                  max={TIMED.has(k) ? 8 : 1}
                  scale={TIMED.has(k) ? "log" : "lin"}
                  format={TIMED.has(k) ? secs : pct}
                  onSend={(v, final) => {
                    tool("change_instrument_patch", { track_id: id, [k]: v }, { quiet: true, coalesce: `patch:${id}:${k}`, now: final });
                    if (final) previewIfStopped(id);
                  }}
                />
              ))}
            </div>
          )}

          {info && info.params?.length > 0 && (
            <div className="mt-1.5 border-t border-white/[0.07] pt-1.5">
              {info.params.map((spec) => (
                <ParamControl key={spec.key} spec={spec} track={track} />
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ line

const LENGTHS = [1, 2, 4, 8, 12, 16, 24, 32];
const GRIDS: [number, string][] = [
  [1, "Quarter notes"],
  [0.5, "Eighth notes"],
  [1 / 3, "Eighth triplets"],
  [0.25, "Sixteenth notes"],
  [0.125, "Thirty-seconds"],
];
const SNAPS = [
  { value: "scale", label: "Notes of the key" },
  { value: "chords", label: "Notes of the chord" },
  { value: "chromatic", label: "Any note" },
];

function LineTab({ track }: { track: Track }) {
  const styles = useStore((s) => s.catalog?.styles?.[track.role]);
  const id = track.id;
  const gen = track.gen;
  const drums = track.role === "drums" || track.role === "percussion";
  const hum = track.hum;
  const canReread = !!hum && !!track.raw_clip_path && (track.origin === "hum" || track.origin === "beatbox");

  const regen = (over: Record<string, unknown>, drag?: string) => {
    if (!gen) return;
    const args: Record<string, unknown> = { track_id: id, style_pattern: gen.style, octave: gen.octave, density: gen.density, variation: gen.variation };
    if (!gen.auto_bars) args.length_bars = track.length_bars;
    tool("generate_groove_track", { ...args, ...over }, drag ? { quiet: true, coalesce: `gen:${id}:${drag}` } : {});
  };
  const shape = (operation: string, amount?: number) => tool("transform_notes", amount === undefined ? { track_id: id, operation } : { track_id: id, operation, amount });
  const reread = (over: Record<string, unknown>, drag?: string) => {
    if (!hum) return;
    tool("reread_hum", { track_id: id, quantize_grid: hum.grid, snap: hum.snap, strength: hum.strength, ...over }, drag ? { quiet: true, coalesce: `hum:${id}:${drag}` } : {});
  };

  const lengths = LENGTHS.map((n) => ({ value: String(n), label: bars(n) }));
  const length = (
    <Row label="Length">
      <Select
        label="Loop length"
        value={String(track.length_bars)}
        options={lengths}
        onChange={(v) => (gen ? regen({ length_bars: Number(v) }) : shape("set_length", Number(v)))}
      />
    </Row>
  );

  const moves: [string, string, () => void][] = [];
  if (!gen && !drums) {
    moves.push(["Octave down", "Move every note an octave down", () => shape("octave", -1)]);
    moves.push(["Octave up", "Move every note an octave up", () => shape("octave", 1)]);
  }
  moves.push(["Double time", "Play it twice as fast", () => shape("double_time")]);
  moves.push(["Half time", "Play it half as fast", () => shape("half_time")]);
  moves.push(["Quantize", "Pull every note onto the sixteenth grid", () => shape("quantize", 0.25)]);
  moves.push(["Humanize", "Loosen timing and touch a little", () => shape("humanize", 0.3)]);
  moves.push(["Thin out", "Drop some of the notes", () => shape("thin", 0.3)]);
  if (!drums) {
    moves.push(["Legato", "Let each note ring into the next", () => shape("legato")]);
    moves.push(["Staccato", "Make every note short", () => shape("staccato")]);
  }

  return (
    <div>
      {gen && (
        <Section title="Pattern">
          <Row label="Style">
            <Select
              label="Pattern style"
              value={gen.style}
              options={(styles ?? []).map((s) => ({ value: s, label: titled(s) }))}
              onChange={(v) => regen({ style_pattern: v })}
            />
          </Row>
          <ParamSlider
            label="Busyness"
            hint="How many notes the pattern plays"
            value={gen.density}
            min={0}
            max={1}
            interval={140}
            reset={0.5}
            onSend={(v) => regen({ density: v }, "density")}
          />
          {!drums && (
            <Row label="Octave">
              <Stepper label="Octave" value={gen.octave} min={-2} max={2} format={(v) => signed(v) || "0"} onChange={(v) => regen({ octave: v })} />
            </Row>
          )}
          {length}
          <button type="button" className="btn btn-sm mt-1.5 w-full" title="Same style, different notes" onClick={() => regen({ variation: gen.variation + 1 })}>
            <DiceIcon size={14} /> Another take
          </button>
        </Section>
      )}

      <Section title={gen || canReread || track.origin ? "Notes" : undefined}>
        {!gen && length}
        <div className="flex flex-wrap gap-1.5 pt-1">
          {moves.map(([label, hint, run]) => (
            <button key={label} type="button" className="btn btn-sm" title={hint} disabled={track.notes.length === 0} onClick={run}>
              {label}
            </button>
          ))}
        </div>
      </Section>

      {track.origin !== "" && (
        <Section title={track.origin === "hum" ? "Your hum" : track.origin === "beatbox" ? "Your beatbox" : "Your sample"}>
          {canReread && hum && (
            <>
              <Row label="Rhythm grid" hint="The steps your timing is pulled to">
                <BeatSelect label="Rhythm grid" value={hum.grid} options={GRIDS} onChange={(v) => reread({ quantize_grid: v })} />
              </Row>
              {track.origin === "hum" && (
                <Row label="Pitch snaps to">
                  <Select label="Pitch snaps to" value={hum.snap} options={SNAPS} onChange={(v) => reread({ snap: v })} />
                </Row>
              )}
              <ParamSlider
                label="Tightness"
                hint="100% sits exactly on the grid, 0% keeps your own timing"
                value={hum.strength}
                min={0}
                max={1}
                interval={0}
                reset={1}
                onSend={(v) => reread({ strength: v }, "strength")}
              />
            </>
          )}
          <button
            type="button"
            className="btn btn-sm mt-1.5 w-full"
            title="Count-in, then record into this same track"
            onClick={() =>
              quickTake(track.origin === "hum" ? "hum" : track.origin === "beatbox" ? "beatbox" : "sample", track.origin === "sample" ? 1 : track.length_bars, id)
            }
          >
            {track.origin === "hum" ? "Hum it again" : track.origin === "beatbox" ? "Beatbox again" : "Sample again"}
            <span className="font-normal text-low">{bars(track.origin === "sample" ? 1 : track.length_bars)}</span>
          </button>
        </Section>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ effects

/** What the studio gives a new track. Double-click and "Reset" return here. */
export const FX_DEFAULTS: FXConfig = {
  lowpass_hz: 18000,
  highpass_hz: 30,
  filter_lfo_depth: 0,
  filter_lfo_beats: 1,
  eq_low_db: 0,
  eq_high_db: 0,
  phaser_mix: 0,
  phaser_rate_hz: 0.6,
  rotary_leslie: 0,
  rotary_speed: "slow",
  chorus_mix: 0,
  drive_db: 0,
  bitcrush: 0,
  tremolo_depth: 0,
  tremolo_beats: 0.5,
  autopan_depth: 0,
  delay_mix: 0,
  delay_beats: 0.75,
  delay_feedback: 0.4,
  reverb_mix: 0.15,
  reverb_room: 0.5,
  compressor_amount: 0.2,
  stereo_width: 1,
  sidechain_duck: 0,
};

type FxGroup = "tone" | "move" | "space" | "dyn";
const FX_GROUPS: { id: FxGroup; label: string }[] = [
  { id: "tone", label: "Tone" },
  { id: "move", label: "Movement" },
  { id: "space", label: "Space" },
  { id: "dyn", label: "Dynamics" },
];

/** Which effect groups are doing something audible on this track. */
export function fxInUse(fx: FXConfig, pan = 0): Record<FxGroup, boolean> {
  return {
    tone: fx.lowpass_hz < 16500 || fx.highpass_hz > 45 || Math.abs(fx.eq_low_db) > 0.4 || Math.abs(fx.eq_high_db) > 0.4 || fx.drive_db > 0.4 || fx.bitcrush > 0.02,
    move: fx.chorus_mix > 0.02 || fx.phaser_mix > 0.02 || fx.tremolo_depth > 0.02 || fx.autopan_depth > 0.02 || fx.filter_lfo_depth > 0.02 || fx.rotary_leslie > 0.02,
    space: fx.delay_mix > 0.02 || fx.reverb_mix > 0.22 || Math.abs(fx.stereo_width - 1) > 0.05 || Math.abs(pan) > 0.03,
    dyn: fx.compressor_amount > 0.25 || fx.sidechain_duck > 0.02,
  };
}

const RATES: [number, string][] = [
  [0.25, "Sixteenth"],
  [0.5, "Eighth"],
  [1, "Quarter"],
  [2, "Half bar"],
  [4, "1 bar"],
];
const SWEEPS: [number, string][] = [
  [0.5, "Eighth"],
  [1, "Quarter"],
  [2, "Half bar"],
  [4, "1 bar"],
  [8, "2 bars"],
  [16, "4 bars"],
];
const ECHOES: [number, string][] = [
  [0.25, "Sixteenth"],
  [0.375, "Dotted sixteenth"],
  [0.5, "Eighth"],
  [0.75, "Dotted eighth"],
  [1, "Quarter"],
  [1.5, "Dotted quarter"],
  [2, "Half bar"],
];

const db = (v: number) => `${signed(v) || "0"} dB`;
const panText = (v: number) => (Math.abs(v) < 0.03 ? "centre" : `${Math.round(Math.abs(v) * 100)} ${v < 0 ? "L" : "R"}`);

type NumFx = { [K in keyof FXConfig]: FXConfig[K] extends number ? K : never }[keyof FXConfig];

function FxTab({ track }: { track: Track }) {
  const [group, setGroup] = useState<FxGroup>("tone");
  const id = track.id;
  const fx = track.fx;
  const used = fxInUse(fx, track.pan);

  const put = (field: keyof FXConfig, value: number | string, drag = false) =>
    tool("set_track_fx", { track_id: id, [field]: value }, drag ? { quiet: true, coalesce: `fx:${id}:${field}` } : {});

  const S = (field: NumFx, label: string, o: { min?: number; max?: number; step?: number; scale?: "lin" | "log"; format?: (v: number) => string; hint?: string } = {}) => (
    <ParamSlider
      key={field}
      label={label}
      hint={o.hint}
      value={fx[field] ?? FX_DEFAULTS[field]}
      min={o.min ?? 0}
      max={o.max ?? 1}
      step={o.step}
      scale={o.scale}
      format={o.format}
      reset={FX_DEFAULTS[field]}
      onSend={(v) => put(field, v, true)}
    />
  );

  return (
    <div>
      <div className="mb-1.5 flex items-center gap-1" role="group" aria-label="Effect group">
        {FX_GROUPS.map((g) => (
          <button key={g.id} type="button" className="chip px-2" aria-pressed={group === g.id} onClick={() => setGroup(g.id)}>
            {g.label}
            <i className={`block h-1 w-1 rounded-full ${used[g.id] ? "bg-[var(--tint)]" : "bg-white/15"}`} title={used[g.id] ? "in use" : undefined} aria-hidden="true" />
          </button>
        ))}
        <span className="flex-1" />
        <button
          type="button"
          className="btn btn-sm btn-ghost px-1.5"
          title="Put every effect back to how a new track starts"
          disabled={!used.tone && !used.move && !used.space && !used.dyn}
          onClick={() => {
            tool("set_track_fx", { track_id: id, ...FX_DEFAULTS });
            if (Math.abs(track.pan) > 0.03) send({ type: "mix", track_id: id, pan: 0 });
          }}
        >
          Reset
        </button>
      </div>

      {group === "tone" && (
        <>
          {S("lowpass_hz", "Low-pass", { min: 80, max: 20000, scale: "log", format: hz, hint: "Cuts the highs: lower is darker" })}
          {S("highpass_hz", "High-pass", { min: 20, max: 8000, scale: "log", format: hz, hint: "Cuts the lows: higher is thinner" })}
          {S("eq_low_db", "Lows", { min: -12, max: 12, step: 0.5, format: db })}
          {S("eq_high_db", "Highs", { min: -12, max: 12, step: 0.5, format: db })}
          {S("drive_db", "Drive", { max: 24, step: 0.5, format: (v) => `${Math.round(v * 10) / 10} dB`, hint: "Saturation, from warm to torn" })}
          {S("bitcrush", "Crush", { hint: "Lo-fi: fewer bits, lower sample rate" })}
        </>
      )}

      {group === "move" && (
        <>
          {S("chorus_mix", "Chorus")}
          {S("phaser_mix", "Phaser")}
          {S("phaser_rate_hz", "Phaser speed", { min: 0.05, max: 8, scale: "log", format: (v) => `${v < 1 ? v.toFixed(2) : v.toFixed(1)} Hz` })}
          {S("tremolo_depth", "Tremolo", { hint: "Volume pulsing in time" })}
          <Row label="Tremolo rate">
            <BeatSelect label="Tremolo rate" value={fx.tremolo_beats ?? 0.5} options={RATES} onChange={(v) => put("tremolo_beats", v)} />
          </Row>
          {S("autopan_depth", "Auto-pan", { hint: "Swings left and right in time" })}
          {S("filter_lfo_depth", "Filter sweep", { hint: "Opens and closes the low-pass in time: wobble" })}
          <Row label="Sweep rate">
            <BeatSelect label="Filter sweep rate" value={fx.filter_lfo_beats ?? 1} options={SWEEPS} onChange={(v) => put("filter_lfo_beats", v)} />
          </Row>
          {S("rotary_leslie", "Leslie", { hint: "Rotating speaker" })}
          <Row label="Leslie speed">
            <Segmented
              label="Leslie speed"
              value={fx.rotary_speed}
              options={[
                { value: "slow", label: "Slow" },
                { value: "fast", label: "Fast" },
              ]}
              onChange={(v) => put("rotary_speed", v)}
            />
          </Row>
        </>
      )}

      {group === "space" && (
        <>
          <ParamSlider
            label="Pan"
            value={track.pan}
            min={-1}
            max={1}
            step={0.02}
            format={panText}
            reset={0}
            interval={33}
            tint="rgba(255,255,255,0.3)"
            onSend={(v) => send({ type: "mix", track_id: id, pan: Math.abs(v) < 0.05 ? 0 : v })}
          />
          {S("stereo_width", "Width", { max: 2, format: (v) => (v < 0.03 ? "mono" : pct(v)), hint: "0% is mono, 100% as it is, 200% extra wide" })}
          {S("delay_mix", "Echo")}
          <Row label="Echo time">
            <BeatSelect label="Echo time" value={fx.delay_beats} options={ECHOES} onChange={(v) => put("delay_beats", v)} />
          </Row>
          {S("delay_feedback", "Echo repeats", { max: 0.9 })}
          {S("reverb_mix", "Reverb")}
          {S("reverb_room", "Room size")}
        </>
      )}

      {group === "dyn" && (
        <>
          {S("compressor_amount", "Compressor", { hint: "Evens out loud and quiet" })}
          {S("sidechain_duck", "Pump", { hint: "Ducks on every beat, like a kick pushing it down" })}
        </>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ voice

const VOCAL_DEFAULT: VocalConfig = {
  vocal_preset: "dry_studio",
  semitone_shift: 0,
  formant_shift: 0,
  add_harmonies: [],
  autotune_strength: 0,
  retune_speed: 0.25,
  tune_to: "scale",
  doubler: 0,
  stutter_beats: 0,
  reverse: false,
  harmony: "",
  voice: "",
  humanize: 0,
  tighten: 0,
};

const CUTS: [string, string, string][] = [
  ["as_sung", "As sung", "One piece, where you sang it"],
  ["chop", "Chop", "Your syllables on a sampler rhythm"],
  ["stutter", "Stutter", "One syllable repeats, then the next"],
  ["offbeat", "Offbeat", "Syllables between the beats"],
];
const HARMONIES: [string, string][] = [
  ["third", "Third"],
  ["fifth", "Fifth"],
  ["sixth", "Sixth"],
  ["low_third", "Low third"],
  ["octave_up", "Octave up"],
  ["octave_down", "Octave down"],
];
const STUTTERS: [number, string][] = [
  [0, "Off"],
  [0.25, "Sixteenth"],
  [0.5, "Eighth"],
  [1, "Quarter"],
];

function VoiceTab({ track }: { track: Track }) {
  const catalog = useStore((s) => s.catalog);
  const id = track.id;
  const v: VocalConfig = { ...VOCAL_DEFAULT, ...(track.vocal ?? {}) };
  const hasTake = !!track.raw_clip_path || !!track.audio_clip_path;

  const set = (args: Record<string, unknown>, drag?: string) =>
    tool("transform_vocal", { track_id: id, ...args }, drag ? { quiet: true, coalesce: `vocal:${id}:${drag}` } : {});

  const library = catalog?.vocal_library?.length ? catalog.vocal_library : (catalog?.vocal_presets ?? []).map((p) => ({ id: p, name: titled(p), cat: "", about: "" }));
  const cats = [...new Set(library.map((p) => p.cat))];
  const about = vocalPreset(catalog, v.vocal_preset)?.about;
  const known = library.some((p) => p.id === v.vocal_preset);

  const choirs = catalog?.harmonies ?? [];
  const choir = choirs.find((h) => h.id === v.harmony);

  const slide = (field: "semitone_shift" | "formant_shift" | "autotune_strength" | "retune_speed" | "doubler" | "humanize" | "tighten") => (n: number) => set({ [field]: n }, field);

  return (
    <div>
      <Row label="Character">
        <select className="field field-sm" aria-label="Voice character" value={v.vocal_preset} onChange={(e) => set({ vocal_preset: e.target.value })}>
          {!known && <option value={v.vocal_preset}>{titled(v.vocal_preset)}</option>}
          {cats.map((c) =>
            c ? (
              <optgroup key={c} label={c}>
                {library
                  .filter((p) => p.cat === c)
                  .map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name}
                    </option>
                  ))}
              </optgroup>
            ) : (
              library
                .filter((p) => p.cat === c)
                .map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))
            ),
          )}
        </select>
      </Row>
      <p className="m-0 min-h-[17px] truncate pb-1 pl-[102px] text-[11.5px] leading-snug text-low" title={about}>
        {about}
      </p>

      <Row label="Choir">
        <select className="field field-sm" aria-label="Choir" value={v.harmony} onChange={(e) => set({ harmony: e.target.value || "none" })}>
          <option value="">Just the lead</option>
          {choirs.map((h) => (
            <option key={h.id} value={h.id}>
              {h.name}
            </option>
          ))}
        </select>
      </Row>
      {choir && (
        <p className="m-0 truncate pb-1 pl-[102px] text-[11.5px] leading-snug text-low" title={choir.about}>
          {choir.about}
        </p>
      )}
      <Row label="Singer" hint="Another voice from the same take. The choir goes along">
        <Segmented
          label="Singer"
          value={v.voice || "natural"}
          options={[
            { value: "natural", label: "You" },
            { value: "female", label: "Female" },
            { value: "male", label: "Male" },
          ]}
          onChange={(s) => set({ voice: s })}
        />
      </Row>

      <ParamSlider label="Pitch" value={v.semitone_shift} min={-12} max={12} step={1} interval={0} reset={0} format={(n) => (n === 0 ? "0" : `${signed(n)} st`)} onSend={slide("semitone_shift")} />
      <ParamSlider
        label="Voice size"
        hint="Formant: lower is a bigger, deeper voice, higher is smaller and brighter"
        value={v.formant_shift}
        min={-6}
        max={6}
        step={0.5}
        interval={0}
        reset={0}
        format={(n) => signed(n) || "0"}
        onSend={slide("formant_shift")}
      />
      <ParamSlider label="Auto-tune" hint="How firmly the voice is pulled onto the notes" value={v.autotune_strength} min={0} max={1} interval={0} reset={0} onSend={slide("autotune_strength")} />
      <ParamSlider
        label="Tune glide"
        hint="How fast it corrects: instant sounds hard and robotic, slow sounds natural"
        value={v.retune_speed}
        min={0}
        max={1}
        interval={0}
        reset={0.25}
        format={(n) => (n < 0.02 ? "instant" : pct(n))}
        onSend={slide("retune_speed")}
      />
      <ParamSlider label="Keep vibrato" hint="How much of your vibrato and drift stays when the voice is tuned" value={v.humanize} min={0} max={1} interval={0} reset={0} onSend={slide("humanize")} />
      <ParamSlider label="Tighten" hint="Pulls the syllables onto the sixteenths" value={v.tighten} min={0} max={1} interval={0} reset={0} onSend={slide("tighten")} />
      <Row label="Tune to">
        <Segmented
          label="Tune to"
          value={v.tune_to}
          options={[
            { value: "scale", label: "Key" },
            { value: "chords", label: "Chords" },
            { value: "chromatic", label: "Any note" },
          ]}
          onChange={(t) => set({ tune_to: t })}
        />
      </Row>
      <ParamSlider label="Doubler" hint="A second, slightly different take on each side" value={v.doubler} min={0} max={1} interval={0} reset={0} onSend={slide("doubler")} />
      <Row label="Stutter" hint="Chops the voice into a rhythm">
        <BeatSelect label="Stutter" value={v.stutter_beats} options={STUTTERS} onChange={(n) => set({ stutter_beats: n })} />
      </Row>
      <Row label="Reverse">
        <Switch label="Reverse" on={v.reverse} onChange={(on) => set({ reverse: on })} />
      </Row>

      <div className="mt-1.5 flex flex-wrap gap-1.5" role="group" aria-label="Harmony voices">
        <span className="w-full text-[12px] text-mid">Extra voices</span>
        {HARMONIES.map(([h, label]) => {
          const on = v.add_harmonies.includes(h);
          return (
            <button
              key={h}
              type="button"
              className="chip"
              aria-pressed={on}
              onClick={() => set({ add_harmonies: on ? v.add_harmonies.filter((x) => x !== h) : [...v.add_harmonies, h] })}
            >
              {label}
            </button>
          );
        })}
      </div>

      {track.take && (
        <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Cut the take">
          <span className="w-full text-[12px] text-mid">Cut the take</span>
          {CUTS.map(([style, label, hint]) => (
            <button key={style} type="button" className="chip" title={hint} onClick={() => tool("rearrange_vocal", { track_id: id, style })}>
              {label}
            </button>
          ))}
        </div>
      )}

      <button type="button" className="btn btn-sm mt-2.5 w-full" title="Count-in, then record into this same track" onClick={() => quickTake("vocal", track.length_bars, id)}>
        {hasTake ? "Sing it again" : "Sing it"}
        <span className="font-normal text-low">{bars(track.length_bars)}</span>
      </button>
    </div>
  );
}

// ------------------------------------------------------------------ shell

interface Props {
  track: Track;
  color: string;
  midiAvailable: boolean;
  tab: InspectorTab;
  onTab: (t: InspectorTab) => void;
}

export function Inspector({ track, color, midiAvailable, tab, onTab }: Props) {
  const tabs = tabsFor(track);
  const active = tabs.includes(tab) ? tab : tabs[0];
  const isLoop = track.patch.engine === "audio_loop";
  const id = track.id;

  return (
    <div className="pop-in pb-2.5 pl-[15px] pr-2 pt-1" style={{ "--tint": color } as CSSProperties}>
      {tabs.length > 1 && (
        <div className="seg mb-2.5" role="tablist" aria-label={`${id} settings`}>
          {tabs.map((t) => (
            <button key={t} type="button" role="tab" aria-selected={active === t} onClick={() => onTab(t)}>
              {TAB_LABEL[t]}
            </button>
          ))}
        </div>
      )}

      {active === "sound" && <SoundTab track={track} />}
      {active === "line" && <LineTab track={track} />}
      {active === "fx" && <FxTab track={track} />}
      {active === "voice" && <VoiceTab track={track} />}

      <div className="mt-2.5 flex items-center gap-1.5 border-t border-white/[0.07] pt-2">
        <button
          type="button"
          className="btn btn-sm"
          title="Make a copy of this track"
          onClick={() => tool("mix_and_arrange", { action: "duplicate", track_ids: [id] })}
        >
          Duplicate
        </button>
        <TrackMoves id={id} />
        {midiAvailable && !isLoop && (
          <button
            type="button"
            className="btn btn-sm"
            aria-pressed={track.midi_out}
            style={track.midi_out ? { borderColor: color, color } : undefined}
            title="Also send this track's notes to the virtual MIDI port"
            onClick={() => send({ type: "track", action: "midi_out", track_id: id, value: !track.midi_out })}
          >
            MIDI out {track.midi_out ? "on" : "off"}
          </button>
        )}
        <span className="flex-1" />
        <button type="button" className="btn btn-sm btn-ghost hover:!bg-err/15 hover:!text-[#ffd5db]" onClick={() => send({ type: "track", action: "remove", track_id: id })}>
          Remove
        </button>
      </div>
    </div>
  );
}
