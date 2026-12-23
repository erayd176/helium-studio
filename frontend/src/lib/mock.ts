// In-browser stand-in for the backend (`?mock=1`). Emits the same messages the real studio
// does, so the whole UI can be developed and demoed without Python or an audio device:
// sound browsing, the inspector's tools, takes, scenes and a history you can jump around in.
//
// Extra flags for looking at single states:  &empty=1  &stopped=1  &ptt=1  &nokey=1  &nomidi=1  &uncal=1
//                                            &count=count_in|recording|processing

import { loopBars } from "./loop";
import type {
  AiAction,
  ClientMsg,
  Countdown,
  FadeInfo,
  FXConfig,
  GenRecipe,
  Hello,
  HistoryEntry,
  MidiMsg,
  NoteEvent,
  SceneInfo,
  ServerMsg,
  SongState,
  StudioConfig,
  SynthPatch,
  ToolCall,
  Track,
  TrackOrigin,
  Trigger,
  VocalConfig,
} from "../types";
import { pitchClass } from "./harmony";
import { CATALOG, ENGINE_INFO, SOUNDS, VOCAL_LIBRARY, hash01, presetParams } from "./mockCatalog";
import type { Link } from "./studio";

type Role = Track["role"];
type Source = HistoryEntry["source"];

const FX: FXConfig = {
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

const VOCAL: VocalConfig = {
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

const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const nowS = () => Date.now() / 1000;
const pretty = (id: string) => id.replace(/_/g, " ");

function soundName(p: SynthPatch): string {
  return SOUNDS.find((s) => s.engine === p.engine && s.preset === p.preset)?.name ?? pretty(p.preset);
}

function patch(sound: string): SynthPatch {
  const [engine, preset] = sound.split("/") as [SynthPatch["engine"], string];
  const entry = SOUNDS.find((s) => s.id === sound);
  const r = (k: string) => hash01(`${sound}:${k}`);
  return {
    engine,
    preset,
    attack: Number((0.002 + r("a") ** 3 * 0.6).toFixed(3)),
    decay: Number((0.08 + r("d") * 0.9).toFixed(3)),
    sustain: Number((0.3 + r("s") * 0.6).toFixed(2)),
    release: Number((0.08 + r("r") ** 2 * 1.6).toFixed(3)),
    cutoff: Number((0.4 + r("c") * 0.55).toFixed(2)),
    resonance: Number((r("q") * 0.5).toFixed(2)),
    detune: Number((r("u") * 0.4).toFixed(2)),
    params: {},
    sf2_program: entry?.sf2_program ?? null,
    sf2_bank: entry?.sf2_bank ?? null,
    sf2_file: entry?.sf2_file ?? null,
    midi_channel: null,
  };
}

function track(id: string, role: Role, p: SynthPatch, gain: number, pan = 0): Track {
  return {
    id,
    role,
    patch: p,
    length_bars: 4,
    notes: [],
    audio_clip_path: null,
    raw_clip_path: null,
    clip_bpm: null,
    vocal: null,
    origin: "",
    hum: null,
    sample_path: null,
    sample_root: null,
    fx: { ...FX },
    gain,
    pan,
    muted: false,
    solo: false,
    midi_out: false,
    gen: null,
  };
}

function emptySong(): SongState {
  return { bpm: 122, key: "D", mode: "minor", swing: 0.08, playing: false, progression: [], tracks: {}, scenes: [], scene: null };
}

// ------------------------------------------------------------------ a small groove generator

const PC: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

/** "Dm7" → pitch classes of the chord, root first. */
function chordTones(symbol: string): number[] {
  const m = /^([A-G])([#b]?)(.*)$/.exec(symbol.trim());
  if (!m) return [2, 5, 9, 0];
  const root = (PC[m[1]] + (m[2] === "#" ? 1 : m[2] === "b" ? 11 : 0)) % 12;
  const q = m[3];
  let iv = [0, 4, 7];
  if (/^maj7/i.test(q)) iv = [0, 4, 7, 11];
  else if (/^m7/.test(q)) iv = [0, 3, 7, 10];
  else if (/^m(?!aj)/.test(q)) iv = [0, 3, 7];
  else if (/^(7|9|13)/.test(q)) iv = [0, 4, 7, 10];
  else if (/dim/.test(q)) iv = [0, 3, 6];
  else if (/sus/.test(q)) iv = [0, 5, 7];
  return iv.map((i) => (root + i) % 12);
}

function rng(seed: string): () => number {
  let a = Math.floor(hash01(seed) * 0xffffffff) || 1;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function chordPerBar(song: SongState, bars: number): string[] {
  const flat: string[] = [];
  for (const s of song.progression) for (let i = 0; i < s.bars; i++) flat.push(s.chord);
  if (!flat.length) flat.push("Dm7");
  return Array.from({ length: bars }, (_, i) => flat[i % flat.length]);
}

/** Put a pitch class at or above `floor`. */
const above = (pc: number, floor: number) => floor + ((pc - (floor % 12) + 12) % 12);

function generate(song: SongState, role: Role, g: GenRecipe, bars: number): NoteEvent[] {
  const r = rng(`${g.style}:${g.variation}:${bars}`);
  const d = clamp(g.density, 0, 1);
  const out: NoteEvent[] = [];
  const note = (beat: number, duration: number, pitch: number, velocity: number) => {
    if (beat < bars * 4) out.push({ beat: Math.round(beat * 1000) / 1000, duration, pitch, velocity: Math.round(clamp(velocity, 1, 127)) });
  };
  const chords = chordPerBar(song, bars);
  const shift = g.octave * 12;

  for (let bar = 0; bar < bars; bar++) {
    const b0 = bar * 4;
    const tones = chordTones(chords[bar]);
    if (role === "drums") {
      const four = /disco|house|909/.test(g.style);
      const kicks = four ? [0, 1, 2, 3] : g.style === "breakbeat" ? [0, 1.5, 2.75] : [0, 2.5];
      kicks.forEach((k) => note(b0 + k, 0.25, 36, 118));
      if (!four && d > 0.5 && r() < d) note(b0 + 3.5, 0.25, 36, 96);
      [1, 3].forEach((s) => note(b0 + s, 0.25, g.style === "house_909" ? 39 : 38, 106));
      for (let s = 0; s < 16; s++) {
        const beat = s / 4;
        const off = s % 4 === 2;
        if (off && four) note(b0 + beat, 0.25, 46, 90);
        else if (s % 2 === 0 || r() < d * 0.9) note(b0 + beat, 0.12, 42, s % 4 === 0 ? 74 : 52 + r() * 16);
      }
      if (d > 0.6 && bar % 2 === 1) note(b0 + 3.75, 0.12, 38, 60);
    } else if (role === "percussion") {
      const step = /8ths/.test(g.style) ? 0.5 : /claps/.test(g.style) ? 2 : 0.25;
      const pitch = /shaker/.test(g.style) ? 70 : /claps/.test(g.style) ? 39 : 54;
      for (let beat = /claps/.test(g.style) ? 1 : 0; beat < 4; beat += step) {
        if (step < 0.5 && r() > 0.55 + d * 0.45) continue;
        note(b0 + beat, 0.1, pitch, (beat * 2) % 2 === 1 ? 96 : 58 + r() * 14);
      }
    } else if (role === "bass") {
      const root = above(tones[0], 36) + shift;
      const fifth = above(tones[2 % tones.length], root);
      if (g.style === "sub_long") note(b0, 3.75, root - 12 < 28 ? root : root - 12, 104);
      else if (g.style === "octave_disco") for (let s = 0; s < 8; s++) note(b0 + s / 2, 0.4, root + (s % 2 ? 12 : 0), s % 2 ? 108 : 96);
      else if (g.style === "root_eighths") for (let s = 0; s < 8; s++) note(b0 + s / 2, 0.42, s === 7 && r() < d ? fifth : root, s % 2 ? 84 : 100);
      else {
        // funk: root on the one, syncopated answers that get busier with density
        note(b0, 0.4, root, 112);
        for (let s = 2; s < 16; s++) {
          if (r() > 0.16 + d * 0.5) continue;
          const pick = r();
          note(b0 + s / 4, 0.22, pick < 0.5 ? root : pick < 0.75 ? root + 12 : pick < 0.9 ? fifth : root + 10, 78 + r() * 34);
        }
      }
    } else if (role === "chords") {
      const voiced = tones.map((pc) => above(pc, 55) + shift).sort((a, b) => a - b);
      const hit = (beat: number, dur: number, vel: number) => voiced.forEach((p) => note(b0 + beat, dur, p, vel));
      if (/pad|ballad/.test(g.style)) {
        const held = bar > 0 && chords[bar - 1] === chords[bar] && g.style !== "piano_ballad";
        if (!held) {
          let len = 1;
          while (bar + len < bars && chords[bar + len] === chords[bar] && g.style !== "piano_ballad") len++;
          hit(0, len * 4 - 0.1, 84);
        }
        if (g.style === "piano_ballad" && d > 0.3) [2, 3].forEach((b) => r() < d && note(b0 + b, 0.9, voiced[voiced.length - 1] + 12 - Math.floor(r() * 3) * 2, 70));
      } else if (g.style === "organ_chops") {
        [0.5, 1.5, 2.5, 3.5].forEach((b) => (b === 0.5 || r() < 0.45 + d * 0.5) && hit(b, 0.3, 88));
      } else {
        [0, 1.5, 2.75].forEach((b) => hit(b, 0.35, 96));
        if (r() < d) hit(3.5, 0.3, 84);
      }
    } else if (role === "arp") {
      const ladder = [...tones, ...tones.map((t) => t + 12)].map((pc) => above(pc % 12, 67) + (pc >= 12 ? 12 : 0) + shift).sort((a, b) => a - b);
      const step = g.style === "broken_chord" ? 0.5 : 0.25;
      let i = 0;
      for (let beat = 0; beat < 4; beat += step) {
        if (g.style === "sparkle_up") i = Math.round(beat / step) % ladder.length;
        else if (g.style === "pulse_16ths") i = (Math.round(beat / step) * 3) % ladder.length;
        else i = [0, 2, 1, 3, 2, 4, 3, 5][Math.round(beat / step) % 8] % ladder.length;
        if (r() > 0.45 + d * 0.6) continue;
        note(b0 + beat, step * 0.8, ladder[i], (beat * 4) % 4 === 0 ? 100 : 74 + r() * 10);
      }
    } else {
      // melody: a call in the first half of the bar, an answer in every other one
      const scale = [0, 2, 3, 5, 7, 8, 10].map((s) => (PC[song.key[0]] ?? 2) + s);
      const pool = scale.map((pc) => above(pc % 12, 69) + shift);
      const lazy = g.style === "lazy_lead";
      let beat = bar % 2 === 0 ? 0 : lazy ? 1 : 0.5;
      let idx = Math.floor(r() * pool.length);
      const until = bar % 2 === 0 ? 2.5 + d : 1.5 + d * 2.5;
      while (beat < until) {
        const dur = lazy ? (r() < 0.5 ? 1 : 1.5) : r() < 0.55 ? 0.5 : r() < 0.6 ? 0.25 : 1;
        idx = clamp(idx + Math.round((r() - 0.5) * 4), 0, pool.length - 1);
        note(b0 + beat, dur * 0.9, pool[idx], 84 + r() * 26);
        beat += dur;
      }
    }
  }
  return out;
}

/** A "performance" that is a little off the grid: reading it again with other settings moves it. */
function readTake(song: SongState, t: Track): NoteEvent[] {
  const h = t.hum ?? { grid: 0.25, snap: "scale" as const, strength: 1, start_beat: 0 };
  const r = rng(`take:${t.id}:${t.raw_clip_path}`);
  const total = t.length_bars * 4;
  const out: NoteEvent[] = [];
  const place = (raw: number) => {
    const q = Math.round(raw / h.grid) * h.grid;
    return clamp(raw + (q - raw) * h.strength, 0, total - 0.05);
  };
  if (t.origin === "beatbox") {
    for (let beat = 0; beat < total; beat += 0.5) {
      const slop = (r() - 0.5) * 0.14;
      const inBar = beat % 4;
      if (inBar === 0 || inBar === 2.5) out.push({ beat: place(beat + slop), duration: 0.2, pitch: 36, velocity: 112 });
      else if (inBar === 1 || inBar === 3) out.push({ beat: place(beat + slop), duration: 0.2, pitch: 38, velocity: 104 });
      if (r() < 0.8) out.push({ beat: place(beat + (r() - 0.5) * 0.12), duration: 0.1, pitch: 42, velocity: 60 + Math.round(r() * 24) });
    }
    return out.sort((a, b) => a.beat - b.beat);
  }
  const scale = [0, 2, 3, 5, 7, 8, 10].map((s) => ((PC[song.key[0]] ?? 2) + s) % 12);
  const chords = chordPerBar(song, t.length_bars);
  let pitch = 69 + Math.floor(r() * 5);
  let beat = 0.5 * Math.floor(r() * 2);
  while (beat < total - 0.4) {
    const dur = [0.5, 0.75, 1, 1.5][Math.floor(r() * 4)];
    pitch = clamp(pitch + Math.round((r() - 0.5) * 7), 62, 81);
    let p = pitch;
    if (h.snap !== "chromatic") {
      const allowed = h.snap === "chords" ? chordTones(chords[Math.min(chords.length - 1, Math.floor(beat / 4))]) : scale;
      while (!allowed.includes(p % 12)) p--;
    }
    out.push({ beat: Math.round(place(beat + (r() - 0.5) * 0.2) * 1000) / 1000, duration: dur * 0.85, pitch: p, velocity: 80 + Math.round(r() * 30) });
    beat += dur + (r() < 0.25 ? 0.5 : 0);
  }
  return out;
}

// ------------------------------------------------------------------ the mock studio

interface SceneData {
  name: string;
  tracks: Record<string, { notes: NoteEvent[]; length_bars: number; muted: boolean; gen: GenRecipe | null }>;
}
interface Snapshot {
  song: SongState;
  scenes: Record<string, SceneData>;
}
interface Step extends Snapshot {
  entry: HistoryEntry;
  key?: string;
}
interface ToolResult {
  ok: boolean;
  result: string;
  /** what the history says changed; empty = nothing to undo */
  detail: string;
  label?: string;
  source?: Source;
}

const ROLE_ID: Record<Role, string> = { chords: "keys", bass: "bass", melody: "lead", arp: "arp", drums: "drums", percussion: "perc", vocal: "vocal" };
const DECAY: Record<Role, number> = { drums: 9, percussion: 13, bass: 5, chords: 1.8, arp: 8, melody: 4, vocal: 3 };

export class MockLink implements Link {
  private song: SongState;
  private scenes: Record<string, SceneData> = {};
  private base: Snapshot;
  private steps: Step[] = [];
  private index = 0;
  private config: StudioConfig;
  private rev = 1;
  private pos = 0;
  private last = performance.now();
  private timer: number;
  private env: Record<string, number> = {};
  private held = false;
  private duck = 0;
  private mic = 0;
  private seq = 1;
  private sessions = ["disco sketch", "late night organ"];
  private voiceId: string | null = null;
  private timeouts: number[] = [];
  private takeTimers: number[] = [];
  private taking: Countdown | null = null;
  private midi: MidiMsg = { type: "midi", inputs: ["Launchkey Mini MK3"], map: { "cc:0:21": "fader:1", "cc:0:22": "fader:2", "note:9:36": "scene:1" }, learning: null, armed: null };
  /** a scene that waits for its bar */
  private queued: { slot: string; bar: number } | null = null;
  /** `from` = the bar it starts on */
  private fades: (Omit<FadeInfo, "progress"> & { from: number })[] = [];
  private recordingFrom: number | null = null;

  constructor(private emit: (m: ServerMsg) => void) {
    const q = new URLSearchParams(location.search);
    this.song = emptySong();
    this.base = { song: clone(this.song), scenes: {} };
    if (!q.has("empty")) this.seed();
    if (q.has("stopped")) this.song.playing = false;
    this.held = q.has("ptt");
    this.config = {
      sample_rate: 44100,
      block_size: 512,
      model: "gemini-helium",
      has_api_key: !q.has("nokey"),
      audio_ok: true,
      output_device: "default",
      input_device: "default",
      has_studio_mic: true,
      mic_source: "studio",
      mic_source_setting: "auto",
      latency_ms: 60,
      sf2: "FluidR3_GM.sf2",
      midi_out: true,
      master_gain: 0.9,
      launch_bars: 1,
      low_delay: false,
      metronome: false,
      key_source: q.has("nokey") ? null : "env",
      calibrated: !q.has("uncal"),
      data_dir: "~/.local/share/helium-studio",
    };
    if (q.has("nomidi")) this.midi = { ...this.midi, inputs: [], map: {} };
    const hello: Hello = {
      type: "hello",
      version: "mock",
      config: this.config,
      catalog: CATALOG,
      devices: {
        inputs: [
          { id: 4, name: "Digital Microphone" },
          { id: 7, name: "default" },
        ],
        outputs: [
          { id: 3, name: "Speakers" },
          { id: 7, name: "default" },
        ],
      },
      sessions: this.sessions,
      actions: q.has("empty") ? [] : this.seedFeed(),
      history: this.historyMsg(),
      midi: this.midi,
      files: [],
    };
    emit(hello);
    this.pushState();
    const count = q.get("count");
    if (count) {
      this.emit({
        type: "countdown",
        mode: "vocal_record",
        phase: count as Countdown["phase"],
        beats_left: count === "count_in" ? 3 : 9,
        bars: 4,
        track_id: "vocal_1",
        progress: count === "recording" ? 0.44 : 0,
      });
    }
    this.timer = window.setInterval(() => this.tick(), 1000 / 30);
  }

  // ---------------------------------------------------------------- the demo session

  /** Builds the demo the way a session really grows, one history step at a time. */
  private seed(): void {
    const s = this.song;
    const ago = (minutes: number) => nowS() - minutes * 60;
    const step = (label: string, detail: string, source: Source, minutes: number) => {
      this.sync();
      this.steps.push({ entry: { label, detail, source, t: ago(minutes) }, song: clone(this.song), scenes: clone(this.scenes) });
      this.index = this.steps.length;
    };

    s.playing = true;
    s.progression = [
      { chord: "Dm7", bars: 2 },
      { chord: "Fmaj7", bars: 1 },
      { chord: "G", bars: 1 },
    ];
    this.addGenerated("chords", "chords", "poly_synth/disco_pad", "disco_pad", 0.7, -0.15);
    step("D minor, 122 BPM disco pad", "122 bpm · D minor · + chords (Disco Pad)", "voice", 14);

    s.tracks.chords.patch = patch("organ/hammond_b3");
    s.tracks.chords.gen = { style: "organ_chops", octave: 0, density: 0.6, variation: 0, auto_bars: true };
    s.tracks.chords.notes = generate(s, "chords", s.tracks.chords.gen, 4);
    s.tracks.chords.fx = { ...FX, rotary_leslie: 0.7, rotary_speed: "fast", phaser_mix: 0.35 };
    step("swap to a Hammond organ with Leslie and phaser", "chords → Hammond B3 · leslie, phaser", "voice", 12.5);

    this.addGenerated("bass", "bass", "fm_piano/slap_bass", "funk_slap_bass", 0.82, 0, 0.7);
    this.addGenerated("drums", "drums", "drum_synth/disco_drums", "disco_drums", 0.85);
    step("add a funky slap bass and disco drums", "+ bass (Slap Bass) · + drums (Disco Kit)", "text", 11);

    this.addGenerated("keys", "chords", "struck/felt_piano", "house_stabs", 0.6, 0.2);
    step("Added Felt Piano", "+ keys (Felt Piano)", "ui", 8);

    this.addGenerated("arp", "arp", "wavetable/glass_arp", "pulse_16ths", 0.5, 0.3, 0.7);
    s.tracks.arp.fx = { ...FX, delay_mix: 0.28, delay_beats: 0.75, stereo_width: 1.5, filter_lfo_depth: 0.3, filter_lfo_beats: 8 };
    step("a glassy arp on top with a dotted echo", "+ arp (Glass Pluck) · echo, filter sweep", "voice", 6);

    this.addTake("hum", "hum_1", 2);
    s.tracks.hum_1.patch = patch("plucked/nylon_guitar");
    step("Hummed a melody", `+ hum 1 · ${s.tracks.hum_1.notes.length} notes over 2 bars`, "take", 4.2);

    this.scenes["1"] = { name: "Intro", tracks: this.sceneTracks((id) => id !== "chords" && id !== "keys") };
    this.scenes["2"] = { name: "Full", tracks: this.sceneTracks(() => false) };
    this.scenes["3"] = { name: "", tracks: this.sceneTracks((id) => id !== "drums" && id !== "bass") };
    s.scene = "2";
    step("Saved scenes 1 to 3", "Intro · Full · drums and bass", "scene", 3);

    this.addTake("vocal", "vocal_1", 4);
    s.tracks.vocal_1.vocal = { ...VOCAL, vocal_preset: "bright_pop_female", formant_shift: 2, add_harmonies: ["third", "fifth"], autotune_strength: 0.4 };
    step("Sang a loop", "+ vocal 1 · 4 bars · Bright Pop, thirds and fifths", "take", 1.4);

    s.tracks.chords.fx.sidechain_duck = 0.4;
    step("make the organ pump with the kick", "chords: pump 40%", "voice", 0.6);
  }

  private seedFeed(): AiAction[] {
    const base = { type: "ai_action" as const, status: "done" as const, error: null };
    const t = (minutes: number) => nowS() - minutes * 60;
    return [
      {
        ...base,
        id: "old1",
        source: "text",
        transcript: "lo-fi beat in C, 78 bpm",
        tool_calls: [{ name: "set_session", args: { bpm: 78, key: "C", mode: "major" }, ok: true, result: "78 bpm, C major" }],
        reply: "Slow and dusty. Drums next?",
        latency_ms: 1210,
        t: t(60 * 26),
        old: true,
      },
      {
        ...base,
        id: "old2",
        source: "voice",
        transcript: "save this as sunday sketch",
        tool_calls: [],
        reply: "Saved as “sunday sketch”.",
        latency_ms: 640,
        t: t(60 * 25.6),
        old: true,
      },
      {
        ...base,
        id: "seed1",
        source: "voice",
        transcript: "D minor, 122 BPM disco pad",
        tool_calls: [
          { name: "set_session", args: { bpm: 122, key: "D", mode: "minor", progression: [{ chord: "Dm7", bars: 2 }, { chord: "Fmaj7", bars: 1 }, { chord: "G", bars: 1 }], playing: true }, ok: true, result: "122 bpm, D minor, 4-bar progression" },
          { name: "generate_groove_track", args: { track_id: "chords", role: "chords", engine: "poly_synth", preset: "disco_pad", style_pattern: "disco_pad" }, ok: true, result: "chords: 12 notes over 4 bars" },
        ],
        reply: "Disco pad is in. Want drums under it?",
        latency_ms: 1380,
        t: t(14),
      },
      {
        ...base,
        id: "seed2",
        source: "voice",
        transcript: "swap to a Hammond organ with Leslie and phaser",
        tool_calls: [
          { name: "change_instrument_patch", args: { track_id: "chords", engine: "organ", preset: "hammond_b3" }, ok: true, result: "chords → organ / hammond_b3" },
          { name: "set_track_fx", args: { track_id: "chords", rotary_leslie: 0.7, rotary_speed: "fast", phaser_mix: 0.35 }, ok: true, result: "leslie 0.7 fast, phaser 0.35" },
        ],
        reply: "Hammond with a fast Leslie, landing on the next bar.",
        latency_ms: 1120,
        t: t(12.5),
      },
      {
        ...base,
        id: "seed3",
        source: "text",
        transcript: "add a funky slap bass and disco drums",
        tool_calls: [
          { name: "generate_groove_track", args: { track_id: "bass", role: "bass", engine: "fm_piano", preset: "slap_bass", style_pattern: "funk_slap_bass", density: 0.7 }, ok: true, result: "bass: 38 notes over 4 bars" },
          { name: "generate_groove_track", args: { track_id: "drums", role: "drums", engine: "drum_synth", preset: "disco_drums", style_pattern: "disco_drums" }, ok: true, result: "drums: 112 hits over 4 bars" },
        ],
        reply: "Slap bass and four-on-the-floor are in.",
        latency_ms: 1540,
        t: t(11),
      },
      {
        ...base,
        id: "seed4",
        source: "voice",
        transcript: "make the organ pump with the kick",
        tool_calls: [{ name: "set_track_fx", args: { track_id: "chords", sidechain_duck: 0.4 }, ok: true, result: "pump 0.4" }],
        reply: "The organ ducks on every beat now.",
        latency_ms: 980,
        t: t(0.6),
      },
    ];
  }

  // ---------------------------------------------------------------- song helpers

  private freeId(stem: string, numbered = false): string {
    if (!numbered && !this.song.tracks[stem]) return stem;
    for (let n = numbered ? 1 : 2; ; n++) if (!this.song.tracks[`${stem}_${n}`]) return `${stem}_${n}`;
  }

  private addGenerated(id: string, role: Role, sound: string, style: string, gain: number, pan = 0, density = 0.5): Track {
    const t = track(id, role, patch(sound), gain, pan);
    t.gen = { style, octave: 0, density, variation: 0, auto_bars: true };
    t.notes = generate(this.song, role, t.gen, t.length_bars);
    this.song.tracks[id] = t;
    return t;
  }

  private addTake(kind: "hum" | "vocal" | "beatbox" | "sample", id: string, bars: number): Track {
    const old = this.song.tracks[id];
    let t: Track;
    if (kind === "vocal") {
      t = old ?? track(id, "vocal", { ...patch("audio_loop/vocal_loop"), params: {} }, 0.8);
      t.vocal = t.vocal ?? { ...VOCAL };
      t.audio_clip_path = `recordings/${id}.wav`;
      t.clip_bpm = this.song.bpm;
    } else if (kind === "sample") {
      t = old ?? track(id, "melody", { ...patch("voice_sampler/my_voice") }, 0.75);
      t.origin = "sample";
      t.sample_path = `recordings/${id}.wav`;
      t.sample_root = 57;
      if (!old) {
        t.gen = { style: "lazy_lead", octave: 0, density: 0.5, variation: 0, auto_bars: true };
        t.length_bars = 4;
        t.notes = generate(this.song, "melody", t.gen, 4);
      }
    } else {
      t = old ?? track(id, kind === "hum" ? "melody" : "drums", patch(kind === "hum" ? "poly_synth/lead_saw" : "drum_synth/live_drums"), 0.78);
      t.origin = kind as TrackOrigin;
      t.hum = t.hum ?? { grid: 0.25, snap: "scale", strength: 1, start_beat: 0 };
    }
    if (kind !== "sample") {
      t.length_bars = bars;
      t.raw_clip_path = `recordings/${id}_raw_${this.seq++}.wav`;
    }
    if (kind === "hum" || kind === "beatbox") t.notes = readTake(this.song, t);
    this.song.tracks[id] = t;
    return t;
  }

  private sceneTracks(muted: (id: string) => boolean): SceneData["tracks"] {
    const out: SceneData["tracks"] = {};
    for (const t of Object.values(this.song.tracks)) out[t.id] = { notes: clone(t.notes), length_bars: t.length_bars, muted: muted(t.id) || t.muted, gen: clone(t.gen) };
    return out;
  }

  /** Derived, read-only parts of the state the real studio also computes. */
  private sync(): void {
    const list: SceneInfo[] = Object.entries(this.scenes)
      .sort(([a], [b]) => Number(a) - Number(b))
      .map(([slot, sc]) => ({ slot, name: sc.name, tracks: Object.values(sc.tracks).filter((x) => !x.muted).length }));
    this.song.scenes = list;
    if (this.song.scene && !this.scenes[this.song.scene]) this.song.scene = null;
    for (const t of Object.values(this.song.tracks)) {
      t.patch_view = { ...presetParams(t.patch.engine, t.patch.preset), ...t.patch.params };
    }
  }

  // ---------------------------------------------------------------- outbound helpers

  private pushState(): void {
    this.sync();
    this.rev++;
    this.emit({ type: "state", song: clone(this.song), rev: this.rev, can_undo: this.index > 0, can_redo: this.index < this.steps.length });
  }

  private historyMsg(): { type: "history"; entries: HistoryEntry[]; index: number } {
    return { type: "history", entries: this.steps.map((s) => s.entry), index: this.index };
  }

  /** One undo step. Repeats with the same `key` (a drag) fold into the step before. */
  private commit(label: string, detail: string, source: Source, key?: string): void {
    this.sync();
    const top = this.steps[this.index - 1];
    if (key && top && top.key === key && this.index === this.steps.length) {
      top.song = clone(this.song);
      top.scenes = clone(this.scenes);
      top.entry = { ...top.entry, detail, t: nowS() };
    } else {
      this.steps.length = this.index;
      this.steps.push({ entry: { label, detail, source, t: nowS() }, song: clone(this.song), scenes: clone(this.scenes), key });
      this.index = this.steps.length;
    }
    this.pushState();
    this.emit(this.historyMsg());
  }

  private jump(to: number): void {
    const index = clamp(Math.round(to), 0, this.steps.length);
    if (index === this.index) return;
    const snap = index === 0 ? this.base : this.steps[index - 1];
    const playing = this.song.playing;
    this.song = clone(snap.song);
    this.song.playing = playing;
    this.scenes = clone(snap.scenes);
    this.index = index;
    this.pushState();
    this.emit(this.historyMsg());
  }

  private later(ms: number, fn: () => void): void {
    this.timeouts.push(window.setTimeout(fn, ms));
  }

  private action(a: Partial<AiAction> & { id: string }): void {
    this.emit({
      type: "ai_action",
      status: "done",
      source: "text",
      transcript: "",
      tool_calls: [],
      reply: "",
      error: null,
      latency_ms: null,
      t: nowS(),
      ...a,
    });
  }

  private toast(level: "info" | "success" | "warn" | "error", message: string): void {
    this.emit({ type: "toast", level, message });
  }

  // ---------------------------------------------------------------- the studio tools

  private runTool(name: string, a: Record<string, unknown>): ToolResult {
    const song = this.song;
    const num = (k: string) => (typeof a[k] === "number" ? (a[k] as number) : undefined);
    const str = (k: string) => (typeof a[k] === "string" ? (a[k] as string) : undefined);
    const fail = (result: string): ToolResult => ({ ok: false, result, detail: "" });
    const find = (): Track | undefined => song.tracks[String(a.track_id ?? "")];

    switch (name) {
      case "set_session": {
        const said: string[] = [];
        const bpm = num("bpm");
        if (bpm) {
          song.bpm = clamp(bpm, 40, 220);
          said.push(`${song.bpm} bpm`);
        }
        const key = str("key");
        const mode = str("mode");
        if (key || mode) {
          const by = key ? ((pitchClass(key) - pitchClass(song.key) + 18) % 12) - 6 : 0;
          if (key) song.key = key;
          if (mode) song.mode = mode;
          said.push(`${song.key} ${song.mode}`);
          if (by) {
            const names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
            song.progression = song.progression.map((s) => ({ ...s, chord: s.chord.replace(/^[A-G][#b]?/, (r) => names[(pitchClass(r) + by + 12) % 12]) }));
            for (const t of Object.values(song.tracks)) {
              if (t.role !== "drums" && t.role !== "percussion" && !t.gen) t.notes = t.notes.map((n) => ({ ...n, pitch: n.pitch + by }));
            }
          }
        }
        if (num("swing") !== undefined) {
          song.swing = clamp(num("swing")!, 0, 0.5);
          said.push(`swing ${Math.round(song.swing * 100)}%`);
        }
        if (Array.isArray(a.progression)) {
          song.progression = (a.progression as SongState["progression"]).map((s) => ({ chord: s.chord, bars: s.bars || 1 }));
          said.push(`chords ${song.progression.map((s) => s.chord).join(" ")}`);
        }
        if (key || mode || a.progression) {
          for (const t of Object.values(song.tracks)) if (t.gen && t.role !== "drums" && t.role !== "percussion") t.notes = generate(song, t.role, t.gen, t.length_bars);
        }
        return { ok: true, result: said.join(", ") || "session unchanged", detail: said.join(" · "), label: "Session" };
      }

      case "set_loop_length": {
        const bars = clamp(Math.round(num("bars") ?? 4), 1, 32);
        for (const t of Object.values(song.tracks)) {
          if (t.patch.engine === "audio_loop") continue;
          const out: NoteEvent[] = [];
          for (let off = 0; off < bars; off += t.length_bars) for (const n of t.notes) if (n.beat + off * 4 < bars * 4) out.push({ ...n, beat: n.beat + off * 4 });
          t.notes = out;
          t.length_bars = bars;
        }
        return { ok: true, result: `the loop is ${bars} bars long`, detail: `${bars} bars`, label: "Loop length" };
      }

      case "fade": {
        const kinds: Record<string, FadeInfo["kind"]> = { fade_in: "in", fade_out: "out", open_filter: "open", close_filter: "close", filter_sweep: "sweep", build_up: "build" };
        const action = str("action") ?? "";
        if (action === "stop") {
          this.fades = [];
          return { ok: true, result: "stopped the fade", detail: "" };
        }
        const kind = kinds[action];
        if (!kind) return fail(`unknown fade '${action}'`);
        const bars = clamp(Math.round(num("bars") ?? 4), 1, 32);
        const ids = Array.isArray(a.track_ids) ? (a.track_ids as string[]) : [""];
        const from = Math.floor(this.pos / 4) + 1;
        this.fades = [...this.fades.filter((f) => !ids.includes(f.track)), ...ids.map((track) => ({ track, kind, bars, from }))];
        return { ok: true, result: `${pretty(action)} over ${bars} bars`, detail: "" };
      }

      case "keep_played":
        return fail("nothing was played on a keyboard yet");

      case "change_instrument_patch": {
        const t = find();
        if (!t) return fail("no such track");
        const p = t.patch;
        const before = soundName(p);
        const engine = str("engine");
        const preset = str("preset");
        const changed: string[] = [];
        if (engine || preset) {
          const next = patch(`${engine ?? p.engine}/${preset ?? p.preset}`);
          if (num("sf2_program") !== undefined) next.sf2_program = num("sf2_program")!;
          t.patch = { ...next, midi_channel: p.midi_channel };
          return { ok: true, result: `${t.id} → ${soundName(t.patch)}`, detail: `${pretty(t.id)}: ${before} → ${soundName(t.patch)}`, label: `Sound for ${pretty(t.id)}` };
        }
        for (const k of ["attack", "decay", "sustain", "release", "cutoff", "resonance", "detune"] as const) {
          const v = num(k);
          if (v === undefined) continue;
          p[k] = k === "attack" || k === "decay" || k === "release" ? clamp(v, 0.001, 8) : clamp(v, 0, 1);
          changed.push(k);
        }
        if (a.params && typeof a.params === "object") {
          for (const [k, v] of Object.entries(a.params as Record<string, number | string | boolean>)) {
            p.params[k] = v;
            changed.push(k);
          }
        }
        const specs = ENGINE_INFO.find((e) => e.id === p.engine)?.params ?? [];
        const view = { ...presetParams(p.engine, p.preset), ...p.params };
        if (a.reset) {
          t.patch = { ...patch(`${p.engine}/${p.preset}`), midi_channel: p.midi_channel };
          return { ok: true, result: `${t.id}: back to the preset`, detail: `${pretty(t.id)}: ${before} reset`, label: `Reset ${pretty(t.id)}` };
        }
        if (a.randomize || num("mutate") !== undefined) {
          const amt = a.randomize ? 1 : clamp(num("mutate") ?? 0.35, 0, 1);
          const drift = (v: number, lo: number, hi: number) => clamp(a.randomize ? lo + Math.random() * (hi - lo) : v + (Math.random() - 0.5) * (hi - lo) * amt, lo, hi);
          for (const k of ["sustain", "cutoff", "resonance", "detune"] as const) p[k] = Number(drift(p[k], 0, 1).toFixed(2));
          for (const k of ["attack", "decay", "release"] as const) p[k] = Number(clamp(p[k] * Math.pow(2, (Math.random() - 0.5) * 4 * amt), 0.001, 4).toFixed(3));
          for (const s of specs) {
            const cur = view[s.key];
            if (s.kind === "choice") {
              if (Math.random() < amt * 0.6) p.params[s.key] = s.choices?.[Math.floor(Math.random() * (s.choices.length || 1))] ?? "";
            } else if (s.kind === "bool") {
              if (Math.random() < amt * 0.4) p.params[s.key] = !cur;
            } else {
              const v = drift(typeof cur === "number" ? cur : s.min, s.min, s.max);
              p.params[s.key] = s.kind === "int" ? Math.round(v) : Number(v.toFixed(2));
            }
          }
          const word = a.randomize ? "surprise" : "mutated";
          return { ok: true, result: `${t.id}: ${word}`, detail: `${pretty(t.id)}: ${before}, ${word}`, label: a.randomize ? `Surprise on ${pretty(t.id)}` : `Mutate ${pretty(t.id)}` };
        }
        return { ok: true, result: `${t.id}: ${changed.join(", ")}`, detail: `${pretty(t.id)}: ${changed.map(pretty).join(", ")}`, label: `Shape ${pretty(t.id)}` };
      }

      case "set_track_fx": {
        const t = find();
        if (!t) return fail("no such track");
        const fx = t.fx as unknown as Record<string, unknown>;
        const changed: string[] = [];
        for (const [k, v] of Object.entries(a)) {
          if (k === "track_id" || !(k in FX) || fx[k] === v) continue;
          fx[k] = v;
          changed.push(k);
        }
        const text = changed.length > 3 ? `${changed.length} effect settings` : changed.map((k) => pretty(k).replace(/ (mix|depth|amount|hz|db)$/, "")).join(", ");
        return { ok: true, result: changed.map((k) => `${k} ${String(fx[k])}`).join(", ") || "no change", detail: changed.length ? `${pretty(t.id)}: ${text}` : "", label: `Effects on ${pretty(t.id)}` };
      }

      case "generate_groove_track": {
        const style = str("style_pattern");
        let t = a.new ? undefined : find();
        const info = style ? CATALOG.style_info.find((s) => s.id === style) : undefined;
        const role = (str("role") as Role | undefined) ?? t?.role ?? info?.role ?? "chords";
        const made = !t;
        if (!t) {
          const sound = str("engine") && str("preset") ? `${str("engine")}/${str("preset")}` : info ? `${info.engine}/${info.preset}` : "poly_synth/disco_pad";
          t = track(this.freeId(str("track_id") ?? ROLE_ID[role]), role, patch(sound), 0.72);
          if (num("sf2_program") !== undefined) t.patch.sf2_program = num("sf2_program")!;
          song.tracks[t.id] = t;
        } else if (str("engine") && str("preset")) {
          t.patch = patch(`${str("engine")}/${str("preset")}`);
        }
        const prev = t.gen;
        const gen: GenRecipe = {
          style: style ?? prev?.style ?? CATALOG.styles[role]?.[0] ?? "disco_pad",
          octave: clamp(Math.round(num("octave") ?? prev?.octave ?? 0), -2, 2),
          density: clamp(num("density") ?? prev?.density ?? 0.5, 0, 1),
          variation: Math.round(num("variation") ?? prev?.variation ?? 0),
          auto_bars: num("length_bars") === undefined ? (prev?.auto_bars ?? true) : false,
        };
        if (num("length_bars") !== undefined) t.length_bars = clamp(Math.round(num("length_bars")!), 1, 32);
        t.gen = gen;
        t.notes = generate(song, t.role, gen, t.length_bars);
        const what = `${t.notes.length} notes over ${t.length_bars} bars`;
        return {
          ok: true,
          result: `${t.id}: ${what}`,
          detail: made ? `+ ${pretty(t.id)} (${soundName(t.patch)})` : `${pretty(t.id)}: ${pretty(gen.style)}, ${what}`,
          label: made ? `Added ${soundName(t.patch)}` : `New line for ${pretty(t.id)}`,
        };
      }

      case "transform_notes": {
        const t = find();
        if (!t) return fail("no such track");
        const op = str("operation") ?? "";
        const amt = num("amount");
        const total = t.length_bars * 4;
        let notes = t.notes.map((n) => ({ ...n }));
        if (op === "octave") notes.forEach((n) => (n.pitch = clamp(n.pitch + 12 * Math.round(amt ?? 1), 12, 115)));
        else if (op === "double_time") notes = [...notes.map((n) => ({ ...n, beat: n.beat / 2, duration: n.duration / 2 })), ...notes.map((n) => ({ ...n, beat: n.beat / 2 + total / 2, duration: n.duration / 2 }))];
        else if (op === "half_time") notes = notes.filter((n) => n.beat < total / 2).map((n) => ({ ...n, beat: n.beat * 2, duration: n.duration * 2 }));
        else if (op === "quantize") notes.forEach((n) => (n.beat = (Math.round(n.beat / (amt || 0.25)) * (amt || 0.25)) % total));
        else if (op === "humanize") notes.forEach((n) => ((n.beat = clamp(n.beat + (Math.random() - 0.5) * 0.12 * (amt ?? 0.3) * 3, 0, total - 0.02)), (n.velocity = Math.round(clamp(n.velocity + (Math.random() - 0.5) * 40 * (amt ?? 0.3), 20, 127)))));
        else if (op === "thin") notes = notes.filter((n, i) => i === 0 || n.beat % 1 === 0 || Math.random() > (amt ?? 0.3));
        else if (op === "legato") {
          const sorted = notes.slice().sort((x, y) => x.beat - y.beat);
          sorted.forEach((n, i) => {
            const next = sorted.find((m, j) => j > i && m.beat > n.beat);
            n.duration = Math.max(0.1, (next ? next.beat : total) - n.beat);
          });
          notes = sorted;
        } else if (op === "staccato") notes.forEach((n) => (n.duration = Math.min(n.duration, 0.15)));
        else if (op === "set_length") {
          const bars = clamp(Math.round(amt ?? 4), 1, 32);
          const old = total;
          const out: NoteEvent[] = [];
          for (let off = 0; off < bars * 4; off += old) for (const n of notes) if (n.beat + off < bars * 4) out.push({ ...n, beat: n.beat + off });
          notes = out;
          t.length_bars = bars;
        } else return fail(`unknown operation '${op}'`);
        t.notes = notes.sort((x, y) => x.beat - y.beat);
        return { ok: true, result: `${t.id}: ${pretty(op)}, ${t.notes.length} notes`, detail: `${pretty(t.id)}: ${pretty(op)}${op === "set_length" ? ` ${t.length_bars} bars` : ""}`, label: `${pretty(op)} on ${pretty(t.id)}` };
      }

      case "reread_hum": {
        const t = find();
        if (!t || !t.hum) return fail("that track is not a hummed take");
        const grid = num("quantize_grid");
        if (grid) t.hum.grid = clamp(grid, 0.0625, 1);
        const snap = str("snap");
        if (snap === "scale" || snap === "chromatic" || snap === "chords") t.hum.snap = snap;
        const strength = num("strength");
        if (strength !== undefined) t.hum.strength = clamp(strength, 0, 1);
        t.notes = readTake(song, t);
        return { ok: true, result: `${t.id}: ${t.notes.length} notes`, detail: `${pretty(t.id)}: read again, grid ${t.hum.grid}, ${Math.round(t.hum.strength * 100)}% tight`, label: `Re-read ${pretty(t.id)}` };
      }

      case "transform_vocal": {
        const t = find();
        if (!t) return fail("no such track");
        const v = (t.vocal ??= { ...VOCAL }) as unknown as Record<string, unknown>;
        const changed: string[] = [];
        for (const [k, val] of Object.entries(a)) {
          if (k === "track_id" || !(k in VOCAL)) continue;
          v[k] = val === "none" || val === "natural" ? "" : val;
          changed.push(k);
        }
        const preset = str("vocal_preset");
        const name = preset ? (VOCAL_LIBRARY.find((x) => x.id === preset)?.name ?? pretty(preset)) : "";
        return { ok: true, result: `${t.id}: ${changed.join(", ")}`, detail: `${pretty(t.id)}: ${name || changed.map(pretty).join(", ")}`, label: `Voice on ${pretty(t.id)}` };
      }

      case "scene": {
        const slot = String(a.slot ?? "");
        const action = str("action");
        const sc = this.scenes[slot];
        if (!/^[1-8]$/.test(slot)) return fail("scene slots are 1 to 8");
        if (action === "save") {
          this.scenes[slot] = { name: str("name") ?? sc?.name ?? "", tracks: this.sceneTracks(() => false) };
          song.scene = slot;
          return { ok: true, result: `scene ${slot} saved`, detail: `${Object.values(song.tracks).filter((t) => !t.muted).length} tracks`, label: `Saved scene ${slot}`, source: "scene" };
        }
        if (!sc) return fail(`scene ${slot} is empty`);
        if (action === "launch") {
          const every = this.config.launch_bars;
          const bar = Math.floor(this.pos / 4);
          const wait = song.playing ? every - (bar % every) : 0;
          if (this.queued?.slot === slot && !a.due) {
            this.queued = null;
            return { ok: true, result: `scene ${slot} is called off`, detail: "" };
          }
          if (wait > 1 && !a.due) {
            this.queued = { slot, bar: bar + wait };
            return { ok: true, result: `scene ${slot} comes in ${wait} bars from now`, detail: "" };
          }
          this.queued = null;
          for (const t of Object.values(song.tracks)) {
            const m = sc.tracks[t.id];
            if (!m) {
              t.muted = true;
              continue;
            }
            t.notes = clone(m.notes);
            t.length_bars = m.length_bars;
            t.muted = m.muted;
            t.gen = clone(m.gen);
          }
          song.scene = slot;
          return { ok: true, result: `scene ${slot} on the next bar`, detail: sc.name || `scene ${slot}`, label: `Launched ${sc.name || `scene ${slot}`}`, source: "scene" };
        }
        if (action === "rename") {
          sc.name = (str("name") ?? "").slice(0, 24);
          return { ok: true, result: `scene ${slot} is “${sc.name}”`, detail: sc.name, label: `Renamed scene ${slot}`, source: "scene" };
        }
        if (action === "clear") {
          delete this.scenes[slot];
          return { ok: true, result: `scene ${slot} cleared`, detail: sc.name || `scene ${slot}`, label: `Cleared scene ${slot}`, source: "scene" };
        }
        return fail(`unknown scene action '${action}'`);
      }

      case "mix_and_arrange": {
        const ids = Array.isArray(a.track_ids) ? (a.track_ids as string[]) : [];
        if (a.action !== "duplicate") return { ok: true, result: "ok", detail: "" };
        const made: string[] = [];
        for (const id of ids) {
          const src = song.tracks[id];
          if (!src) continue;
          const copy = clone(src);
          copy.id = this.freeId(id.replace(/_\d+$/, ""), /_\d+$/.test(id));
          copy.solo = false;
          song.tracks[copy.id] = copy;
          made.push(copy.id);
        }
        return made.length ? { ok: true, result: `copied to ${made.join(", ")}`, detail: `+ ${made.map(pretty).join(", ")}`, label: `Duplicated ${ids.map(pretty).join(", ")}` } : fail("no such track");
      }

      default:
        return { ok: true, result: "ok", detail: "" };
    }
  }

  // ---------------------------------------------------------------- fake Helium

  private respond(id: string, source: AiAction["source"], transcript: string): void {
    const t = transcript.toLowerCase();
    let calls: ToolCall[];
    let reply: string;
    let detail: string;
    let apply: () => void = () => {};
    const first = Object.keys(this.song.tracks)[0];
    if (t.includes("mute")) {
      calls = [{ name: "mix_and_arrange", args: { action: "mute", track_ids: ["drums"] }, ok: true, result: "muted drums" }];
      reply = "Drums are out.";
      detail = "drums muted";
      apply = () => {
        if (this.song.tracks.drums) this.song.tracks.drums.muted = true;
      };
    } else if (t.includes("record") || t.includes("vocal") || t.includes("sing")) {
      calls = [{ name: "record_vocal_loop", args: { bars: 4 }, ok: true, result: "armed: 1-bar count-in, then 4 bars" }];
      reply = "Counting you in.";
      detail = "";
      this.later(900, () => this.startTake("vocal", 4));
    } else if (t.includes("bpm") || t.includes("faster") || t.includes("slower")) {
      const bpm = t.includes("slower") ? this.song.bpm - 6 : this.song.bpm + 6;
      calls = [{ name: "set_session", args: { bpm }, ok: true, result: `${bpm} bpm from the next bar` }];
      reply = `Tempo is ${bpm}.`;
      detail = `${bpm} bpm`;
      apply = () => (this.song.bpm = bpm);
    } else if (/guitar|piano|bass|drum|pad|arp|lead|organ|string|bell/.test(t) || !first) {
      const want = SOUNDS.find((s) => t.includes(s.name.toLowerCase())) ?? SOUNDS.find((s) => s.tags.some((tag) => tag.length > 3 && t.includes(tag))) ?? SOUNDS.find((s) => t.includes(s.cat.toLowerCase().replace(/s$/, ""))) ?? SOUNDS[0];
      const args = { new: true, role: want.role, engine: want.engine, preset: want.preset };
      calls = [{ name: "generate_groove_track", args, ok: true, result: "" }];
      reply = `${want.name} is in.`;
      detail = "";
      apply = () => {
        const res = this.runTool("generate_groove_track", args);
        calls[0].result = res.result;
        detail = res.detail;
      };
    } else {
      const target = this.song.tracks.chords ? "chords" : first;
      calls = [{ name: "set_track_fx", args: { track_id: target, reverb_mix: 0.3, sidechain_duck: 0.5 }, ok: true, result: "reverb 0.3, pump 0.5" }];
      reply = `Pumped the ${pretty(target)} against the kick.`;
      detail = `${pretty(target)}: reverb, pump`;
      apply = () => this.runTool("set_track_fx", calls[0].args);
    }
    this.action({ id, source, transcript, status: "thinking" });
    this.later(650, () => {
      apply();
      this.action({ id, source, transcript, status: "acting", tool_calls: calls });
      if (detail) this.commit(transcript, detail, source === "ui" ? "ui" : source);
      else this.pushState();
    });
    this.later(1250, () => this.action({ id, source, transcript, status: "done", tool_calls: calls, reply, latency_ms: 1250 }));
  }

  // ---------------------------------------------------------------- takes

  private countdown(c: Omit<Countdown, "type">): void {
    this.taking = c.phase === "done" || c.phase === "error" ? null : { type: "countdown", ...c };
    this.emit({ type: "countdown", ...c });
  }

  private startTake(kind: "hum" | "vocal" | "beatbox" | "sample" | "calibrate", bars: number, trackId?: string): void {
    if (this.taking) return;
    const mode: Countdown["mode"] = kind === "hum" ? "hum_capture" : kind === "vocal" ? "vocal_record" : kind === "beatbox" ? "beatbox_capture" : kind === "sample" ? "sample_capture" : "calibrate";
    const stem = kind === "hum" ? "hum" : kind === "vocal" ? "vocal" : kind === "beatbox" ? "beat" : "voice";
    const id = kind === "calibrate" ? "" : (trackId ?? this.freeId(stem, true));
    const beatMs = 60000 / this.song.bpm;
    const base = { mode, track_id: id, bars };
    const at = (ms: number, fn: () => void) => this.takeTimers.push(window.setTimeout(fn, ms));
    // like the studio: while playing, a take waits for the top of the loop (here: two bars away)
    const lead = this.song.playing && bars > 1 && kind !== "calibrate" && kind !== "sample" ? 2 : 0;
    for (let k = 0; k < lead; k++) at(k * 4 * beatMs, () => this.countdown({ ...base, phase: "armed", beats_left: (lead - k + 1) * 4, progress: 0 }));
    const t0 = lead * 4 * beatMs;
    for (let b = 4; b >= 1; b--) at(t0 + (4 - b) * beatMs, () => this.countdown({ ...base, phase: "count_in", beats_left: b, progress: 0 }));
    const total = bars * 4;
    const steps = total * 4;
    for (let i = 0; i <= steps; i++) {
      at(t0 + 4 * beatMs + (i * beatMs) / 4, () => this.countdown({ ...base, phase: "recording", beats_left: Math.ceil(total - i / 4), progress: i / steps }));
    }
    const end = t0 + (4 + total) * beatMs;
    at(end + 60, () => this.countdown({ ...base, phase: "processing", beats_left: 0, progress: 1 }));
    at(end + 1300, () => {
      this.takeTimers = [];
      if (kind === "calibrate") {
        this.config = { ...this.config, latency_ms: 74, calibrated: true };
        this.emit({ type: "config", config: this.config });
        this.countdown({ ...base, phase: "done", beats_left: 0, progress: 1, message: "Latency set to 74 ms" });
        return;
      }
      const again = !!this.song.tracks[id];
      const t = this.addTake(kind, id, bars);
      const what = kind === "hum" || kind === "beatbox" ? `${t.notes.length} ${kind === "hum" ? "notes" : "hits"} over ${bars} ${bars === 1 ? "bar" : "bars"}` : kind === "sample" ? "your voice as an instrument" : `${bars} bars`;
      const message = kind === "hum" ? "Your melody is in" : kind === "beatbox" ? "Your beat is in" : kind === "sample" ? "Your voice is an instrument now" : "Loop is in";
      this.countdown({ ...base, phase: "done", beats_left: 0, progress: 1, message });
      const verb = kind === "hum" ? "Hummed a melody" : kind === "beatbox" ? "Beatboxed a beat" : kind === "sample" ? "Sampled a voice note" : "Sang a loop";
      this.commit(again ? `${verb} again` : verb, `${again ? "" : "+ "}${pretty(id)} · ${what}`, "take");
    });
  }

  private cancelTake(): void {
    if (!this.taking) return;
    this.takeTimers.forEach((t) => window.clearTimeout(t));
    this.takeTimers = [];
    const c = this.taking;
    this.countdown({ mode: c.mode, track_id: c.track_id, bars: c.bars, phase: "done", beats_left: 0, progress: 0, message: "Take dropped" });
  }

  // ---------------------------------------------------------------- inbound

  send(msg: ClientMsg): void {
    switch (msg.type) {
      case "transport":
        this.song.playing = msg.action === "toggle" ? !this.song.playing : msg.action === "play";
        if (!this.song.playing) this.pos = 0;
        this.pushState();
        break;
      case "mix": {
        const t = this.song.tracks[msg.track_id];
        if (!t) break;
        const kinds: string[] = [];
        if (msg.gain !== undefined) (t.gain = msg.gain), kinds.push("volume");
        if (msg.pan !== undefined) (t.pan = msg.pan), kinds.push("pan");
        if (msg.muted !== undefined) (t.muted = msg.muted), kinds.push(msg.muted ? "muted" : "unmuted");
        if (msg.solo !== undefined) (t.solo = msg.solo), kinds.push(msg.solo ? "solo" : "solo off");
        const value = msg.gain !== undefined ? ` ${Math.round(msg.gain * 100)}%` : "";
        this.commit(`${pretty(t.id)} ${kinds.join(", ")}`, `${pretty(t.id)}: ${kinds.join(", ")}${value}`, "ui", `mix:${t.id}:${kinds.join("/")}`);
        break;
      }
      case "track": {
        const t = this.song.tracks[msg.track_id];
        if (!t) break;
        if (msg.action === "remove") {
          delete this.song.tracks[msg.track_id];
          this.commit(`Removed ${pretty(t.id)}`, `− ${pretty(t.id)}`, "ui");
        } else {
          t.midi_out = msg.value ?? !t.midi_out;
          this.pushState();
        }
        break;
      }
      case "undo":
        if (this.index > 0) this.jump(this.index - 1);
        else this.toast("info", "Nothing to undo.");
        break;
      case "redo":
        if (this.index < this.steps.length) this.jump(this.index + 1);
        else this.toast("info", "Nothing to redo.");
        break;
      case "history_jump":
        this.jump(msg.index);
        break;
      case "prompt":
        this.respond(`m${this.seq++}`, "text", msg.text);
        break;
      case "ptt":
        if (msg.action === "start") {
          this.held = true;
          this.voiceId = `m${this.seq++}`;
          this.action({ id: this.voiceId, source: "voice", status: "listening" });
        } else {
          this.held = false;
          const id = this.voiceId;
          this.voiceId = null;
          if (id && msg.action === "stop") this.respond(id, "voice", "make the chords pump with the kick");
        }
        break;
      case "hotkey":
        if (msg.action === "hum" || msg.action === "vocal" || msg.action === "beatbox" || msg.action === "sample") {
          const fallback = msg.action === "vocal" ? 4 : 2;
          const bars = msg.bars === "loop" ? (msg.action === "vocal" && loopBars(this.song, msg.track_id)) || fallback : (msg.bars ?? fallback);
          this.startTake(msg.action, bars, msg.track_id);
        } else if (msg.action === "metronome") {
          this.config = { ...this.config, metronome: !this.config.metronome };
          this.emit({ type: "config", config: this.config });
        } else if (msg.action === "record") {
          if (this.recordingFrom === null) this.recordingFrom = Math.floor(this.pos / 4) + 1;
          else {
            this.recordingFrom = null;
            this.emit({ type: "export", files: [{ name: "live-20260101-201500.wav", url: "#", kind: "live" }] });
            this.toast("success", "Recorded. The WAV is in the export menu");
          }
        } else if (msg.action === "cancel") this.cancelTake();
        break;
      case "starter": {
        this.song = emptySong();
        this.scenes = {};
        this.song.playing = true;
        this.song.progression = [
          { chord: "Dm7", bars: 2 },
          { chord: "Fmaj7", bars: 1 },
          { chord: "G", bars: 1 },
        ];
        this.addGenerated("drums", "drums", "drum_synth/disco_drums", "disco_drums", 0.85);
        this.addGenerated("bass", "bass", "fm_piano/slap_bass", "funk_slap_bass", 0.82, 0, 0.7);
        this.addGenerated("chords", "chords", "poly_synth/disco_pad", "disco_pad", 0.7, -0.15);
        this.pos = 0;
        this.action({
          id: `m${this.seq++}`,
          source: "ui",
          transcript: `Starter: ${msg.id}`,
          tool_calls: [{ name: "set_session", args: { bpm: 122, key: "D", mode: "minor", playing: true }, ok: true, result: "122 bpm, D minor" }],
          reply: "",
        });
        this.commit(`Starter: ${msg.id}`, "+ drums · + bass · + chords", "ui");
        break;
      }
      case "tool": {
        if (msg.name === "record_vocal_loop" || msg.name === "record_hummed_melody") {
          this.startTake(msg.name === "record_vocal_loop" ? "vocal" : "hum", Number(msg.args.bars ?? 4), (msg.args.track_id ?? msg.args.target_track_id) as string | undefined);
          break;
        }
        const res = this.runTool(msg.name, msg.args);
        if (!msg.quiet) this.action({ id: `m${this.seq++}`, source: "ui", transcript: "", tool_calls: [{ name: msg.name, args: msg.args, ok: res.ok, result: res.result }] });
        if (!res.ok) this.toast("warn", res.result);
        else if (res.detail) this.commit(res.label ?? pretty(msg.name), res.detail, res.source ?? "ui", msg.coalesce);
        else this.pushState();
        break;
      }
      case "preview": {
        // a short phrase on the track's sound, heard (here: seen on its meter) while stopped
        const id = msg.track_id;
        [0, 220, 440].forEach((ms) => this.later(ms, () => (this.env[id] = Math.max(this.env[id] ?? 0, 0.75))));
        break;
      }
      case "export":
        this.later(700, () =>
          this.emit({
            type: "export",
            files: [
              { name: "helium-mix.wav", url: "#", kind: "mix" },
              ...(msg.format === "stems" || msg.format === "all"
                ? Object.keys(this.song.tracks).map((id) => ({ name: `stem-${id}.wav`, url: "#", kind: "stem" as const }))
                : []),
              ...(msg.format === "midi" || msg.format === "all" ? [{ name: "helium.mid", url: "#", kind: "midi" as const }] : []),
            ],
          }),
        );
        break;
      case "setting": {
        const c = { ...this.config } as Record<string, unknown>;
        if (msg.key === "mic_source") {
          c.mic_source_setting = msg.value;
          c.mic_source = msg.value === "browser" ? "browser" : "studio";
        } else if (msg.key === "input_device" || msg.key === "output_device") {
          c[msg.key] = msg.value === null ? "default" : String(msg.value);
        } else c[msg.key] = msg.value;
        this.config = c as unknown as StudioConfig;
        this.emit({ type: "config", config: this.config });
        break;
      }
      case "session":
        if (msg.action === "new") {
          this.song = emptySong();
          this.scenes = {};
          this.steps = [];
          this.index = 0;
          this.base = { song: clone(this.song), scenes: {} };
          this.pos = 0;
          this.pushState();
          this.emit(this.historyMsg());
        } else if (msg.action === "save" && msg.name) {
          if (!this.sessions.includes(msg.name)) this.sessions = [...this.sessions, msg.name];
          this.emit({ type: "sessions", names: this.sessions });
          this.toast("success", `Saved “${msg.name}”.`);
        } else if (msg.action === "load") {
          this.song = emptySong();
          this.scenes = {};
          this.steps = [];
          this.index = 0;
          this.seed();
          this.pushState();
          this.emit(this.historyMsg());
          this.toast("success", `Loaded “${msg.name}”.`);
        }
        break;
      case "calibrate":
        this.startTake("calibrate", 2);
        break;
      case "midi":
        if (msg.action === "learn") this.midi = { ...this.midi, learning: msg.target };
        else if (msg.action === "forget") this.midi = { ...this.midi, map: Object.fromEntries(Object.entries(this.midi.map).filter(([, t]) => t !== msg.target)) };
        else this.midi = { ...this.midi, armed: msg.target };
        this.emit(this.midi);
        if (this.midi.learning && msg.target) {
          // somebody moves a control a moment later
          const target = msg.target;
          this.later(1600, () => {
            if (this.midi.learning !== target) return;
            this.midi = { ...this.midi, learning: null, map: { ...Object.fromEntries(Object.entries(this.midi.map).filter(([, t]) => t !== target)), [`cc:0:${20 + this.seq++}`]: target } };
            this.emit(this.midi);
          });
        }
        break;
      case "api_key":
        this.later(500, () => {
          const ok = msg.key === "" || /^(sk-or-|AIza)/.test(msg.key);
          if (ok) {
            this.config = { ...this.config, has_api_key: msg.key !== "", key_source: msg.key ? "app" : null };
            this.emit({ type: "config", config: this.config });
          }
          this.emit({ type: "key_result", ok, message: !ok ? "That does not look like a key. OpenRouter keys start with sk-or-, Google AI Studio keys with AIza." : msg.key ? "The key works" : "The key is gone from this computer" });
        });
        break;
      case "ai":
        this.toast("info", "Helium forgot the conversation so far.");
        break;
      case "mic_format":
        break;
    }
  }

  sendBinary(): void {}

  close(): void {
    window.clearInterval(this.timer);
    this.timeouts.forEach((t) => window.clearTimeout(t));
    this.takeTimers.forEach((t) => window.clearTimeout(t));
  }

  // ---------------------------------------------------------------- 30 Hz telemetry

  private audible(t: Track): boolean {
    const anySolo = Object.values(this.song.tracks).some((x) => x.solo);
    return !t.muted && (!anySolo || t.solo);
  }

  private chordAt(bar: number): string | null {
    const prog = this.song.progression;
    if (!prog.length) return null;
    const total = prog.reduce((a, s) => a + s.bars, 0);
    let b = bar % total;
    for (const s of prog) {
      if (b < s.bars) return s.chord;
      b -= s.bars;
    }
    return prog[0].chord;
  }

  private tick(): void {
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    const song = this.song;
    const triggers: Trigger[] = [];
    const prev = this.pos;
    if (song.playing) this.pos += (dt * song.bpm) / 60;
    const bar = Math.floor(this.pos / 4);
    const tracks = Object.values(song.tracks);
    if (this.queued && bar >= this.queued.bar) {
      const slot = this.queued.slot;
      const res = this.runTool("scene", { action: "launch", slot, due: true });
      if (res.ok) this.commit(res.label ?? "", res.detail, "scene");
    }
    this.fades = song.playing ? this.fades.filter((f) => this.pos / 4 < f.from + f.bars) : [];

    // the meters and the stage follow the notes that are really in each clip
    if (song.playing && this.pos > prev) {
      for (const t of tracks) {
        if (!t.notes.length || !this.audible(t)) continue;
        const loop = t.length_bars * 4;
        const a = prev % loop;
        const b = this.pos % loop;
        for (const n of t.notes) {
          const hit = a <= b ? n.beat >= a && n.beat < b : n.beat >= a || n.beat < b;
          if (!hit) continue;
          triggers.push({ track: t.id, role: t.role, pitch: n.pitch, vel: n.velocity });
          this.env[t.id] = Math.max(this.env[t.id] ?? 0, (n.velocity / 127) * Math.min(1, t.gain * 1.15));
        }
      }
    }

    const levels: Record<string, number> = {};
    const by: Record<string, number> = {};
    for (const t of tracks) {
      if (t.patch.engine === "audio_loop") {
        this.env[t.id] = song.playing && this.audible(t) ? Math.max(0, Math.sin(this.pos * 0.9) * 0.5 + Math.sin(this.pos * 2.7) * 0.25 + 0.2) * t.gain : 0;
      } else {
        this.env[t.id] = (this.env[t.id] ?? 0) * Math.exp(-dt * DECAY[t.role]);
      }
      levels[t.id] = Math.min(1, this.env[t.id]);
      by[t.role] = Math.max(by[t.role] ?? 0, levels[t.id]);
    }

    const e = (role: Role) => by[role] ?? 0;
    const bands: number[] = [];
    for (let i = 0; i < 16; i++) {
      const x = i / 15;
      const low = Math.max(0, 1 - x * 4) * (e("drums") * 0.9 + e("bass") * 0.8);
      const mid = Math.exp(-((x - 0.42) ** 2) / 0.04) * (e("chords") * 0.8 + e("melody") * 0.7 + e("vocal") * 0.6);
      const high = Math.max(0, x * 1.6 - 0.6) * (e("arp") * 0.8 + e("percussion") * 0.7 + e("drums") * 0.35);
      bands.push(Math.min(1, (low + mid + high) * (0.8 + Math.random() * 0.3)));
    }
    const master = Math.min(1, Object.values(levels).reduce((a, b) => a + b, 0) * 0.3);

    this.duck += ((this.held ? 1 : 0) - this.duck) * Math.min(1, dt * 14);
    const speech = this.held ? Math.max(0, 0.35 + 0.4 * Math.sin(now / 90) * Math.sin(now / 370) + 0.25 * Math.sin(now / 53)) : 0;
    this.mic += (speech - this.mic) * Math.min(1, dt * 18);

    const duckGain = 1 - this.duck * 0.8;
    for (const id of Object.keys(levels)) levels[id] *= duckGain;

    this.emit({
      type: "telemetry",
      playing: song.playing,
      bpm: song.bpm,
      bar,
      beat: this.pos % 4,
      pos: this.pos,
      chord: song.playing ? this.chordAt(bar) : null,
      levels,
      master: master * duckGain,
      bands: bands.map((b) => b * duckGain),
      triggers,
      duck: this.duck,
      mic: this.mic,
      voice: this.held ? { midi: 57 + Math.round(2.5 + 2.5 * Math.sin(now / 900)) + 0.2 * Math.sin(now / 60), clarity: 0.95, rms: this.mic * 0.2 } : null,
      cpu: 0.18 + Math.random() * 0.04,
      underruns: 0,
      pending: false,
      queued: this.queued ? { slot: this.queued.slot, bars: Math.max(1, this.queued.bar - bar) } : null,
      fades: this.fades.map(({ from, ...f }) => ({ ...f, progress: clamp((this.pos / 4 - from) / f.bars, 0, 1) })),
      live_rec: this.recordingFrom === null ? null : { on: this.pos / 4 >= this.recordingFrom, seconds: Math.max(0, ((this.pos - this.recordingFrom * 4) * 60) / song.bpm) },
    });
  }
}
