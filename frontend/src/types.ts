// Wire contract between the Python backend and this UI. Mirrors backend/state/models.py.

export type Engine =
  | "poly_synth"
  | "wavetable"
  | "plucked"
  | "struck"
  | "organ"
  | "fm_piano"
  | "drum_synth"
  | "sf2"
  | "voice_sampler"
  | "audio_loop"
  | "midi_out";
export type Role = "chords" | "bass" | "melody" | "arp" | "drums" | "percussion" | "vocal";

export interface NoteEvent {
  beat: number;
  duration: number;
  pitch: number;
  velocity: number;
}

export interface FXConfig {
  lowpass_hz: number;
  highpass_hz: number;
  /** 0-1 tempo-synced sweep of the low-pass (auto-filter / wobble) */
  filter_lfo_depth: number;
  filter_lfo_beats: number;
  /** -12..12 dB shelves */
  eq_low_db: number;
  eq_high_db: number;
  phaser_mix: number;
  phaser_rate_hz: number;
  rotary_leslie: number;
  rotary_speed: "slow" | "fast";
  chorus_mix: number;
  drive_db: number;
  /** 0-1 lo-fi crush */
  bitcrush: number;
  tremolo_depth: number;
  tremolo_beats: number;
  autopan_depth: number;
  delay_mix: number;
  delay_beats: number;
  /** 0-0.9 */
  delay_feedback: number;
  reverb_mix: number;
  reverb_room: number;
  compressor_amount: number;
  /** 0 = mono, 1 = as is, 2 = extra wide */
  stereo_width: number;
  sidechain_duck: number;
}

export interface SynthPatch {
  engine: Engine;
  preset: string;
  attack: number;
  decay: number;
  sustain: number;
  release: number;
  cutoff: number;
  resonance: number;
  detune: number;
  /** engine-specific overrides on top of the preset (see Catalog.engine_params) */
  params: Record<string, number | string | boolean>;
  sf2_program: number | null;
  sf2_bank: number | null;
  sf2_file: string | null;
  midi_channel: number | null;
}

export interface VocalConfig {
  vocal_preset: string;
  semitone_shift: number;
  formant_shift: number;
  add_harmonies: string[];
  autotune_strength: number;
  /** 0 = instant (hard, robotic) .. 1 = slow and natural */
  retune_speed: number;
  tune_to: "scale" | "chromatic" | "chords";
  /** 0-1 double-tracked width */
  doubler: number;
  /** 0 = off, else rhythmic gate length in beats */
  stutter_beats: number;
  reverse: boolean;
  /** backing voices made from the same take: an id of Catalog.harmonies, "" = just the lead */
  harmony: string;
  /** another singer, "" = as recorded */
  voice: "" | "female" | "male";
  /** 0-1 how much vibrato tuning leaves in */
  humanize: number;
  /** 0-1 how firmly syllables are pulled onto the sixteenths */
  tighten: number;
}

/** The recording a sung loop was cut from. It is kept, so the loop can be cut again. */
export interface VoiceTake {
  path: string;
  bpm: number;
  beat0: number;
  live: boolean;
  pieces: { start_s: number; end_s: number; beat: number }[];
  segments: [number, number][];
}

/** How a hummed / beatboxed take was read into notes (it can be re-read with other settings). */
export interface HumConfig {
  grid: number;
  snap: "scale" | "chromatic" | "chords";
  strength: number;
  start_beat: number;
}

/** Recipe of the groove generator that wrote a track's notes. null = hand-written / hummed. */
export interface GenRecipe {
  style: string;
  octave: number;
  density: number;
  variation: number;
  auto_bars?: boolean;
}

export type TrackOrigin = "" | "hum" | "beatbox" | "sample";

export interface Track {
  id: string;
  role: Role;
  patch: SynthPatch;
  length_bars: number;
  notes: NoteEvent[];
  audio_clip_path: string | null;
  raw_clip_path: string | null;
  clip_bpm: number | null;
  vocal: VocalConfig | null;
  take?: VoiceTake | null;
  /** "" = written by Helium or a generator, "hum" = hummed line, "beatbox" = beatboxed drums,
   *  "sample" = plays a sampled voice note (engine voice_sampler) */
  origin: TrackOrigin;
  hum: HumConfig | null;
  sample_path: string | null;
  sample_root: number | null;
  fx: FXConfig;
  gain: number;
  pan: number;
  muted: boolean;
  solo: boolean;
  midi_out: boolean;
  gen: GenRecipe | null;
  /** semitones a sung loop was moved by key changes since it was recorded */
  transpose?: number;
  /** server-computed, read-only: the effective value of every EngineInfo.params key for this
   *  track (preset default merged with patch.params). Use it to position the inspector controls. */
  patch_view?: Record<string, number | string | boolean>;
}

export interface ChordSlot {
  chord: string;
  bars: number;
}

export interface SongState {
  bpm: number;
  key: string;
  mode: string;
  swing: number;
  playing: boolean;
  progression: ChordSlot[];
  tracks: Record<string, Track>;
  /** filled scene slots (the notes inside stay on the server) */
  scenes: SceneInfo[];
  /** slot that was launched last, or null */
  scene: string | null;
}

/** A scene = snapshot of every track's line and mute state, launched on the next bar. */
export interface SceneInfo {
  /** "1".."8" */
  slot: string;
  name: string;
  /** number of tracks that play in it */
  tracks: number;
}

// ------------------------------------------------------------------ server → client

export type MicSource = "studio" | "browser";
export type MicSourceSetting = "auto" | MicSource;

export interface StudioConfig {
  sample_rate: number;
  block_size: number;
  model: string;
  /** which service runs the model: Google direct or OpenRouter; null without a key */
  provider?: "gemini" | "openrouter" | null;
  output_name?: string | null;
  has_api_key: boolean;
  audio_ok: boolean;
  output_device: string | null;
  input_device: string | null;
  has_studio_mic: boolean;
  mic_source: MicSource;
  mic_source_setting: MicSourceSetting;
  latency_ms: number;
  sf2: string | null;
  midi_out: boolean;
  master_gain: number;
  /** scenes wait for the next 1, 2, 4 or 8 bars */
  launch_bars: number;
  /** one audio block of reserve instead of several: for playing on a keyboard */
  low_delay: boolean;
  metronome: boolean;
  /** where the model key comes from: typed into the app, or set in the environment / .env */
  key_source: "app" | "env" | null;
  /** the recording delay was measured (or waved through) for the devices in use */
  calibrated: boolean;
  /** folder with sessions, takes and exports */
  data_dir: string;
}

export interface Starter {
  id: string;
  label: string;
  hint: string;
}

/** One entry of the sound library. */
export interface SoundEntry {
  /** "engine/preset" */
  id: string;
  engine: Engine;
  preset: string;
  /** display name */
  name: string;
  /** one of Catalog.categories */
  cat: string;
  tags: string[];
  /** natural role for this sound, used when a new track is made from it */
  role: Role;
  /** SoundFont presets only */
  sf2_file?: string | null;
  sf2_bank?: number | null;
  sf2_program?: number | null;
}

/** A tweakable engine parameter (goes into SynthPatch.params). */
export interface ParamSpec {
  key: string;
  label: string;
  kind: "float" | "int" | "choice" | "bool";
  min: number;
  max: number;
  /** for kind = "choice" */
  choices?: string[];
  /** short hint */
  hint?: string;
}

export interface EngineInfo {
  id: Engine;
  /** display name, e.g. "Wavetable" */
  name: string;
  /** one line: what it is */
  about: string;
  /** what the seven standard patch knobs mean on this engine; a missing key = knob unused */
  knobs: Partial<Record<"attack" | "decay" | "sustain" | "release" | "cutoff" | "resonance" | "detune", string>>;
  /** extra parameters worth showing in the inspector */
  params: ParamSpec[];
}

export interface VocalPresetInfo {
  id: string;
  name: string;
  /** "Clean" | "Tuned" | "Stacks" | "Robots" | "Character" | "Lo-fi" | "Space" | "Rhythm" */
  cat: string;
  about: string;
}

export interface StyleInfo {
  id: string;
  role: Role;
  engine: Engine;
  preset: string;
}

export interface Catalog {
  engines: Record<string, string[]>;
  /** the whole browsable library */
  sounds: SoundEntry[];
  /** category order for the browser */
  categories: string[];
  engine_info: EngineInfo[];
  styles: Record<string, string[]>;
  style_info: StyleInfo[];
  vocal_presets: string[];
  vocal_library: VocalPresetInfo[];
  /** styles of backing voices */
  harmonies?: { id: string; name: string; about: string }[];
  starters: Starter[];
}

export interface DeviceInfo {
  id: number;
  name: string;
}

export interface Hello {
  type: "hello";
  version: string;
  config: StudioConfig;
  catalog: Catalog;
  devices: { inputs: DeviceInfo[]; outputs: DeviceInfo[] };
  sessions: string[];
  /** recent commands (this run and the tail of earlier ones), oldest first */
  actions?: AiAction[];
  history?: HistoryMsg;
  midi?: MidiMsg;
  /** files made since the studio started */
  files?: ExportFile[];
}

/** A move over several bars. */
export interface FadeInfo {
  /** "" = the whole mix */
  track: string;
  kind: "in" | "out" | "open" | "close" | "sweep" | "build";
  bars: number;
  /** 0..1, 0 while it waits for its bar line */
  progress: number;
}

export interface Trigger {
  track: string;
  role: string;
  pitch: number;
  vel: number;
}

export interface Telemetry {
  type: "telemetry";
  playing: boolean;
  bpm: number;
  bar: number;
  beat: number;
  pos: number;
  chord: string | null;
  levels: Record<string, number>;
  master: number;
  bands: number[];
  triggers: Trigger[];
  duck: number;
  mic: number;
  cpu: number;
  underruns: number;
  pending: boolean;
  /** a scene that waits for its bar */
  queued?: { slot: string; bars: number } | null;
  fades?: FadeInfo[];
  /** the performance being recorded; on = false while it waits for the bar line */
  live_rec?: { on: boolean; seconds: number } | null;
  /** what the microphone hears while you talk, sing or record; midi = null when it has no pitch */
  voice?: { midi: number | null; clarity: number; rms: number } | null;
}

export interface StateMsg {
  type: "state";
  song: SongState;
  rev: number;
  can_undo: boolean;
  can_redo: boolean;
}

/** One step of the session history (one undo step). */
export interface HistoryEntry {
  /** what was asked / done, e.g. "add a funky slap bass" */
  label: string;
  /** what changed, e.g. "+ bass (slap bass) · drums rewritten" */
  detail: string;
  source: "voice" | "text" | "ui" | "take" | "scene" | "system";
  /** unix seconds */
  t: number;
}

/** The whole undo timeline. entries[0..index) are applied; entries[index..] were undone and
 *  can be redone. Jump with { type: "history_jump", index }. */
export interface HistoryMsg {
  type: "history";
  entries: HistoryEntry[];
  index: number;
}

export type ActionStatus = "listening" | "thinking" | "acting" | "done" | "error";

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  ok: boolean;
  result: string;
}

export interface AiAction {
  type: "ai_action";
  id: string;
  status: ActionStatus;
  source: "voice" | "text" | "ui";
  transcript: string;
  tool_calls: ToolCall[];
  reply: string;
  error: string | null;
  latency_ms: number | null;
  /** unix seconds when it started */
  t?: number;
  /** true for entries restored from an earlier run of the studio */
  old?: boolean;
}

export type CountdownMode = "vocal_record" | "hum_capture" | "beatbox_capture" | "sample_capture" | "calibrate";
export type CountdownPhase = "armed" | "count_in" | "recording" | "processing" | "done" | "error";

export interface Countdown {
  type: "countdown";
  mode: CountdownMode;
  phase: CountdownPhase;
  beats_left: number;
  bars: number;
  track_id: string;
  progress: number;
  message?: string;
}

export type ToastLevel = "info" | "success" | "warn" | "error";

export interface ToastMsg {
  type: "toast";
  level: ToastLevel;
  message: string;
}

export interface ExportFile {
  name: string;
  url: string;
  kind: "mix" | "stem" | "midi" | "session" | "live";
}

export interface ExportMsg {
  type: "export";
  files: ExportFile[];
}

export interface SessionsMsg {
  type: "sessions";
  names: string[];
}

export interface ConfigMsg {
  type: "config";
  config: StudioConfig;
}

export interface PttStateMsg {
  type: "ptt_state";
  on: boolean;
  hands_free: boolean;
}

/** Controllers and keyboards that are plugged in, and what their controls do. */
export interface MidiMsg {
  type: "midi";
  inputs: string[];
  /** "cc:0:7" or "note:9:36" → target */
  map: Record<string, string>;
  /** the target that waits for a control to be moved */
  learning: string | null;
  /** the track a keyboard plays; null = the newest part */
  armed: string | null;
}

export interface KeyResultMsg {
  type: "key_result";
  ok: boolean;
  message: string;
}

export interface AiCancelMsg {
  type: "ai_cancel";
  id: string;
}

export type HotkeyAction =
  | "talk"
  | "hum"
  | "vocal"
  | "beatbox"
  | "sample"
  | "cancel"
  | "play"
  | "stop"
  | "toggle"
  | "undo"
  | "redo"
  | "record"
  | "metronome";

export type ServerMsg =
  | PttStateMsg
  | AiCancelMsg
  | Hello
  | Telemetry
  | StateMsg
  | AiAction
  | Countdown
  | ToastMsg
  | ExportMsg
  | SessionsMsg
  | HistoryMsg
  | MidiMsg
  | KeyResultMsg
  | ConfigMsg;

// ------------------------------------------------------------------ client → server

export type SettingKey =
  | "latency_ms"
  | "mic_source"
  | "master_gain"
  | "input_device"
  | "output_device"
  | "launch_bars"
  | "low_delay"
  | "metronome"
  | "calibrated";

export type ClientMsg =
  | { type: "ptt"; action: "start" | "stop" | "cancel" | "toggle" }
  /** hum / vocal / beatbox / sample: `track_id` re-records into that slot, omitted = a new slot */
  | { type: "hotkey"; action: HotkeyAction; bars?: number | "loop"; track_id?: string }
  | { type: "prompt"; text: string }
  | { type: "transport"; action: "play" | "stop" | "toggle" }
  | { type: "mix"; track_id: string; gain?: number; pan?: number; muted?: boolean; solo?: boolean }
  | { type: "track"; action: "remove" | "midi_out"; track_id: string; value?: boolean }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "export"; format: "mix" | "stems" | "midi" | "all" }
  /** Any studio tool (same ones Helium calls). `quiet` keeps it out of the command feed (slider
   *  drags), `coalesce` merges repeats into one undo step, `now` applies a sound change immediately
   *  instead of on the next bar (for browsing sounds). */
  | { type: "tool"; name: string; args: Record<string, unknown>; quiet?: boolean; coalesce?: string; now?: boolean }
  /** play a short phrase on a track's current sound (works while stopped) */
  | { type: "preview"; track_id: string }
  /** go to a point of the history: undo / redo until `index` entries are applied */
  | { type: "history_jump"; index: number }
  | { type: "starter"; id: string }
  | { type: "setting"; key: SettingKey; value: unknown }
  | { type: "session"; action: "new" | "save" | "load"; name?: string }
  | { type: "calibrate" }
  /** learn: the next control that moves drives `target` (null = stop waiting). arm: the track a
   *  keyboard plays. Targets: fader:1-32, mute:n, solo:n, scene:1-8, master, play, record, talk, metronome */
  | { type: "midi"; action: "learn" | "forget" | "arm"; target: string | null }
  /** checks the key with its service and keeps it on this computer; "" forgets it */
  | { type: "api_key"; key: string }
  | { type: "ai"; action: "reset" }
  /** `device` and `latency_ms`: which microphone the browser uses and the delay it reports */
  | { type: "mic_format"; sample_rate: number; device?: string; latency_ms?: number | null };
