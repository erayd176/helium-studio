// Library data for the mock studio (`?mock=1`): enough sounds, engines, vocal chains and
// pattern styles to exercise every panel. The real studio sends its own, much larger catalog.

import type { Catalog, Engine, EngineInfo, ParamSpec, Role, SoundEntry, StyleInfo, VocalPresetInfo } from "../types";

type Row = [engine: Engine, preset: string, name: string, cat: string, tags: string, role: Role, program?: number];

const ROWS: Row[] = [
  ["struck", "felt_piano", "Felt Piano", "Pianos", "soft warm intimate", "chords"],
  ["struck", "grand_piano", "Concert Grand", "Pianos", "bright classic wide", "chords"],
  ["struck", "upright_piano", "Honky Upright", "Pianos", "detuned saloon", "chords"],
  ["fm_piano", "m1_house_piano", "House Piano", "Pianos", "90s bright stab", "chords"],
  ["fm_piano", "rhodes", "Rhodes", "Pianos", "electric warm bell", "chords"],
  ["fm_piano", "dx_epiano", "DX Electric Piano", "Pianos", "glassy 80s", "chords"],
  ["fm_piano", "wurli", "Wurli", "Pianos", "electric gritty", "chords"],
  ["sf2", "gm_grand", "Grand Piano (GM)", "Pianos", "sampled acoustic", "chords", 0],
  ["organ", "hammond_b3", "Hammond B3", "Organs", "drawbar rock leslie", "chords"],
  ["organ", "jazz_organ", "Jazz Organ", "Organs", "mellow percussion", "chords"],
  ["organ", "gospel_organ", "Gospel Organ", "Organs", "full church soul", "chords"],
  ["organ", "pipe_organ", "Pipe Organ", "Organs", "huge cathedral", "chords"],
  ["organ", "combo_organ", "Combo Organ", "Organs", "60s thin bright", "chords"],
  ["plucked", "nylon_guitar", "Nylon Guitar", "Guitars", "soft classical finger", "melody"],
  ["plucked", "steel_guitar", "Steel String", "Guitars", "bright acoustic strum", "chords"],
  ["plucked", "clean_electric", "Clean Electric", "Guitars", "funk chorus single coil", "chords"],
  ["plucked", "muted_guitar", "Palm Mute", "Guitars", "tight short funk", "arp"],
  ["plucked", "overdrive_guitar", "Overdriven Guitar", "Guitars", "rock crunch", "melody"],
  ["plucked", "harp", "Harp", "Guitars", "airy gliss", "arp"],
  ["plucked", "koto", "Koto", "Guitars", "bright east", "melody"],
  ["sf2", "gm_jazz_guitar", "Jazz Guitar (GM)", "Guitars", "sampled hollow body", "melody", 26],
  ["fm_piano", "slap_bass", "Slap Bass", "Bass", "funk pop thumb", "bass"],
  ["poly_synth", "synth_bass", "Synth Bass", "Bass", "analog round", "bass"],
  ["poly_synth", "sub_bass", "Sub Bass", "Bass", "808 deep sine", "bass"],
  ["poly_synth", "acid_bass", "Acid Bass", "Bass", "303 squelch resonant", "bass"],
  ["wavetable", "reese_bass", "Reese Bass", "Bass", "dnb detuned growl", "bass"],
  ["plucked", "upright_bass", "Upright Bass", "Bass", "jazz wood", "bass"],
  ["plucked", "finger_bass", "Finger Bass", "Bass", "round electric", "bass"],
  ["poly_synth", "disco_pad", "Disco Pad", "Pads", "warm strings 70s", "chords"],
  ["poly_synth", "warm_pad", "Warm Pad", "Pads", "soft analog slow", "chords"],
  ["wavetable", "glass_pad", "Glass Pad", "Pads", "evolving bright digital", "chords"],
  ["wavetable", "dark_drone", "Dark Drone", "Pads", "cinematic low moving", "chords"],
  ["wavetable", "choir_pad", "Choir Pad", "Pads", "airy vocal aah", "chords"],
  ["wavetable", "shimmer_pad", "Shimmer", "Pads", "bright wide octave", "chords"],
  ["poly_synth", "lead_saw", "Saw Lead", "Leads", "bright classic", "melody"],
  ["poly_synth", "square_lead", "Square Lead", "Leads", "chip hollow", "melody"],
  ["wavetable", "vox_lead", "Vox Lead", "Leads", "formant talking", "melody"],
  ["wavetable", "sync_lead", "Sync Lead", "Leads", "aggressive tearing", "melody"],
  ["poly_synth", "whistle", "Whistle", "Leads", "pure sine soft", "melody"],
  ["poly_synth", "synth_brass", "Synth Brass", "Leads", "80s stab fat", "chords"],
  ["poly_synth", "sparkle_arp", "Sparkle Pluck", "Plucks", "bright short arp", "arp"],
  ["wavetable", "glass_arp", "Glass Pluck", "Plucks", "digital clear arp", "arp"],
  ["wavetable", "digital_pluck", "Digital Pluck", "Plucks", "fm bell short", "arp"],
  ["plucked", "pizzicato", "Pizzicato", "Plucks", "strings short orchestral", "arp"],
  ["struck", "vibraphone", "Vibraphone", "Bells & Mallets", "jazz metal motor", "melody"],
  ["struck", "marimba", "Marimba", "Bells & Mallets", "wood warm", "arp"],
  ["struck", "kalimba", "Kalimba", "Bells & Mallets", "thumb piano soft", "arp"],
  ["struck", "glockenspiel", "Glockenspiel", "Bells & Mallets", "bright tiny", "melody"],
  ["struck", "tubular_bells", "Tubular Bells", "Bells & Mallets", "church long", "melody"],
  ["struck", "steel_drum", "Steel Drum", "Bells & Mallets", "island bright", "melody"],
  ["struck", "music_box", "Music Box", "Bells & Mallets", "delicate lullaby", "arp"],
  ["sf2", "gm_strings", "String Ensemble (GM)", "Strings & Brass", "sampled orchestral", "chords", 48],
  ["sf2", "gm_brass", "Brass Section (GM)", "Strings & Brass", "sampled horns", "chords", 61],
  ["sf2", "gm_trumpet", "Trumpet (GM)", "Strings & Brass", "sampled solo", "melody", 56],
  ["sf2", "gm_sax", "Tenor Sax (GM)", "Strings & Brass", "sampled reed", "melody", 66],
  ["sf2", "gm_flute", "Flute (GM)", "Strings & Brass", "sampled air", "melody", 73],
  ["drum_synth", "disco_drums", "Disco Kit", "Drums", "70s tight open hat", "drums"],
  ["drum_synth", "909_drums", "909 Kit", "Drums", "house techno punchy", "drums"],
  ["drum_synth", "808_drums", "808 Kit", "Drums", "boom long kick trap", "drums"],
  ["drum_synth", "live_drums", "Live Kit", "Drums", "acoustic room", "drums"],
  ["drum_synth", "lofi_drums", "Lo-fi Kit", "Drums", "dusty soft tape", "drums"],
  ["drum_synth", "break_kit", "Break Kit", "Drums", "crunchy breakbeat", "drums"],
  ["drum_synth", "tambourine", "Tambourine", "Percussion", "jingle sixteenth", "percussion"],
  ["drum_synth", "shaker", "Shaker", "Percussion", "soft eighth", "percussion"],
  ["drum_synth", "congas", "Congas", "Percussion", "latin hand", "percussion"],
  ["drum_synth", "claps", "Claps", "Percussion", "backbeat stack", "percussion"],
  ["wavetable", "noise_sweep", "Noise Sweep", "Textures", "riser air", "melody"],
  ["wavetable", "vinyl_air", "Vinyl Air", "Textures", "crackle bed lofi", "chords"],
];

export const SOUNDS: SoundEntry[] = ROWS.map(([engine, preset, name, cat, tags, role, program]) => ({
  id: `${engine}/${preset}`,
  engine,
  preset,
  name,
  cat,
  tags: tags.split(" "),
  role,
  ...(engine === "sf2" ? { sf2_file: "FluidR3_GM.sf2", sf2_bank: 0, sf2_program: program ?? 0 } : {}),
}));

const f = (key: string, label: string, hint?: string, min = 0, max = 1): ParamSpec => ({ key, label, kind: "float", min, max, hint });
const choice = (key: string, label: string, choices: string[], hint?: string): ParamSpec => ({ key, label, kind: "choice", min: 0, max: choices.length - 1, choices, hint });
const flag = (key: string, label: string, hint?: string): ParamSpec => ({ key, label, kind: "bool", min: 0, max: 1, hint });

export const ENGINE_INFO: EngineInfo[] = [
  {
    id: "poly_synth",
    name: "Analog Synth",
    about: "two oscillators, a filter, unison",
    knobs: { attack: "Fade in", decay: "Decay", sustain: "Hold level", release: "Fade out", cutoff: "Brightness", resonance: "Resonance", detune: "Unison spread" },
    params: [
      choice("osc_shape", "Wave", ["saw", "square", "triangle", "pulse"]),
      f("sub_level", "Sub", "An octave below, for weight"),
      f("noise", "Noise"),
      f("filter_env", "Filter punch", "How far each note opens the filter"),
      f("glide", "Glide", "Slide between notes"),
      { key: "voices", label: "Unison voices", kind: "int", min: 1, max: 8 },
    ],
  },
  {
    id: "wavetable",
    name: "Wavetable",
    about: "morphs through a table of waveforms",
    knobs: { attack: "Fade in", release: "Fade out", cutoff: "Brightness", resonance: "Resonance", detune: "Width" },
    params: [
      choice("table", "Table", ["glass", "vocal", "metal", "digital", "organ"]),
      f("position", "Wave position", "Where in the table the sound sits"),
      f("scan", "Wave motion", "How far it travels through the table on each note"),
      f("warp", "Warp", "Bends the waveform for harder harmonics"),
      flag("stereo", "Stereo voices"),
    ],
  },
  {
    id: "plucked",
    name: "Plucked String",
    about: "a physical string: guitars, harps, basses",
    knobs: { decay: "Ring time", release: "Damp after", cutoff: "Brightness" },
    params: [
      f("pick_position", "Pick position", "Near the bridge is thin, over the neck is round"),
      f("damping", "String damping"),
      f("stiffness", "Stiffness", "Stiffer strings ring more like wire"),
      choice("body", "Body", ["none", "guitar", "harp", "banjo", "bass"]),
      f("strum", "Strum", "Spreads chord notes like a strummed hand"),
    ],
  },
  {
    id: "struck",
    name: "Struck",
    about: "hammers and mallets: pianos, vibes, bells",
    knobs: { decay: "Ring time", release: "Fade out", cutoff: "Brightness" },
    params: [
      f("hardness", "Hammer hardness", "Felt-soft to steel-hard"),
      choice("material", "Material", ["strings", "steel", "wood", "glass"]),
      f("inharmonic", "Bell tone", "Stretches the overtones, towards a bell"),
      f("motor", "Motor tremolo"),
      flag("sympathetic", "String resonance"),
    ],
  },
  {
    id: "organ",
    name: "Tonewheel Organ",
    about: "drawbars, key click, percussion",
    knobs: { cutoff: "Brightness", release: "Fade out" },
    params: [choice("drawbars", "Drawbars", ["full", "jazz", "gospel", "flutes", "reedy"]), f("click", "Key click"), flag("percussion", "Percussion"), choice("vibrato", "Vibrato", ["off", "c1", "c2", "c3"])],
  },
  {
    id: "fm_piano",
    name: "FM Keys",
    about: "glassy electric pianos and basses",
    knobs: { attack: "Fade in", decay: "Decay", release: "Fade out", cutoff: "Brightness" },
    params: [f("fm_amount", "Bite", "How hard the modulator hits"), f("ratio", "Overtone", "Modulator ratio: whole numbers are sweet, others ring", 0.5, 8), f("tine", "Tine"), f("touch", "Touch response")],
  },
  {
    id: "drum_synth",
    name: "Drum Machine",
    about: "synthesised kicks, snares, hats",
    knobs: { decay: "Length", cutoff: "Brightness" },
    params: [f("kick_tune", "Kick tuning", undefined, -12, 12), f("kick_punch", "Kick punch"), f("snare_snap", "Snare snap"), f("hat_tone", "Hat tone"), f("grit", "Grit")],
  },
  { id: "sf2", name: "SoundFont", about: "sampled instruments", knobs: { attack: "Fade in", release: "Fade out", cutoff: "Brightness" }, params: [] },
  {
    id: "voice_sampler",
    name: "Voice Sampler",
    about: "your recorded note, played across the keys",
    knobs: { attack: "Fade in", release: "Fade out", cutoff: "Brightness" },
    params: [flag("loop", "Hold the note"), f("start", "Start point"), f("grain", "Stretch grain")],
  },
];

const V = (id: string, name: string, cat: string, about: string): VocalPresetInfo => ({ id, name, cat, about });

export const VOCAL_LIBRARY: VocalPresetInfo[] = [
  V("dry_studio", "Dry Studio", "Clean", "Just you: gentle compression, nothing else"),
  V("warm_tube", "Warm Tube", "Clean", "Rounder lows and a little saturation"),
  V("bright_pop_female", "Bright Pop", "Clean", "Airy top, lifted formant, tight"),
  V("deep_voice", "Deep Voice", "Character", "Lower formant: a bigger chest"),
  V("helium", "Helium", "Character", "Up an octave with a tiny throat"),
  V("hard_tune", "Hard Tune", "Tuned", "Instant pitch steps, the robotic pop sound"),
  V("soft_tune", "Soft Tune", "Tuned", "Quietly keeps you in key"),
  V("double_track", "Double Track", "Stacks", "A second take on each side"),
  V("lush_choir", "Lush Choir", "Stacks", "Thirds, fifths and octaves around you"),
  V("gospel_stack", "Gospel Stack", "Stacks", "Wide harmonies with a big room"),
  V("barbershop", "Barbershop", "Stacks", "Close four-part harmony"),
  V("robot_vocoder", "Robot Vocoder", "Robots", "Your words on a synth chord"),
  V("talkbox", "Talkbox", "Robots", "The funk guitar-through-a-tube voice"),
  V("whisper", "Whisper", "Character", "Breath without pitch"),
  V("alien", "Alien", "Character", "Shifted formants and a ring"),
  V("monster", "Monster", "Character", "An octave down, growling"),
  V("telephone_lofi", "Telephone", "Lo-fi", "Narrow and crunchy"),
  V("megaphone", "Megaphone", "Lo-fi", "Honky and driven"),
  V("radio_am", "AM Radio", "Lo-fi", "Small speaker, light static"),
  V("tape_wobble", "Tape Wobble", "Lo-fi", "Pitch drift and soft highs"),
  V("underwater", "Underwater", "Space", "Dark, slow, swirling"),
  V("cathedral", "Cathedral", "Space", "A very long, bright hall"),
  V("dream_shimmer", "Dream Shimmer", "Space", "Reverb that climbs an octave"),
  V("slapback", "Slapback", "Space", "One quick rockabilly echo"),
  V("stutter_gate", "Stutter Gate", "Rhythm", "Chopped to sixteenths"),
  V("reverse", "Reverse", "Rhythm", "The take played backwards"),
];

const STYLE_ROWS: [id: string, role: Role, sound: string][] = [
  ["disco_pad", "chords", "poly_synth/disco_pad"],
  ["sustained_pad", "chords", "poly_synth/warm_pad"],
  ["organ_chops", "chords", "organ/hammond_b3"],
  ["house_stabs", "chords", "fm_piano/m1_house_piano"],
  ["piano_ballad", "chords", "struck/felt_piano"],
  ["funk_slap_bass", "bass", "fm_piano/slap_bass"],
  ["octave_disco", "bass", "poly_synth/synth_bass"],
  ["root_eighths", "bass", "plucked/finger_bass"],
  ["sub_long", "bass", "poly_synth/sub_bass"],
  ["disco_drums", "drums", "drum_synth/disco_drums"],
  ["house_909", "drums", "drum_synth/909_drums"],
  ["boom_bap", "drums", "drum_synth/lofi_drums"],
  ["breakbeat", "drums", "drum_synth/break_kit"],
  ["sparkle_up", "arp", "poly_synth/sparkle_arp"],
  ["pulse_16ths", "arp", "wavetable/glass_arp"],
  ["broken_chord", "arp", "plucked/harp"],
  ["hook_call", "melody", "poly_synth/lead_saw"],
  ["lazy_lead", "melody", "struck/vibraphone"],
  ["tambourine_16ths", "percussion", "drum_synth/tambourine"],
  ["shaker_8ths", "percussion", "drum_synth/shaker"],
  ["claps_backbeat", "percussion", "drum_synth/claps"],
];

const STYLE_INFO: StyleInfo[] = STYLE_ROWS.map(([id, role, sound]) => {
  const [engine, preset] = sound.split("/") as [Engine, string];
  return { id, role, engine, preset };
});

const STYLES: Record<string, string[]> = {};
for (const s of STYLE_INFO) (STYLES[s.role] ??= []).push(s.id);

const ENGINES: Record<string, string[]> = {};
for (const s of SOUNDS) (ENGINES[s.engine] ??= []).push(s.preset);

const HARMONIES = [
  { id: "lush", name: "Lush", about: "Four parts: thirds left and right, an airy octave." },
  { id: "trio", name: "Trio", about: "Two close voices around the lead." },
  { id: "warm", name: "Warm", about: "A third and an octave below: deep and close." },
  { id: "double", name: "Double", about: "The same line twice more, tight, left and right." },
  { id: "octaves", name: "Octaves", about: "An octave above and one below." },
  { id: "third", name: "Third", about: "One voice a third above." },
  { id: "fifth", name: "Fifth", about: "One voice a fifth above." },
  { id: "gospel", name: "Gospel", about: "Three voices on the chord and a low octave." },
];

export const CATALOG: Catalog = {
  engines: ENGINES,
  sounds: SOUNDS,
  categories: ["Pianos", "Organs", "Guitars", "Bass", "Pads", "Leads", "Plucks", "Bells & Mallets", "Strings & Brass", "Drums", "Percussion", "Textures"],
  engine_info: ENGINE_INFO,
  styles: STYLES,
  style_info: STYLE_INFO,
  vocal_presets: VOCAL_LIBRARY.map((v) => v.id),
  vocal_library: VOCAL_LIBRARY,
  harmonies: HARMONIES,
  starters: [
    { id: "disco", label: "Disco", hint: "D minor, 122 bpm" },
    { id: "house", label: "House", hint: "A minor, 124 bpm" },
    { id: "funk", label: "Funk", hint: "E minor, 104 bpm" },
    { id: "lofi", label: "Lo-fi", hint: "C major, 78 bpm" },
  ],
};

/** Deterministic 0..1 from a string: gives every preset its own knob positions. */
export function hash01(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 10000) / 10000;
}

/** What a preset sets each engine parameter to, before the user's own overrides. */
export function presetParams(engine: string, preset: string): Record<string, number | string | boolean> {
  const info = ENGINE_INFO.find((e) => e.id === engine);
  const out: Record<string, number | string | boolean> = {};
  for (const p of info?.params ?? []) {
    const r = hash01(`${engine}/${preset}/${p.key}`);
    if (p.kind === "choice") out[p.key] = p.choices?.[Math.floor(r * (p.choices.length || 1))] ?? "";
    else if (p.kind === "bool") out[p.key] = r > 0.5;
    else if (p.kind === "int") out[p.key] = Math.round(p.min + r * (p.max - p.min));
    else out[p.key] = Math.round((p.min + r * (p.max - p.min)) * 100) / 100;
  }
  return out;
}
