// Role colours = helium's emission lines. Shared by the HUD (CSS) and the 3D stage (three.js).

export const ROLE_COLOR: Record<string, string> = {
  bass: "#ff4d6a",
  chords: "#ffd45e",
  arp: "#46f0b4",
  melody: "#53b8ff",
  drums: "#fff1e6",
  percussion: "#8a7bff",
  vocal: "#f08cff",
};

export const GLOW = "#ffb199";
export const INK = "#07060d";

export function roleColor(role: string | undefined): string {
  return (role && ROLE_COLOR[role]) || "#b6aec8";
}

export type ChordQuality = "minor" | "major" | "dominant" | "diminished" | "suspended" | "augmented" | "none";

export const QUALITY_COLOR: Record<ChordQuality, string> = {
  minor: "#7f8cff",
  major: "#ffd45e",
  dominant: "#ff9d6b",
  diminished: "#ff5d8a",
  suspended: "#46f0b4",
  augmented: "#f08cff",
  none: "#b6aec8",
};

export const QUALITY_LABEL: Record<ChordQuality, string> = {
  minor: "minor",
  major: "major",
  dominant: "dominant",
  diminished: "diminished",
  suspended: "suspended",
  augmented: "augmented",
  none: "",
};

const qualityCache = new Map<string, ChordQuality>();

/** "Dm7" → minor, "Fmaj7" → major, "G7" → dominant, "Bdim" / "Bm7b5" → diminished … */
export function chordQuality(symbol: string | null | undefined): ChordQuality {
  if (!symbol) return "none";
  const hit = qualityCache.get(symbol);
  if (hit) return hit;
  const m = /^[A-Ga-g][#b♯♭]?(.*)$/.exec(symbol.trim());
  let q: ChordQuality = "major";
  if (!m) q = "none";
  else {
    const rest = m[1].split("/")[0];
    const low = rest.toLowerCase();
    if (low.includes("dim") || rest.includes("°") || rest.includes("ø") || /m7?b5/.test(rest)) q = "diminished";
    else if (low.includes("aug") || rest.startsWith("+")) q = "augmented";
    else if (low.includes("sus")) q = "suspended";
    else if (low.startsWith("maj") || rest.startsWith("M")) q = "major";
    else if (low.startsWith("m")) q = "minor";
    else if (/^(7|9|11|13)/.test(rest)) q = "dominant";
    else q = "major";
  }
  qualityCache.set(symbol, q);
  return q;
}

export function chordColor(symbol: string | null | undefined): string {
  return QUALITY_COLOR[chordQuality(symbol)];
}

const PRETTY: Record<string, string> = {
  poly_synth: "synth",
  wavetable: "wavetable",
  plucked: "plucked string",
  struck: "struck",
  voice_sampler: "voice sampler",
  fm_piano: "FM",
  drum_synth: "drums",
  sf2: "soundfont",
  audio_loop: "audio loop",
  midi_out: "MIDI out",
  organ: "organ",
};

export function engineLabel(engine: string): string {
  return PRETTY[engine] ?? engine;
}

/** "m1_house_piano" → "m1 house piano" */
export function humanize(id: string): string {
  return id.replace(/_/g, " ");
}

/** "disco_drums" → "Disco drums" */
export function titled(id: string): string {
  const s = humanize(id);
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Unix seconds → "now", "40 s", "12 min", "3 h", "2 d". */
export function ago(t: number | undefined, nowMs: number): string {
  if (!t) return "";
  const d = Math.max(0, nowMs / 1000 - t);
  if (d < 8) return "now";
  if (d < 60) return `${Math.round(d)} s`;
  if (d < 3600) return `${Math.round(d / 60)} min`;
  if (d < 86400) return `${Math.round(d / 3600)} h`;
  return `${Math.round(d / 86400)} d`;
}

/** Unix seconds → local "14:32". */
export function clock(t: number | undefined): string {
  if (!t) return "";
  const d = new Date(t * 1000);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}
