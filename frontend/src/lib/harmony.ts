// Keys, modes and the chords that belong to them, for the key panel and the chord editor.
// The studio does the real work (backend/ai/music_theory.py); this only offers good choices.

const SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
const LETTER: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
/** relative major keys that are written with flats */
const FLAT_MAJORS = new Set([5, 10, 3, 8, 1]);

/** the names people use for the twelve keys */
export const KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

export const MODES: [string, string][] = [
  ["major", "major"],
  ["minor", "minor"],
  ["dorian", "dorian"],
  ["mixolydian", "mixolydian"],
  ["phrygian", "phrygian"],
  ["lydian", "lydian"],
  ["harmonic_minor", "harmonic minor"],
  ["blues", "blues"],
];

/** seven-note scale the chords are built on, and how far the relative major lies above the root */
const SCALE: Record<string, [number[], number]> = {
  major: [[0, 2, 4, 5, 7, 9, 11], 0],
  minor: [[0, 2, 3, 5, 7, 8, 10], 3],
  dorian: [[0, 2, 3, 5, 7, 9, 10], 10],
  mixolydian: [[0, 2, 4, 5, 7, 9, 10], 5],
  phrygian: [[0, 1, 3, 5, 7, 8, 10], 8],
  lydian: [[0, 2, 4, 6, 7, 9, 11], 7],
  locrian: [[0, 1, 3, 5, 6, 8, 10], 1],
  harmonic_minor: [[0, 2, 3, 5, 7, 8, 11], 3],
  melodic_minor: [[0, 2, 3, 5, 7, 9, 11], 3],
};
SCALE.major_pentatonic = SCALE.major;
SCALE.minor_pentatonic = SCALE.minor;
SCALE.blues = SCALE.minor;

export function pitchClass(name: string): number {
  const m = /^([A-Ga-g])([#b♯♭]?)/.exec(name.trim());
  if (!m) return 0;
  return (LETTER[m[1].toUpperCase()] + (m[2] === "#" || m[2] === "♯" ? 1 : m[2] ? 11 : 0)) % 12;
}

/** The entry of KEYS that sounds like `key` ("D#" → "Eb"). */
export function keyName(key: string): string {
  const pc = pitchClass(key);
  return KEYS.find((k) => pitchClass(k) === pc) ?? "C";
}

/** The chord on every step of the scale: sevenths, or plain triads. */
export function diatonic(key: string, mode: string, sevenths = true): string[] {
  const [scale, up] = SCALE[mode] ?? SCALE.minor;
  const root = pitchClass(key);
  const names = FLAT_MAJORS.has((root + up) % 12) ? FLATS : SHARPS;
  return scale.map((step, i) => {
    const above = (k: number) => (scale[(i + k) % 7] - step + 12) % 12;
    const [third, fifth, seventh] = [above(2), above(4), above(6)];
    const name = names[(root + step) % 12];
    if (fifth === 6) return sevenths ? `${name}${third === 3 ? (seventh === 9 ? "dim7" : "m7b5") : "7b5"}` : `${name}dim`;
    const base = third === 3 ? "m" : "";
    if (fifth === 8) return `${name}${third === 3 ? "m" : "aug"}`;
    if (!sevenths) return name + base;
    if (seventh === 11) return `${name}${base ? "m" : ""}maj7`;
    return `${name}${base}7`;
  });
}

/** Loose check while typing: a root, then something chord-like. The studio reads the rest. */
export function looksLikeChord(text: string): boolean {
  return /^[A-Ga-g][#b♯♭]?(maj|min|m|M|dim|aug|sus|add|[0-9+#b()°øΔ-])*(\/[A-Ga-g][#b♯♭]?)?$/.test(text.trim());
}

export function tidyChord(text: string): string {
  const t = text.trim().replace(/\s+/g, "").replace(/♯/g, "#").replace(/♭/g, "b");
  return t.charAt(0).toUpperCase() + t.slice(1);
}
