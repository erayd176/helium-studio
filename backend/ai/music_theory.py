"""Music theory helpers: note names, chord symbols, scales, voice-led voicings and the
chord timeline that the groove generators (backend.ai.grooves) play over."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_FLAT_KEYS = {"F", "Bb", "Eb", "Ab", "Db", "Gb", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm"}

SCALES: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "major_pentatonic": (0, 2, 4, 7, 9),
    "minor_pentatonic": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
}
_MODE_ALIASES = {
    "maj": "major", "ionian": "major", "min": "minor", "aeolian": "minor", "natural_minor": "minor",
    "m": "minor", "pentatonic": "minor_pentatonic", "pentatonic_minor": "minor_pentatonic",
    "pentatonic_major": "major_pentatonic", "harmonic": "harmonic_minor", "melodic": "melodic_minor",
}


def normalize_mode(mode: str | None) -> str:
    m = (mode or "minor").strip().lower().replace(" ", "_").replace("-", "_")
    m = _MODE_ALIASES.get(m, m)
    return m if m in SCALES else "minor"


def pitch_class(name: str) -> int:
    """'D', 'F#', 'Bb', 'Dm' (quality ignored) -> 0..11."""
    s = (name or "C").strip()
    if not s or s[0].upper() not in _LETTER_PC:
        return 0
    pc = _LETTER_PC[s[0].upper()]
    for ch in s[1:3]:
        if ch in "#♯":
            pc += 1
        elif ch in "b♭" and ch != "B":
            pc -= 1
        else:
            break
    return pc % 12


def note_to_midi(x) -> int:
    """Accepts 62, 62.0, '62', 'D4', 'f#3', 'Bb2', 'C-1'. Middle C = C4 = 60."""
    if isinstance(x, bool):
        return 60
    if isinstance(x, (int, float)):
        return int(max(0, min(127, round(x))))
    s = str(x).strip()
    try:
        return int(max(0, min(127, round(float(s)))))
    except ValueError:
        pass
    m = re.match(r"^([A-Ga-g])([#b♯♭]*)\s*(-?\d+)?$", s)
    if not m:
        return 60
    pc = _LETTER_PC[m.group(1).upper()]
    for ch in m.group(2):
        pc += 1 if ch in "#♯" else -1
    octave = int(m.group(3)) if m.group(3) is not None else 4
    return int(max(0, min(127, (octave + 1) * 12 + pc)))


def midi_to_name(n: int, flats: bool = False) -> str:
    n = int(n)
    return f"{(FLAT_NAMES if flats else NOTE_NAMES)[n % 12]}{n // 12 - 1}"


def scale_pcs(key: str, mode: str) -> list[int]:
    root = pitch_class(key)
    return [(root + i) % 12 for i in SCALES[normalize_mode(mode)]]


def snap_to_scale(pitch: float, key: str, mode: str) -> int:
    """Nearest scale tone (ties resolve downward)."""
    pcs = set(scale_pcs(key, mode))
    base = int(round(pitch))
    for d in (0, -1, 1, -2, 2, -3, 3):
        if (base + d) % 12 in pcs:
            return base + d
    return base


def scale_degree_up(pitch: int, steps: int, key: str, mode: str) -> int:
    """Move `steps` scale steps from pitch (snapped into the scale first)."""
    pcs = sorted(scale_pcs(key, mode))
    p = snap_to_scale(pitch, key, mode)
    ladder = [o * 12 + pc for o in range(-1, 11) for pc in pcs]
    ladder.sort()
    i = min(range(len(ladder)), key=lambda j: abs(ladder[j] - p))
    return ladder[max(0, min(len(ladder) - 1, i + steps))]


# ------------------------------------------------------------------------------ chords
@dataclass(frozen=True)
class Chord:
    symbol: str
    root: int                    # pitch class
    intervals: tuple[int, ...]   # semitones above root, ascending (may exceed 12 for extensions)
    bass: int                    # pitch class of the bass note (slash chords)
    quality: str                 # maj | min | dom | dim | aug | sus  (for coloring / voicing)

    @property
    def pcs(self) -> list[int]:
        return [(self.root + i) % 12 for i in self.intervals]

    @property
    def third(self) -> int:
        return next((i for i in self.intervals if i in (3, 4)), next((i for i in self.intervals if i in (2, 5)), 4))

    @property
    def fifth(self) -> int:
        return next((i for i in self.intervals if i in (6, 7, 8)), 7)

    @property
    def seventh(self) -> int | None:
        return next((i for i in self.intervals if i in (9, 10, 11) and i != self.fifth), None)


_CHORD_RE = re.compile(r"^\s*([A-Ga-g])([#b♯♭]?)([^/]*)(?:/\s*([A-Ga-g][#b♯♭]?))?\s*$")


def transpose_chord(symbol: str, semitones: int, key: str = "C", mode: str = "major") -> str:
    """'Bb/D' up 2 -> 'C/E'. `key` and `mode` are where it lands: they decide sharps or flats."""
    m = _CHORD_RE.match(symbol or "")
    if not m:
        return symbol
    flats = "b" in key[1:] or (key + ("" if mode in ("major", "lydian", "mixolydian") else "m")) in _FLAT_KEYS
    names = FLAT_NAMES if flats else NOTE_NAMES
    root = names[(pitch_class(m.group(1) + (m.group(2) or "")) + semitones) % 12]
    bass = "/" + names[(pitch_class(m.group(4)) + semitones) % 12] if m.group(4) else ""
    return root + (m.group(3) or "").strip() + bass


def parse_chord(symbol: str) -> Chord:
    """'Dm7', 'Fmaj7', 'G', 'Am9', 'C#m7b5', 'Bb/D', 'Esus4', 'A7#9', 'Cadd9', 'F6', 'Bdim7' ..."""
    m = _CHORD_RE.match((symbol or "").replace("6/9", "69"))
    if not m:
        return Chord(symbol or "C", 0, (0, 4, 7), 0, "maj")
    root = pitch_class(m.group(1).upper() + (m.group(2) or ""))
    q = (m.group(3) or "").strip()
    bass = pitch_class(m.group(4)) if m.group(4) else root

    third, fifth, seventh = 4, 7, None
    extra: list[int] = []
    quality = "maj"
    # normalize the quality text; uppercase M means major, lowercase m means minor
    q = q.replace("Δ", "maj").replace("°", "dim").replace("ø", "m7b5").replace("−", "-")
    q = re.sub(r"^M(?!aj|in)", "maj", q)
    q = q.lower().replace("major", "maj").replace("minor", "m").replace("min", "m").replace("(", "").replace(")", "")
    if q.startswith("maj"):
        q = q[3:]
        if q[:1] in ("7", "9") or q[:2] in ("11", "13"):
            seventh = 11
    elif q.startswith("m") or q.startswith("-"):
        third, quality = 3, "min"
        q = q[1:]
        if q.startswith("maj"):
            seventh, q = 11, q[3:]
    if q.startswith("dim"):
        third, fifth, quality = 3, 6, "dim"
        q = q[3:]
        if q.startswith("7"):
            seventh, q = 9, q[1:]
    elif q.startswith("aug") or q.startswith("+"):
        fifth, quality = 8, "aug"
        q = q[3:] if q.startswith("aug") else q[1:]
    if "sus2" in q:
        third, quality, q = 2, "sus", q.replace("sus2", "")
    elif "sus" in q:
        third, quality, q = 5, "sus", q.replace("sus4", "").replace("sus", "")
    for alt, (target, val) in {"b5": ("fifth", 6), "#5": ("fifth", 8), "b9": ("x", 13), "#9": ("x", 15),
                               "#11": ("x", 18), "b13": ("x", 20)}.items():
        if alt in q:
            q = q.replace(alt, "")
            if target == "fifth":
                fifth = val
                if val == 6 and third == 3 and quality == "min":
                    quality = "dim"
            else:
                extra.append(val)
    for add, val in (("add9", 14), ("add2", 14), ("add11", 17), ("add4", 17), ("add13", 21), ("add6", 9)):
        if add in q:
            q = q.replace(add, "")
            extra.append(val)
    if "69" in q or "6/9" in q:
        q = q.replace("6/9", "").replace("69", "")
        extra += [9, 14]
    for num in ("13", "11", "9", "7", "6"):
        if num in q:
            q = q.replace(num, "", 1)
            if num == "6":
                extra.append(9)
            else:
                if seventh is None:
                    seventh = 10
                if num in ("9", "11", "13"):
                    extra.append(14)
                if num == "11":
                    extra.append(17)
                if num == "13":
                    extra.append(21)
            break
    if seventh == 10 and third == 4 and quality == "maj":
        quality = "dom"
    ivs = {0, third, fifth}
    if q.strip() == "5":                 # power chord: root + fifth only
        ivs = {0, fifth}
    if seventh is not None:
        ivs.add(seventh)
    ivs.update(extra)
    return Chord(symbol.strip(), root, tuple(sorted(ivs)), bass, quality)


def chord_tones(chord: Chord, low: int, high: int) -> list[int]:
    """All chord tones (folded into octaves) between low and high inclusive."""
    pcs = set(chord.pcs)
    return [p for p in range(low, high + 1) if p % 12 in pcs]


def voice_chord(chord: Chord, center: int = 60, prev: list[int] | None = None, voices: int = 4) -> list[int]:
    """Close-position voicing near `center`, picked for the smoothest motion from `prev`.
    Rich chords drop the root (the bass has it) and then the fifth."""
    ivs = list(chord.intervals)
    if len(ivs) > voices and 0 in ivs:
        ivs.remove(0)
    if len(ivs) > voices and chord.fifth in ivs:
        ivs.remove(chord.fifth)
    ivs = ivs[:voices] if len(ivs) > voices else ivs
    pcs = sorted({(chord.root + i) % 12 for i in ivs})
    best, best_cost = None, 1e9
    for start in range(len(pcs)):
        order = pcs[start:] + pcs[:start]
        for base_oct in (-1, 0, 1):
            notes = []
            cur = (center // 12 + base_oct) * 12 + order[0]
            notes.append(cur)
            for pc in order[1:]:
                nxt = cur + ((pc - cur) % 12 or 12)
                notes.append(nxt)
                cur = nxt
            mean = sum(notes) / len(notes)
            cost = abs(mean - center) * 0.6
            if prev:
                ps = sorted(prev)
                cost += sum(min(abs(n - p) for p in ps) for n in notes) / len(notes)
                cost += 0.5 * abs(max(notes) - max(ps))
            if cost < best_cost:
                best, best_cost = notes, cost
    return best or [center]


def bass_note(chord: Chord, octave_base: int = 36) -> int:
    """Chord bass in the octave starting at `octave_base` (default C2..B2), kept in a solid
    bass register (E1..D#3)."""
    n = octave_base + chord.bass
    while n < 28:
        n += 12
    while n > 51:
        n -= 12
    return n


# ------------------------------------------------------------------------------ progression
_DEFAULT_PROG = {
    "major": [0, 7, 9, 5], "minor": [0, 8, 3, 10],
}


def default_progression(key: str, mode: str) -> list[tuple[str, float]]:
    """A dependable 4-bar loop when the session has no chords yet (i-VI-III-VII / I-V-vi-IV)."""
    root = pitch_class(key)
    m = normalize_mode(mode)
    minorish = 3 in SCALES[m]
    flats = "b" in key[1:] or (key.strip()[:1].upper() + key.strip()[1:2] + ("m" if minorish else "")).strip() in _FLAT_KEYS
    names = FLAT_NAMES if flats else NOTE_NAMES
    if minorish:
        return [(names[root] + "m7", 1.0), (names[(root + 8) % 12] + "maj7", 1.0),
                (names[(root + 3) % 12] + "maj7", 1.0), (names[(root + 10) % 12], 1.0)]
    return [(names[root] + "maj7", 1.0), (names[(root + 7) % 12], 1.0),
            (names[(root + 9) % 12] + "m7", 1.0), (names[(root + 5) % 12] + "maj7", 1.0)]


class ChordTimeline:
    """The session's chord progression laid out in beats and looped forever."""

    def __init__(self, slots: list[tuple[str, float]], key: str = "C", mode: str = "major"):
        if not slots:
            slots = default_progression(key, mode)
        self.key, self.mode = key, normalize_mode(mode)
        self.segments: list[tuple[float, float, Chord]] = []
        t = 0.0
        for sym, bars in slots:
            dur = max(0.25, float(bars)) * 4.0
            self.segments.append((t, dur, parse_chord(sym)))
            t += dur
        self.length = t or 16.0

    @classmethod
    def from_song(cls, song) -> "ChordTimeline":
        return cls([(s.chord, s.bars) for s in song.progression], song.key, song.mode)

    def chord_at(self, beat: float) -> Chord:
        b = beat % self.length
        for start, dur, ch in self.segments:
            if start <= b < start + dur:
                return ch
        return self.segments[-1][2]

    def spans(self, total_beats: float) -> list[tuple[float, float, Chord]]:
        """Chord spans (start, duration, chord) tiling [0, total_beats), looping as needed."""
        out = []
        t = 0.0
        guard = 0
        while t < total_beats - 1e-9 and guard < 512:
            guard += 1
            b = t % self.length
            for start, dur, ch in self.segments:
                if start <= b < start + dur - 1e-9:
                    d = min(start + dur - b, total_beats - t)
                    out.append((t, d, ch))
                    t += d
                    break
            else:
                t = math.floor(t / self.length + 1) * self.length
        return out

    def next_chord(self, beat: float) -> Chord:
        b = beat % self.length
        for i, (start, dur, _ch) in enumerate(self.segments):
            if start <= b < start + dur:
                return self.segments[(i + 1) % len(self.segments)][2]
        return self.segments[0][2]
