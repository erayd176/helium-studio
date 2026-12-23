"""Where a sung note should be: allowed notes per chord, pitch correction, harmony voices.

All curves are per analysis frame (analysis.FRAME_S), in semitones."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.ai.music_theory import ChordTimeline, scale_pcs, transpose_chord
from backend.audio.voice import kernels
from backend.audio.voice.analysis import FRAME_S, key_of
from backend.config import BEATS_PER_BAR


# ------------------------------------------------------------------ the chords under a voice
@dataclass(frozen=True)
class Span:
    start: float                 # beats
    end: float
    chord: frozenset             # pitch classes of the chord (empty: nobody plays one)
    legal: frozenset             # pitch classes a voice may land on


def allowed(scale: set[int], chord: set[int], root: int | None) -> set[int]:
    """The key's notes over one chord. Chord tones always are; the third the chord does not have, and
    what grinds a semitone above its root or its major third, are not."""
    if not chord:
        return set(scale)
    out = set(scale) | set(chord)
    if root is None:
        return out
    major, minor = (root + 4) % 12 in chord, (root + 3) % 12 in chord
    clash = {(root + 1) % 12}
    if major:
        clash |= {(root + 5) % 12}
        if not minor:
            clash |= {(root + 3) % 12}
    elif minor:
        clash |= {(root + 4) % 12}
    return out - (clash - set(chord))


class Harmony:
    """Bar by bar, what a voice can sing."""

    def __init__(self, spans: list[Span], scale: frozenset, length: float):
        self.spans, self.scale, self.length = spans, scale, max(length, 1e-6)

    def at(self, beat: float) -> Span:
        b = beat % self.length
        for s in self.spans:
            if s.start - 1e-9 <= b < s.end - 1e-9:
                return s
        return self.spans[-1]

    @classmethod
    def of(cls, song, loop_beats: float) -> "Harmony":
        """From the chord progression; without one, from what the chord and bass tracks play. The
        song's key counts unless the chords clearly are in another one (a session nobody told its key)."""
        found: list[tuple[float, float, set[int], int | None]] = []
        if song.progression:
            tl = ChordTimeline.from_song(song)
            found = [(a, a + d, set(c.pcs) | {c.bass}, c.root) for a, d, c in tl.spans(max(loop_beats, tl.length))]
        else:
            found = _played(song, loop_beats)
        scale = set(scale_pcs(song.key, song.mode))
        w = np.zeros(12)
        for a, b, pcs, root in found:
            for p in pcs:
                w[p] += (b - a) * (1.5 if p == root else 1.0)
        if w.sum() > 0 and w[[p for p in range(12) if p not in scale]].sum() > 0.22 * w.sum():
            better = key_of(w)
            if better is not None:
                scale = set(scale_pcs(better[0], better[1]))
        spans = [Span(a, b, frozenset(pcs), frozenset(allowed(scale, pcs, root))) for a, b, pcs, root in found]
        if not spans:
            spans = [Span(0.0, loop_beats, frozenset(), frozenset(scale))]
        return cls(spans, frozenset(scale), spans[-1].end)


def _played(song, loop_beats: float) -> list[tuple[float, float, set[int], int | None]]:
    tracks = [t for t in song.tracks.values() if t.role in ("chords", "bass", "arp") and t.notes and not t.muted]
    if not any(t.role == "chords" for t in tracks):
        return []
    out = []
    for bar in range(int(math.ceil(loop_beats / BEATS_PER_BAR))):
        a, b = bar * float(BEATS_PER_BAR), (bar + 1) * float(BEATS_PER_BAR)
        w, low = np.zeros(12), None
        for t in tracks:
            loop = float(t.length_bars * BEATS_PER_BAR)
            for n in t.notes:
                on = n.beat + math.floor(a / loop) * loop
                over = min(b, on + n.duration) - max(a, on)
                if over > 0:
                    w[n.pitch % 12] += over * (1.0 if t.role == "chords" else 0.5)
                    if low is None or n.pitch < low:
                        low = n.pitch
        pcs = {p for p in range(12) if w[p] > 0.18 * w.max()} if w.max() > 0 else set()
        out.append((a, b, pcs, None if low is None else _root_of(pcs, low % 12)))
    return out


def _root_of(pcs: set[int], bass: int) -> int:
    """The root of a handful of notes: the one with a fifth above it, the bass if in doubt."""
    for r in [bass, *sorted(pcs)]:
        if (r + 7) % 12 in pcs and ((r + 3) % 12 in pcs or (r + 4) % 12 in pcs):
            return r
    return bass


def moved(song, transpose: int):
    """The song as a voice recorded `transpose` semitones ago hears it (its own key and chords)."""
    if not transpose:
        return song
    from backend.ai.music_theory import NOTE_NAMES, pitch_class
    key = NOTE_NAMES[(pitch_class(song.key) - transpose) % 12]
    prog = [s.model_copy(update={"chord": transpose_chord(s.chord, -transpose, key, song.mode)}) for s in song.progression]
    return song.model_copy(update={"key": key, "progression": prog})


# ------------------------------------------------------------------ pitch correction
def targets(midi: np.ndarray, beats: np.ndarray, harmony: Harmony, tune_to: str = "scale", bias: float = 0.5) -> np.ndarray:
    """The note meant in every frame (nan where nothing is sung). Found for the whole phrase at once:
    changing the note costs something, so vibrato and scoops do not flip it, and with
    tune_to="chords" the notes of the chord pull a little harder than the others."""
    out = np.full(len(midi), np.nan)
    v = np.isfinite(midi)
    if not v.any():
        return out
    lo, hi = int(np.floor(np.nanmin(midi))) - 4, int(np.ceil(np.nanmax(midi))) + 4
    notes = np.arange(lo, hi + 1)
    cache: dict[Span, np.ndarray] = {}
    rows = np.empty((int(v.sum()), len(notes)))
    idx = np.flatnonzero(v)
    d = np.abs(midi[idx, None] - notes[None, :])
    rows[:] = np.minimum(d * d, 9.0) * 0.5
    if tune_to != "chromatic":
        plain = np.array([0.0 if n % 12 in harmony.scale else 1e4 for n in notes])
        for r, i in enumerate(idx):
            if tune_to != "chords":
                rows[r] += plain
                continue
            s = harmony.at(beats[i])
            extra = cache.get(s)
            if extra is None:
                extra = cache[s] = np.array([1e4 if n % 12 not in s.legal else 0.0 if n % 12 in s.chord or not s.chord else 0.25 * bias
                                             for n in notes])
            rows[r] += extra
    # phrases are independent of each other
    gaps = np.flatnonzero(np.diff(idx) > int(0.09 / FRAME_S)) + 1
    for a, b in zip([0, *gaps], [*gaps, len(idx)]):
        path = np.empty(b - a, dtype=np.int64)
        kernels.cheapest_path(np.ascontiguousarray(rows[a:b]), 1.2, path)
        out[idx[a:b]] = notes[path]
    return out


def _smooth(x: np.ndarray, frames: float) -> np.ndarray:
    k = int(frames) | 1
    if k < 3:
        return x
    w = np.hanning(k + 2)[1:-1]
    return np.convolve(np.pad(x, k // 2, mode="edge"), w / w.sum(), "valid")


def correction(midi: np.ndarray, target: np.ndarray, amount: float, retune_ms: float, humanize: float) -> np.ndarray:
    """What to add to the pitch in every frame.

    `retune_ms` 0 snaps onto the note, 20 to 35 sounds like a studio, 50 and more leaves the
    slides in. `humanize` keeps that share of the vibrato, whatever the rest does."""
    n = len(midi)
    out = np.zeros(n)
    v = np.isfinite(midi) & np.isfinite(target)
    if not v.any() or amount <= 0.0:
        return out
    idx = np.flatnonzero(v)
    a = 1.0 if retune_ms < 1.0 else 1.0 - math.exp(-FRAME_S * 1000.0 / retune_ms)
    gaps = np.flatnonzero(np.diff(idx) > int(0.06 / FRAME_S)) + 1
    for p, q in zip([0, *gaps], [*gaps, len(idx)]):
        i = idx[p:q]
        off = target[i] - midi[i]
        change = np.flatnonzero(np.diff(target[i]) != 0) + 1
        keep = np.empty_like(off)
        for s, e in zip([0, *change], [*change, len(i)]):          # note by note: vibrato is what is left
            slow = _smooth(off[s:e], min(e - s, 0.19 / FRAME_S))   # after a vibrato cycle is averaged out
            keep[s:e] = slow + (1.0 - humanize) * (off[s:e] - slow)
        if a >= 1.0:
            c = keep
        else:
            c = np.empty_like(keep)
            kernels.glide(keep, 0.5 * keep[0], a, a, c)
        out[i] = np.clip(c, -3.5, 3.5) * amount
    # between the notes: hold, so a consonant does not make the pitch jump
    last = np.maximum.accumulate(np.where(v, np.arange(n), 0))
    return np.where(v, out, out[last])


# ------------------------------------------------------------------ harmony voices
@dataclass(frozen=True)
class Part:
    """One backing voice, described relative to the lead."""
    name: str
    step: int                    # chord tones up (+1, +2) or down (-1, -2) from the lead; 0 with `octave`
    octave: int = 0              # -1 / +1: a plain octave, 0 with step 0: a double
    pan: float = 0.0
    delay_ms: float = 0.0
    gain: float = 0.5
    formant: float = 0.0
    cents: float = 0.0
    tighten: float = 0.35
    humanize: float = 0.3
    air: float = 0.0             # 0..1 extra breath


STYLES: dict[str, tuple[str, tuple[Part, ...]]] = {
    "lush": ("Four parts: thirds left and right, an airy octave.", (
        Part("high", +1, 0, -0.75, 16.0, 0.46, +0.7, +4.0, 0.42, 0.35),
        Part("low", -1, 0, +0.75, 28.0, 0.46, -0.8, -5.0, 0.30, 0.45),
        Part("octave", 0, +1, 0.12, 22.0, 0.24, +1.0, +7.0, 0.36, 0.25, 0.8))),
    "trio": ("Two close voices around the lead.", (
        Part("high", +1, 0, -0.45, 13.0, 0.5, +0.5, +3.0, 0.45, 0.3),
        Part("low", -1, 0, +0.45, 21.0, 0.5, -0.5, -4.0, 0.40, 0.35))),
    "warm": ("A third and an octave below: deep and close.", (
        Part("low", -1, 0, -0.4, 17.0, 0.5, -0.8, -4.0, 0.35, 0.4),
        Part("sub", 0, -1, +0.3, 24.0, 0.42, -0.6, +3.0, 0.35, 0.3))),
    "double": ("The same line twice more, tight, left and right.", (
        Part("left", 0, 0, -0.8, 13.0, 0.55, +0.3, +9.0, 0.45, 0.5),
        Part("right", 0, 0, +0.8, 22.0, 0.55, -0.3, -10.0, 0.25, 0.6))),
    "octaves": ("An octave above and one below.", (
        Part("octave", 0, +1, -0.35, 14.0, 0.36, +0.6, +5.0, 0.4, 0.3, 0.4),
        Part("sub", 0, -1, +0.35, 22.0, 0.45, -0.5, -4.0, 0.35, 0.3))),
    "third": ("One voice a third above.", (Part("high", +1, 0, 0.35, 16.0, 0.55, +0.5, +3.0, 0.4, 0.3),)),
    "fifth": ("One voice a fifth above.", (Part("fifth", +2, 0, 0.35, 16.0, 0.5, +0.5, +3.0, 0.4, 0.3),)),
    "gospel": ("Three voices on the chord and a low octave.", (
        Part("high", +1, 0, -0.55, 14.0, 0.5, +0.6, +4.0, 0.4, 0.3),
        Part("fifth", +2, 0, +0.55, 23.0, 0.42, +0.9, -4.0, 0.34, 0.3),
        Part("low", -1, 0, -0.25, 19.0, 0.44, -0.6, +3.0, 0.38, 0.35),
        Part("sub", 0, -1, +0.2, 27.0, 0.36, -0.8, -3.0, 0.3, 0.3))),
}
_NAMES = {"choir": "lush", "lush choir": "lush", "4 part": "lush", "four part": "lush", "trio": "trio", "three part": "trio",
          "two part": "third", "tight double": "double", "doubled": "double", "doubles": "double", "adt": "double", "octave": "octaves",
          "thirds": "third", "fifths": "fifth", "stack": "gospel", "dry": "", "none": "", "solo": "", "off": "", "no": "", "remove": "",
          "just me": "", "lead only": ""}


def style_of(name) -> str | None:
    """"tight double" -> "double", "dry" -> "" (no harmonies), None when it means nothing."""
    if name is None:
        return None
    if isinstance(name, bool):
        return "lush" if name else ""
    key = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    if key in STYLES or key == "":
        return key
    if key in _NAMES:
        return _NAMES[key]
    return next((s for s in STYLES if s in key), next((v for k, v in _NAMES.items() if k in key.split()), None))


REACH = 12.0             # semitones a voice may be moved: beyond an octave it falls apart


def _ladder(lead: float, span: Span, scale: frozenset, step: int) -> float:
    """`step` chord tones above or below a note; the first one at least a third away. Without a chord,
    thirds of the scale."""
    pcs = span.chord or scale
    each = 1 if span.chord else 2
    up = step > 0
    sign = 1 if up else -1
    p, left = int(round(lead)), abs(step)
    count = 0
    q = p
    first = True
    for _ in range(40):
        q += sign
        if q % 12 not in pcs:
            continue
        count += 1
        if first and abs(q - p) < 3:                       # a second is not a harmony
            if span.chord:
                count -= 1
            continue
        if count >= each:
            left -= 1
            count = 0
            first = False
            if left == 0:
                return float(q)
    return lead + sign * 4.0


def voicing(parts: tuple[Part, ...], lead: float, shift: float, span: Span, scale: frozenset) -> tuple[float, ...]:
    """The notes the backing voices sing while the lead means `lead` and is itself moved by `shift`.

    Everything is made from the same recording, so no voice may end up more than REACH away from it.
    When a lead has been moved up towards an octave (a man's voice turned into a woman's), the voices
    that would sit above it are turned over: the third above becomes the same chord tone below the
    lead, the octave above joins it as a wide double. The same goes, upside down, for a lead moved
    down. Two voices that would then sing the same note are spread over the chord again."""
    here = lead + shift
    near = lambda x: abs(x - lead) <= REACH + 0.01
    out: list[float] = []
    for part in parts:
        if part.step == 0:
            want = here + 12.0 * part.octave
            out.append(want if near(want) else here)
            continue
        want = _ladder(here, span, scale, part.step)
        if not near(want):                                  # the same chord tone on the other side of the lead
            want += -12.0 if want > here else 12.0
        if not near(want) or want in out:                   # taken: the next chord tone nobody sings
            free = [_ladder(here, span, scale, k) for k in (-1, 1, -2, 2, -3, 3)]
            free = [x for x in free if near(x) and x not in out and abs(x - here) < 12.0]
            want = min(free, key=lambda x: abs(x - here)) if free else here
        out.append(want)
    return tuple(out)


def part_curves(parts: tuple[Part, ...], target: np.ndarray, beats: np.ndarray, shift: float, harmony: Harmony) -> list[np.ndarray]:
    """For every backing voice the pitch (midi) it sings in each frame, nan where the lead does not."""
    out = [np.full(len(target), np.nan) for _ in parts]
    seen: dict[tuple, tuple[float, ...]] = {}
    for i in np.flatnonzero(np.isfinite(target)):
        span = harmony.at(beats[i])
        key = (target[i], span)
        hit = seen.get(key)
        if hit is None:
            hit = seen[key] = voicing(parts, float(target[i]), shift, span, harmony.scale)
        for curve, note in zip(out, hit):
            curve[i] = note
    return out


def spread(shift: float) -> float:
    """How different the vocal tracts of the backing voices may be: less when the whole group has been
    moved to another register, so that everybody stays there."""
    return 0.7 if abs(shift) >= 6.0 else 1.0


# ------------------------------------------------------------------ another singer
VOICES = ("", "female", "male")


@dataclass(frozen=True)
class Tract:
    pitch: float = 0.0
    formant: float = 0.0
    low_cut: float = 0.0         # Hz, 0 = leave
    air_db: float = 0.0


def singer(voice: str, median_hz: float | None) -> Tract:
    """What turns this voice into a woman's or a man's. A low voice goes up a whole octave (so it stays
    on the chords) and gets a shorter vocal tract; one that is high already only gets the tract."""
    hz = median_hz or 150.0
    if voice == "female":
        if hz < 165.0:
            return Tract(12.0, 4.0, 130.0, 3.0)
        return Tract(0.0, 2.5 if hz < 180.0 else float(np.interp(hz, (180.0, 260.0), (2.5, 1.5))), 120.0, 2.0)
    if voice == "male":
        if hz > 200.0:
            return Tract(-12.0, -3.6, 0.0, -1.0)
        return Tract(0.0, -2.5 if hz > 165.0 else float(np.interp(hz, (110.0, 165.0), (-1.2, -2.2))), 0.0, -0.5)
    return Tract()


# ------------------------------------------------------------------ timing
def tighten_map(n: int, onsets_s: list[float], first_beat: float, bps: float, amount: float, grid: float = 0.5,
                swing: float = 0.0) -> np.ndarray | None:
    """Pull syllables towards the grid. -> which frame of the recording is heard in each of the n
    frames, or None when there is nothing to do. Never plays faster than 1.5x or slower than 0.65x."""
    if amount <= 0.0 or not onsets_s:
        return None
    from backend.audio.sequencer import swing_warp
    src, dst = [0.0], [0.0]
    for s in onsets_s:
        beat = first_beat + s * bps
        q = swing_warp(round(beat / grid) * grid, swing)
        off = (q - beat) / bps
        if abs(off) > 0.075:                                    # too far off to be meant for this line
            continue
        t = s + off * amount
        if t - dst[-1] < 0.05 or s - src[-1] < 0.05:
            continue
        rate = (s - src[-1]) / (t - dst[-1])
        if not 0.65 <= rate <= 1.5:
            t = dst[-1] + (s - src[-1]) / min(1.5, max(0.65, rate))
        src.append(s)
        dst.append(t)
    end = (n - 1) * FRAME_S
    while len(src) > 1 and not 0.65 <= (end - src[-1]) / max(1e-6, end - dst[-1]) <= 1.5:
        src.pop()
        dst.pop()
    if len(src) == 1:
        return None
    src.append(end)
    dst.append(end)
    return np.interp(np.arange(n) * FRAME_S, dst, src) / FRAME_S


__all__ = ["Harmony", "Span", "Part", "STYLES", "Tract", "VOICES", "allowed", "correction", "moved", "part_curves",
           "singer", "spread", "style_of", "targets", "tighten_map", "voicing"]
