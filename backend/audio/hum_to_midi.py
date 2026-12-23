"""A hummed line -> scale-quantized NoteEvents.

Hum or sing a line; it comes back as MIDI snapped to the session key and rhythmic grid, ready to be
played by any synth. The listening is done in backend.audio.voice.analysis."""
from __future__ import annotations

import math

import numpy as np

from backend.ai.music_theory import chord_tones, snap_to_scale
from backend.audio.voice import analysis
from backend.audio.voice.analysis import HOP
from backend.audio.voice.take import DOWNBEAT_S
from backend.state.models import NoteEvent

TRACK_SR = analysis.RATE


def track_pitch(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (midi per frame [nan = unvoiced], rms per frame, frame times in seconds)."""
    p = analysis.track(y, sr)
    return p.midi, p.rms, np.arange(len(p)) * analysis.FRAME_S


def segments(notes: list) -> list[tuple[float, float, float, float]]:
    """analysis.Note -> (start s, end s, midi, loudness 0..1 against the loudest one)"""
    top = max((n.level for n in notes), default=0.0)
    return [(n.start, n.end, n.midi, 10.0 ** ((n.level - top) / 20.0)) for n in notes]


def analyse(y: np.ndarray, sr: int) -> list[tuple[float, float, float, float]]:
    """The slow half: pitch-track a take and cut it into notes (start s, end s, midi, loudness).
    The result can be read into notes again and again with different settings."""
    y = analysis.at_rate(analysis.clean(y, sr), sr)
    if y.size < analysis.WINDOW:
        return []
    return segments(analysis.notes_of(analysis.track(y, analysis.RATE), y, analysis.RATE))


def hum_to_notes(y: np.ndarray, sr: int, bpm: float, key: str, mode: str, grid: float = 0.25,
                 total_beats: float = 16.0, start_beat: float = 0.0, center: int | None = None,
                 snap: str = "scale", strength: float = 1.0, chord_at=None) -> list[NoteEvent]:
    """Full pipeline: analyse() then segments_to_notes()."""
    return segments_to_notes(analyse(y, sr), bpm, key, mode, grid, total_beats, start_beat, center, snap, strength, chord_at)


# ------------------------------------------------------------------ what was meant
TUNING = np.arange(-0.6, 0.61, 0.1)      # semitones a whole line may be off
LATE_S = np.arange(-0.03, 0.101, 0.01)   # seconds a whole line may be behind the beat
OFF_ST, STEP_ST = 0.55, 0.50             # how exactly people hit a note, and the distance to the next one
JITTER_S = 0.040                         # and a moment


def in_key(pitches: list[float], key: str, mode: str) -> list[int]:
    """The line of scale notes that was most likely meant.

    Few people hum a note dead on, but they do go up where the tune goes up. Rounding every note by
    itself turns 49.0 47.2 48.4 into the same C three times; here the steps between the notes count
    as much as the notes, and the line as a whole may be a little flat or sharp."""
    x = np.asarray(pitches, dtype=float)
    pcs = {snap_to_scale(p, key, mode) % 12 for p in range(60, 72)}
    rows = [np.array([p for p in range(int(v) - 4, int(v) + 6) if p % 12 in pcs]) for v in x]
    best, line = np.inf, []
    for off in TUNING:
        cost = ((x[0] - off - rows[0]) / OFF_ST) ** 2 + (off / 0.35) ** 2
        came = []
        for i in range(1, len(x)):
            step = np.minimum(((x[i] - x[i - 1]) - (rows[i][:, None] - rows[i - 1][None, :])) ** 2 / STEP_ST ** 2, 12.0)
            total = step + cost[None, :]
            k = np.argmin(total, axis=1)
            came.append(k)
            cost = total[np.arange(len(k)), k] + ((x[i] - off - rows[i]) / OFF_ST) ** 2
        if cost.min() < best - 1e-9:
            best, j = float(cost.min()), int(np.argmin(cost))
            line = [j]
            for k in reversed(came):
                j = int(k[j])
                line.append(j)
            line.reverse()
    return [int(r[j]) for r, j in zip(rows, line)]


def on_grid(beats: list[float], bps: float, grid: float) -> tuple[list[float], float]:
    """-> (the grid position every note was most likely meant for, how many beats late the line is).

    A voice comes in behind the beat, by about as much on every note, and a note close to a beat is
    more often meant for the beat than for the sixteenth after it. No two notes share a position."""
    x = np.asarray(beats, dtype=float)
    wide = 2 if grid >= 0.2 else 4
    near = np.round(x / grid)[:, None] + np.arange(-wide, wide + 1)[None, :]
    pos = near * grid
    whole, half = np.abs(pos - np.round(pos)) < 1e-3, np.abs(2 * pos - np.round(2 * pos)) < 1e-3
    odd = np.where(whole, 0.0, np.where(half, 0.25, 0.9 if grid < 0.3 else 0.35))
    best, line, late = np.inf, [], 0.0
    for s in LATE_S:
        fit = ((x[:, None] - s * bps - pos) / (JITTER_S * bps)) ** 2 + odd
        cost = fit[0] + ((s - 0.02) / 0.035) ** 2
        came = []
        for i in range(1, len(x)):
            total = np.where(near[i][:, None] > near[i - 1][None, :], cost[None, :], cost[None, :] + 40.0)
            k = np.argmin(total, axis=1)
            came.append(k)
            cost = total[np.arange(len(k)), k] + fit[i]
        if cost.min() < best - 1e-9:
            best, j, late = float(cost.min()), int(np.argmin(cost)), float(s * bps)
            line = [j]
            for k in reversed(came):
                j = int(k[j])
                line.append(j)
            line.reverse()
    return [float(p[j]) for p, j in zip(pos, line)], late


def segments_to_notes(segs: list, bpm: float, key: str, mode: str, grid: float = 0.25,
                      total_beats: float = 16.0, start_beat: float = 0.0, center: int | None = None,
                      snap: str = "scale", strength: float = 1.0, chord_at=None) -> list[NoteEvent]:
    """`start_beat` is where in the global bar grid the take began, so notes land where they
    were sung relative to the music. `center` re-registers the line by whole octaves (72 for a
    lead, 40 for a bass ...).

    `snap`: "scale" keeps every note in the key, "chromatic" keeps exactly what was sung (to the
    nearest semitone), "chords" pulls long notes onto the chord playing underneath
    (`chord_at(beat) -> Chord`). `strength` 1 puts note starts on the grid, 0 leaves the timing
    as performed, in between moves them part of the way."""
    if not segs:
        return []
    if center is not None:
        med = float(np.median([s[2] for s in segs]))
        shift = 12 * round((center - med) / 12.0)
    else:
        shift = 0
    grid = max(0.0625, float(grid))
    strength = max(0.0, min(1.0, float(strength)))
    bps = bpm / 60.0
    out: list[NoteEvent] = []
    segs = sorted(segs)
    slots, late = on_grid([start_beat + s[0] * bps for s in segs], bps, grid)
    meant = in_key([s[2] + shift for s in segs], key, mode) if snap != "chromatic" else []
    for i, (start, end, pitch, loud) in enumerate(segs):
        raw0, raw1 = start_beat + start * bps, start_beat + end * bps     # positions on the song's grid
        q0 = slots[i]
        q1 = round((raw1 - late) / grid) * grid
        b0 = raw0 + (q0 - raw0) * strength
        b1 = raw1 + (q1 - raw1) * strength
        dur = max(grid if strength > 0.5 else 0.08, b1 - b0)
        beat = round(b0 % total_beats, 4)
        if total_beats - beat <= DOWNBEAT_S * bps * (1.0 - strength) + 1e-4:      # a hair early is meant for beat one
            beat = 0.0
        if snap == "chromatic":
            p = int(round(pitch + shift))
        elif snap == "chords" and chord_at is not None:
            p = meant[i]
            if dur >= 0.5:                                   # passing notes may stay outside the chord
                tones = chord_tones(chord_at(beat), int(pitch + shift) - 7, int(pitch + shift) + 7)
                near = [t for t in tones if abs(t - (pitch + shift)) <= 2.2]
                if near:
                    p = min(near, key=lambda t: abs(t - (pitch + shift)))
        else:
            p = meant[i]
        vel = int(max(50, min(122, 58 + 70 * math.sqrt(max(0.0, loud)))))
        if out and abs(out[-1].beat - beat) < 1e-6:          # two notes quantized onto the same slot
            if out[-1].pitch == p:
                continue
            beat = (beat + grid) % total_beats
        out.append(NoteEvent(beat=beat, duration=round(min(dur, total_beats), 4), pitch=int(max(0, min(127, p))), velocity=vel))
    # trim overlaps so a mono line stays mono
    out.sort(key=lambda n: n.beat)
    for a, b in zip(out, out[1:]):
        if a.beat + a.duration > b.beat + 1e-6:
            a.duration = max(min(grid * 0.5, 0.06), round(b.beat - a.beat, 4))
    return out
