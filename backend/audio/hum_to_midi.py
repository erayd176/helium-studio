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
    for start, end, pitch, loud in segs:
        raw0, raw1 = start_beat + start * bps, start_beat + end * bps     # positions on the song's grid
        q0 = round(raw0 / grid) * grid
        q1 = round(raw1 / grid) * grid
        b0 = raw0 + (q0 - raw0) * strength
        b1 = raw1 + (q1 - raw1) * strength
        dur = max(grid if strength > 0.5 else 0.08, b1 - b0)
        beat = round(b0 % total_beats, 4)
        if total_beats - beat <= DOWNBEAT_S * bps * (1.0 - strength) + 1e-4:      # a hair early is meant for beat one
            beat = 0.0
        if snap == "chromatic":
            p = int(round(pitch + shift))
        elif snap == "chords" and chord_at is not None:
            p = snap_to_scale(pitch + shift, key, mode)
            if dur >= 0.5:                                   # passing notes may stay outside the chord
                tones = chord_tones(chord_at(beat), int(pitch + shift) - 7, int(pitch + shift) + 7)
                near = [t for t in tones if abs(t - (pitch + shift)) <= 2.2]
                if near:
                    p = min(near, key=lambda t: abs(t - (pitch + shift)))
        else:
            p = snap_to_scale(pitch + shift, key, mode)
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
