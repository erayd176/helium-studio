"""Beat/bar scheduling: turns looping note clips into sample-accurate note events.

Time is kept in beats (float64). For every rendered segment the engine asks, per track,
"which notes start or end inside the beat window [b0, b1)?" and gets back events with
sample offsets. Clips loop independently at their own length, so a 1-bar drum loop and a
4-bar chord loop stay phase-locked to the same global bar grid.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from backend.audio.instruments.base import NOTE_OFF, NOTE_ON
from backend.config import BEATS_PER_BAR, SAMPLE_RATE

_EPS = 1e-9          # window bias so notes sitting exactly on a block edge are never dropped
_MIN_GATE = 0.02     # beats
_MIN_CHASE = 0.5     # beats a held note must have left to be picked up mid-way


def swing_warp(beat: float, swing: float) -> float:
    """Delay the off-beat 16th inside every 8th note. swing 0 = straight, ~0.33 = triplet feel."""
    if swing <= 0.0:
        return beat
    base = math.floor(beat * 2.0 + 1e-9) * 0.5
    x = beat - base
    s = min(0.5, swing) * 0.25
    if x < 0.25:
        y = x * (0.25 + s) / 0.25
    else:
        y = 0.25 + s + (x - 0.25) * (0.25 - s) / 0.25
    return base + y


@dataclass
class Clip:
    on: np.ndarray           # sorted onset beats in [0, loop_beats)
    pitch: np.ndarray
    vel: np.ndarray
    dur: np.ndarray
    loop_beats: float
    sig: tuple = ()

    @property
    def empty(self) -> bool:
        return self.on.size == 0


def clip_signature(notes, length_bars: int, swing: float) -> tuple:
    return (length_bars, round(swing, 4), hash(tuple((n.beat, n.duration, n.pitch, n.velocity) for n in notes)), len(notes))


def compile_clip(notes, length_bars: int, swing: float) -> Clip:
    loop = float(max(1, length_bars) * BEATS_PER_BAR)
    rows = []
    for n in notes:
        b = n.beat % loop
        rows.append((min(swing_warp(b, swing), loop - 1e-6), n.pitch, n.velocity, max(_MIN_GATE, n.duration)))
    rows.sort(key=lambda r: (r[0], r[1]))
    if rows:
        on = np.array([r[0] for r in rows], dtype=np.float64)
        pitch = np.array([r[1] for r in rows], dtype=np.int32)
        vel = np.array([r[2] for r in rows], dtype=np.int32)
        dur = np.array([r[3] for r in rows], dtype=np.float64)
    else:
        on = np.zeros(0, dtype=np.float64)
        pitch = vel = np.zeros(0, dtype=np.int32)
        dur = np.zeros(0, dtype=np.float64)
    return Clip(on, pitch, vel, dur, loop, clip_signature(notes, length_bars, swing))


@dataclass
class NoteScheduler:
    """Per-track pending note-offs. A retriggered pitch supersedes its older note-off."""
    heap: list = field(default_factory=list)
    token: dict = field(default_factory=dict)
    _n: int = 0
    chase: bool = False      # pick up notes that are already being held (after a swap mid-chord)

    def events(self, clip: Clip | None, b0: float, b1: float, spb: float, n: int) -> list:
        """Events for beat window [b0, b1) rendered as n frames -> [(offset, kind, pitch, vel)]."""
        ev: list = []
        last = n - 1
        heap, token = self.heap, self.token
        while heap and heap[0][0] < b1:
            t_off, pitch, tok = heapq.heappop(heap)
            if token.get(pitch) != tok:
                continue
            del token[pitch]
            off = int((t_off - b0) * spb)
            ev.append((0 if off < 0 else last if off > last else off, NOTE_OFF, pitch, 0))
        if clip is not None and clip.on.size:
            loop = clip.loop_beats
            w0, w1 = b0 - _EPS, b1 - _EPS
            k = math.floor(w0 / loop)
            lo, hi = w0 - k * loop, w1 - k * loop
            spans = [(lo, min(hi, loop), k * loop)]
            if hi > loop:
                spans.append((0.0, hi - loop, (k + 1) * loop))
            on = clip.on
            if self.chase:
                for base, at in ((k * loop, lo), ((k - 1) * loop, lo + loop)):
                    if base < 0:
                        continue                          # nothing was held before the first pass
                    for i in np.flatnonzero((on < at) & (on + clip.dur > at + _MIN_CHASE)):
                        pitch = int(clip.pitch[i])
                        if pitch in token:
                            continue
                        ev.append((0, NOTE_ON, pitch, int(clip.vel[i])))
                        self._n += 1
                        token[pitch] = self._n
                        heapq.heappush(heap, (base + float(on[i] + clip.dur[i]), pitch, self._n))
            for a, b, base in spans:
                i0 = int(np.searchsorted(on, a, "left"))
                i1 = int(np.searchsorted(on, b, "left"))
                for i in range(i0, i1):
                    t_on = base + float(on[i])
                    off = int((t_on - b0) * spb)
                    off = 0 if off < 0 else last if off > last else off
                    pitch = int(clip.pitch[i])
                    if pitch in token:                    # same pitch still ringing: end it first
                        ev.append((off, NOTE_OFF, pitch, 0))
                    ev.append((off, NOTE_ON, pitch, int(clip.vel[i])))
                    self._n += 1
                    token[pitch] = self._n
                    heapq.heappush(heap, (t_on + float(clip.dur[i]), pitch, self._n))
        self.chase = False
        if len(ev) > 1:
            ev.sort(key=lambda e: (e[0], e[1]))           # at equal offsets: offs before ons
        return ev

    def flush(self) -> list[int]:
        """Forget every pending note-off; returns the pitches that were still sounding."""
        pitches = list(self.token)
        self.heap.clear()
        self.token.clear()
        return pitches


class Transport:
    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.bpm = 122.0
        self.beat = 0.0          # beats since play started
        self.playing = False

    @property
    def spb(self) -> float:      # samples per beat
        return self.sr * 60.0 / self.bpm

    @property
    def bps(self) -> float:      # beats per sample
        return self.bpm / (60.0 * self.sr)

    @property
    def bar(self) -> int:
        return int(self.beat // BEATS_PER_BAR)

    def next_bar_beat(self) -> float:
        return (math.floor(self.beat / BEATS_PER_BAR) + 1) * float(BEATS_PER_BAR)
