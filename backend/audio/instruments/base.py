"""Instrument base class and the shared polyphonic voice/envelope bookkeeping.

Contract: `render(n)` returns a fresh stereo block of shape (2, n) float32 and must be
fully vectorized. Sample-accurate note timing comes for free from `process_block`, which
splits a block at event offsets and renders the pieces in between.
"""
from __future__ import annotations

import numpy as np

from backend.config import BLOCK_SIZE, SAMPLE_RATE

NOTE_ON = 1
NOTE_OFF = 0
F32 = np.float32


class Instrument:
    engine = "instrument"
    trim = 1.0          # per-preset gain staging (see scripts/calibrate_levels.py)

    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.beat = 0.0                 # transport position at the start of the current block
        self.bps = 2.0 / sr             # beats per sample (120 bpm until the engine says otherwise)
        self.playing = False

    # -- performance ---------------------------------------------------------------
    def note_on(self, pitch: int, velocity: int) -> None:  # pragma: no cover - interface
        pass

    def note_off(self, pitch: int) -> None:  # pragma: no cover - interface
        pass

    def all_notes_off(self) -> None:
        pass

    def set_params(self, patch) -> None:
        """Live-tweak the seven standard knobs and the engine's own `patch.params`."""

    def sync(self, loop_pos: float, playing: bool) -> None:
        """Position hint for clip-based instruments (audio loops)."""

    def clock(self, beat: float, bps: float, playing: bool) -> None:
        """Song clock, once per block: lets LFOs and tremolos lock to the tempo."""
        self.beat = beat
        self.bps = bps
        self.playing = playing

    def is_silent(self) -> bool:
        return True

    def close(self) -> None:
        pass

    # -- rendering -----------------------------------------------------------------
    def render(self, n: int) -> np.ndarray:  # pragma: no cover - interface
        return np.zeros((2, n), dtype=F32)

    def process_block(self, n: int, events) -> np.ndarray:
        """events: iterable of (offset, kind, pitch, velocity), sorted by offset."""
        if not events:
            return self.render(n)
        out = np.empty((2, n), dtype=F32)
        pos = 0
        for off, kind, pitch, vel in events:
            if off > n:
                off = n
            if off > pos:
                out[:, pos:off] = self.render(off - pos)
                pos = off
            if kind == NOTE_ON:
                self.note_on(pitch, vel)
            else:
                self.note_off(pitch)
        if pos < n:
            out[:, pos:] = self.render(n - pos)
        return out


class VoiceBank:
    """Fixed pool of voices with a vectorized analytic ADSR.

    Because notes only start/stop on segment boundaries, every voice is in exactly one
    regime (held or released) for a whole segment, so the envelope is a closed-form
    function of time and needs no per-sample state machine.
    """

    def __init__(self, n_voices: int, sr: int, mono: bool = False):
        self.n = 1 if mono else n_voices
        self.sr = sr
        self.mono = mono
        n = self.n
        self.active = np.zeros(n, dtype=bool)
        self.released = np.zeros(n, dtype=bool)
        self.pitch = np.full(n, -1, dtype=np.int32)
        self.vel = np.zeros(n, dtype=F32)
        self.t_on = np.zeros(n, dtype=F32)        # samples since (re)trigger
        self.t_rel = np.zeros(n, dtype=F32)       # samples since release
        self.a0 = np.zeros(n, dtype=F32)          # level at (re)trigger -> click-free steals
        self.rel_level = np.zeros(n, dtype=F32)
        self.level = np.zeros(n, dtype=F32)
        self.serial = np.zeros(n, dtype=np.int64)
        self._count = 0
        self._ar = np.arange(max(BLOCK_SIZE, 4096), dtype=F32)
        self.set_adsr(0.01, 0.2, 0.7, 0.25)

    def set_adsr(self, attack: float, decay: float, sustain: float, release: float) -> None:
        self.att = F32(max(8.0, attack * self.sr))
        self.dec_tau = F32(max(16.0, decay * 0.35 * self.sr))
        self.sus = F32(min(1.0, max(0.0, sustain)))
        self.rel_tau = F32(max(48.0, release * 0.30 * self.sr))

    # -- allocation ----------------------------------------------------------------
    def allocate(self, pitch: int) -> int:
        if self.mono:
            return 0
        same = np.nonzero(self.active & (self.pitch == pitch))[0]
        if same.size:
            return int(same[0])
        free = np.nonzero(~self.active)[0]
        if free.size:
            return int(free[0])
        rel = np.nonzero(self.released)[0]
        if rel.size:
            return int(rel[np.argmin(self.level[rel])])
        return int(np.argmin(self.serial))

    def trigger(self, v: int, pitch: int, vel_gain: float) -> bool:
        """Start voice v. Returns True if the voice was already sounding (steal/retrigger)."""
        was_active = bool(self.active[v])
        self.a0[v] = self.level[v] if was_active else 0.0
        self.active[v] = True
        self.released[v] = False
        self.pitch[v] = pitch
        self.vel[v] = vel_gain
        self.t_on[v] = 0.0
        self.t_rel[v] = 0.0
        self._count += 1
        self.serial[v] = self._count
        return was_active

    def release(self, pitch: int) -> None:
        m = self.active & ~self.released & (self.pitch == pitch)
        if m.any():
            self.released[m] = True
            self.rel_level[m] = self.level[m]
            self.t_rel[m] = 0.0

    def release_all(self) -> None:
        m = self.active & ~self.released
        if m.any():
            self.released[m] = True
            self.rel_level[m] = self.level[m]
            self.t_rel[m] = 0.0

    def held_count(self) -> int:
        return int(np.count_nonzero(self.active & ~self.released))

    def active_idx(self) -> np.ndarray:
        return np.nonzero(self.active)[0]

    def any_active(self) -> bool:
        return bool(self.active.any())

    # -- envelope ------------------------------------------------------------------
    def envelope(self, idx: np.ndarray, n: int) -> np.ndarray:
        """(len(idx), n) amplitude envelope for this segment; advances voice clocks and
        retires voices whose release has decayed below -80 dB."""
        ar = self._ar[:n]
        env = np.empty((idx.size, n), dtype=F32)
        rel = self.released[idx]
        held = ~rel
        if held.any():
            hi = idx[held]
            t = self.t_on[hi, None] + ar
            a0 = self.a0[hi, None]
            att = self.att
            env[held] = np.where(
                t < att,
                a0 + (1.0 - a0) * (t / att),
                self.sus + (1.0 - self.sus) * np.exp(-(t - att) / self.dec_tau),
            )
        if rel.any():
            ri = idx[rel]
            t = self.t_rel[ri, None] + ar
            env[rel] = self.rel_level[ri, None] * np.exp(-t / self.rel_tau)
            self.t_rel[ri] += n
        self.t_on[idx] += n
        last = env[:, -1]
        self.level[idx] = last
        # released voices that have faded out, plus held voices of sustain-less patches
        # (plucks, pianos) that have already decayed to nothing
        done = (last < 1e-4) & (rel | (self.t_on[idx] > self.att * 2.0))
        if done.any():
            d = idx[done]
            self.active[d] = False
            self.released[d] = False
            self.level[d] = 0.0
        return env


def vel_gain(velocity: int, curve: float = 1.4) -> float:
    return (max(1, min(127, velocity)) / 127.0) ** curve
