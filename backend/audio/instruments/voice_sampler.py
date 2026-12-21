"""Plays one recorded note (your voice, a whistle, a glass you tapped) across the keyboard.

The take is analysed once (`backend.audio.sampling`): its pitch is measured, the steady part of
the note becomes a seamless sustain loop, and from then on every key replays it faster or
slower with a normal attack / release envelope. Presets are ways of playing the same sample:
a single voice, a detuned choir of it, a slow pad, a short stab, an octave-down bass.
"""
from __future__ import annotations

import math

import numpy as np

from backend.audio import kernels
from backend.audio.instruments.base import F32, Instrument, VoiceBank, vel_gain
from backend.audio.instruments.common import effective, spec
from backend.config import SAMPLE_RATE

F64 = np.float64

_BASE = dict(
    unison=1, voices=10, spread=0.5, octave=0, from_loop=False, level=1.0,
    attack=0.01, decay=0.3, sustain=1.0, release=0.25, cutoff=1.0, resonance=0.0, detune=0.15,
)
RANGES = dict(unison=(1, 5), voices=(1, 16), spread=(0.0, 1.0), octave=(-2, 2), level=(0.05, 3.0))
CHOICES: dict = {}
STRUCTURAL = ("unison", "voices")

SPECS = [
    spec("unison", "Stacked copies", 1, 5, kind="int", hint="more = a choir of the same voice"),
    spec("spread", "Stereo spread", 0.0, 1.0),
    spec("octave", "Octave", -2, 2, kind="int"),
    spec("from_loop", "Skip the start of the note", kind="bool", hint="smoother, pad-like onset"),
]
KNOBS = dict(attack="Attack", decay="Decay", sustain="Sustain", release="Release", detune="Detune")

PRESETS: dict[str, dict] = {
    "my_voice": dict(_BASE),
    "voice_choir": dict(_BASE, unison=4, spread=1.0, attack=0.12, release=0.6, detune=0.4, level=0.8),
    "voice_pad": dict(_BASE, unison=3, spread=1.0, from_loop=True, attack=0.6, release=1.4, detune=0.3, level=0.8),
    "voice_stab": dict(_BASE, attack=0.003, decay=0.18, sustain=0.0, release=0.12),
    "voice_bass": dict(_BASE, octave=-1, attack=0.006, release=0.12, detune=0.0, spread=0.0, level=1.2),
    "voice_bells": dict(_BASE, octave=1, unison=2, attack=0.002, decay=0.9, sustain=0.0, release=0.8, detune=0.2),
}
META: dict[str, tuple[str, str]] = {
    "my_voice": ("Sampled voice", "one voice natural"),
    "voice_choir": ("Sampled voice", "choir stacked wide"),
    "voice_pad": ("Sampled voice", "pad slow soft"),
    "voice_stab": ("Sampled voice", "short stab chop"),
    "voice_bass": ("Sampled voice", "octave down bass"),
    "voice_bells": ("Sampled voice", "octave up pluck"),
}


class VoiceSampler(Instrument):
    engine = "voice_sampler"

    def __init__(self, preset: str = "my_voice", patch=None, sample: dict | None = None, sr: int = SAMPLE_RATE):
        """sample = {"audio": mono float32, "root": midi (float), "loop_start": int, "loop_end": int}"""
        super().__init__(sr)
        kernels.ensure_compiled()
        self.preset = preset
        self._base = PRESETS.get(preset) or PRESETS["my_voice"]
        self.p = p = effective(self._base, patch, RANGES, CHOICES)
        self._frozen = {k: p[k] for k in STRUCTURAL}
        self.U = U = int(p["unison"])
        self.vb = VoiceBank(int(p["voices"]), sr)
        V = self.vb.n
        audio = None if sample is None else sample.get("audio")
        if audio is None or len(audio) < 512:
            self.ok = False
            audio = np.zeros(1024, dtype=F32)
            self.root, ls, le = 60.0, 256, 1000
        else:
            self.ok = True
            self.root = float(sample.get("root") or 60.0)
            n = len(audio)
            le = int(min(n - 2, max(64, sample.get("loop_end") or n - 2)))
            ls = int(min(le - 64, max(0, sample.get("loop_start") or le // 2)))
        self.sample = np.ascontiguousarray(audio, dtype=F32)
        self.loop_start, self.loop_end = float(ls), float(le)
        self.pos = np.zeros((V, U), dtype=F64)
        self.inc = np.ones((V, U), dtype=F64)
        self._out = np.zeros((2, 4096), dtype=F64)
        self._derive()

    def set_params(self, patch) -> None:
        self.p = effective(self._base, patch, RANGES, CHOICES, self._frozen)
        self._derive()

    def _derive(self) -> None:
        p = self.p
        U = self.U
        self.vb.set_adsr(p["attack"], p["decay"], p["sustain"], p["release"])
        pos = np.linspace(-1.0, 1.0, U) if U > 1 else np.zeros(1)
        self._det = 2.0 ** (pos * p["detune"] * 30.0 / 1200.0)
        ang = (pos * p["spread"] + 1.0) * math.pi / 4.0
        norm = math.sqrt(2.0 / U)
        self._gl = np.cos(ang) * norm
        self._gr = np.sin(ang) * norm

    def note_on(self, pitch: int, velocity: int) -> None:
        if not self.ok:
            return
        vb = self.vb
        v = vb.allocate(pitch)
        ratio = 2.0 ** ((pitch + 12 * int(self.p["octave"]) - self.root) / 12.0)
        span = self.loop_end - self.loop_start
        self.inc[v] = np.minimum(ratio * self._det, span * 0.5)
        start = self.loop_start if self.p["from_loop"] else 0.0
        # copies start a few ms apart so a stack sounds like several singers, not one phasey voice
        self.pos[v] = start + np.arange(self.U) * (0.011 * self.sr if self.U > 1 else 0.0) % max(1.0, span)
        vb.trigger(v, pitch, vel_gain(velocity) * 0.5)

    def note_off(self, pitch: int) -> None:
        self.vb.release(pitch)

    def all_notes_off(self) -> None:
        self.vb.release_all()

    def is_silent(self) -> bool:
        return not self.vb.any_active()

    def render(self, n: int) -> np.ndarray:
        vb = self.vb
        idx = vb.active_idx()
        if idx.size == 0:
            return np.zeros((2, n), dtype=F32)
        U = self.U
        amp = vb.envelope(idx, n) * vb.vel[idx, None]
        out = self._out[:, :n]
        out[:] = 0.0
        pos = np.ascontiguousarray(self.pos[idx].ravel())
        inc = np.ascontiguousarray(self.inc[idx].ravel())
        kernels.sampler_render(self.sample, self.loop_start, self.loop_end, pos, inc,
                               np.ascontiguousarray(np.repeat(amp, U, axis=0), dtype=F32),
                               np.ascontiguousarray(np.tile(self._gl, idx.size)),
                               np.ascontiguousarray(np.tile(self._gr, idx.size)), out)
        self.pos[idx] = pos.reshape(idx.size, U)
        return (out * self.p["level"]).astype(F32)
