"""Shared body of the two subtractive synths (virtual analog and wavetable).

A subclass only renders its oscillators; everything after that is common: a resonant filter
and filter envelope **per voice** (so every note of a chord opens on its own, like a real
polysynth), amp envelope, one LFO that can move cutoff / pitch / level / timbre and lock to
the song tempo, vibrato, mono glide, analog drift and drive.
"""
from __future__ import annotations

import math

import numpy as np

from backend.audio import kernels
from backend.audio.dsp import TWO_PI, midi_to_hz
from backend.audio.instruments.base import F32, Instrument, VoiceBank, vel_gain
from backend.audio.instruments.common import effective, spec
from backend.config import SAMPLE_RATE

F64 = np.float64

LFO_SHAPES = ("sine", "triangle", "saw", "ramp", "square", "random")

# defaults every subtractive preset starts from
COMMON = dict(
    unison=1, spread=0.6, voices=10, mono=False, glide=0.0, drift=3.0,
    filter_mode="lp24", fenv_oct=0.0, f_att=0.004, f_dec=0.25, f_sus=0.0, keytrack=0.3, vel_filter=0.55,
    lfo_shape="sine", lfo_rate=0.0, lfo_sync=0.0, lfo_cutoff=0.0, lfo_pitch=0.0, lfo_amp=0.0, lfo_timbre=0.0,
    vib_cents=0.0, vib_rate=5.4, sub=0.0, noise=0.0, drive=0.0, level=1.0,
    attack=0.01, decay=0.2, sustain=0.7, release=0.25, cutoff=0.75, resonance=0.2, detune=0.15,
)

COMMON_RANGES = dict(
    unison=(1, 9), spread=(0.0, 1.0), voices=(1, 16), glide=(0.0, 0.5), drift=(0.0, 30.0),
    fenv_oct=(-6.0, 6.0), f_att=(0.001, 4.0), f_dec=(0.01, 8.0), f_sus=(0.0, 1.0), keytrack=(0.0, 1.0),
    vel_filter=(0.0, 1.0), lfo_rate=(0.0, 20.0), lfo_sync=(0.0, 16.0), lfo_cutoff=(0.0, 4.0),
    lfo_pitch=(0.0, 1200.0), lfo_amp=(0.0, 1.0), lfo_timbre=(0.0, 1.0), vib_cents=(0.0, 60.0),
    vib_rate=(0.5, 9.0), sub=(0.0, 1.0), noise=(0.0, 1.0), drive=(0.0, 1.0), level=(0.05, 2.0),
)

COMMON_CHOICES = dict(filter_mode=tuple(kernels.FILTER_MODES), lfo_shape=LFO_SHAPES)

# keys that need a new instrument (voice arrays are sized from them)
COMMON_STRUCTURAL = ("unison", "voices", "mono")

FILTER_SPECS = [
    spec("filter_mode", "Filter type", choices=tuple(kernels.FILTER_MODES), hint="lp = darker, hp = thinner, bp = nasal"),
    spec("fenv_oct", "Filter envelope", -4.0, 5.0, hint="how far each note opens the filter"),
    spec("f_dec", "Filter decay", 0.02, 4.0, hint="how fast it closes again"),
    spec("drive", "Drive", 0.0, 1.0),
]
LFO_SPECS = [
    spec("lfo_shape", "LFO shape", choices=LFO_SHAPES),
    spec("lfo_sync", "LFO length (beats)", 0.0, 8.0, hint="0 = free running at the rate below"),
    spec("lfo_rate", "LFO rate (Hz)", 0.0, 12.0),
    spec("lfo_cutoff", "LFO to filter", 0.0, 3.0),
    spec("lfo_pitch", "LFO to pitch (cents)", 0.0, 100.0),
    spec("lfo_amp", "LFO to volume", 0.0, 1.0),
]
VOICE_SPECS = [
    spec("unison", "Unison voices", 1, 9, kind="int", hint="stacked detuned copies"),
    spec("spread", "Stereo spread", 0.0, 1.0),
    spec("mono", "Mono (one note, glides)", kind="bool"),
    spec("glide", "Glide time", 0.0, 0.3),
    spec("vib_cents", "Vibrato", 0.0, 40.0),
    spec("sub", "Sub oscillator", 0.0, 1.0),
    spec("noise", "Noise", 0.0, 1.0),
]

_RAND = np.random.default_rng(7).uniform(-1.0, 1.0, 1024)


def lfo_value(shape: str, ph):
    """LFO output in -1..1 for a phase in cycles (scalar or array)."""
    fr = ph - np.floor(ph)
    if shape == "triangle":
        return 1.0 - 4.0 * np.abs(fr - 0.5)
    if shape == "saw":                      # falling
        return 1.0 - 2.0 * fr
    if shape == "ramp":                     # rising
        return 2.0 * fr - 1.0
    if shape == "square":                   # soft edges, so gating a sound does not click
        return np.tanh(np.sin(TWO_PI * fr) * 9.0)
    if shape == "random":
        return _RAND[np.floor(ph).astype(np.int64) % 1024]
    return np.sin(TWO_PI * fr)


class FilteredPoly(Instrument):
    RANGES = COMMON_RANGES
    CHOICES = COMMON_CHOICES
    STRUCTURAL = COMMON_STRUCTURAL
    VOICE_GAIN = 0.32

    def __init__(self, base: dict, preset: str, patch, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        kernels.ensure_compiled()
        self.preset = preset
        self._base = base
        self.p = p = effective(base, patch, self.RANGES, self.CHOICES)
        self._frozen = {k: p[k] for k in self.STRUCTURAL}
        self.U = U = max(1, int(p["unison"]))
        self.vb = VoiceBank(int(p["voices"]), sr, mono=bool(p["mono"]))
        V = self.vb.n
        self._rng = rng = np.random.default_rng(abs(hash(preset)) & 0xFFFF)
        self.freq = np.zeros(V, dtype=F64)
        self.glide_log = np.zeros(V, dtype=F64)        # remaining log2 pitch offset
        self.fvel = np.ones(V, dtype=F64)              # velocity scaling of the filter envelope
        self.vel01 = np.ones(V, dtype=F64)             # raw velocity 0..1
        self._t_on = np.zeros(0, dtype=F64)            # voice ages at the start of the current segment
        self.ph_sub = np.zeros(V, dtype=F64)
        self._fstate = np.zeros((V, 2, 4), dtype=F64)
        self._g_prev = np.zeros(V, dtype=F64)
        self._unison_pos = np.linspace(-1.0, 1.0, U) if U > 1 else np.zeros(1)
        self._ramp1 = np.arange(1, 4097, dtype=F64)
        self._ar = np.arange(4096, dtype=F64)
        self._noise = rng.standard_normal(sr).astype(F32) * 0.5
        self._lfo_ph = 0.0
        self._vib_ph = 0.0
        self._since_on = 1e9                           # samples since the newest note-on (delayed vibrato)
        self._cut_oct = None
        self._out = np.zeros((2, 4096), dtype=F64)
        self._set_pans()
        self._derive()

    # -- params --------------------------------------------------------------------
    def _set_pans(self) -> None:
        U = self.U
        if U > 1:   # interleaved so adjacent detunes land on opposite sides
            pos = np.linspace(-1.0, 1.0, U)
            order = np.argsort(np.abs(pos), kind="stable")
            pans = np.empty(U)
            pans[order] = np.where(np.arange(U) % 2 == 0, 1.0, -1.0) * np.abs(pos[order])
            pans *= float(self.p["spread"])
        else:
            pans = np.zeros(1)
        ang = (pans + 1.0) * math.pi / 4.0
        norm = 1.0 / math.sqrt(U)
        self.gl = np.ascontiguousarray(np.cos(ang) * math.sqrt(2.0) * norm, dtype=F64)
        self.gr = np.ascontiguousarray(np.sin(ang) * math.sqrt(2.0) * norm, dtype=F64)

    def set_params(self, patch) -> None:
        self.p = effective(self._base, patch, self.RANGES, self.CHOICES, self._frozen)
        self._set_pans()
        self._derive()

    def _derive(self) -> None:
        p = self.p
        sr = self.sr
        self.vb.set_adsr(p["attack"], p["decay"], p["sustain"], p["release"])
        self._cut_target = math.log2(55.0) + float(p["cutoff"]) * 8.3          # 55 Hz .. 17.4 kHz
        if self._cut_oct is None:
            self._cut_oct = self._cut_target
        self._q = 0.7 + float(p["resonance"]) ** 2 * 11.0
        self._mode = kernels.FILTER_MODES.get(p["filter_mode"], 0)
        self._f_att = max(8.0, p["f_att"] * sr)
        self._f_dec = max(32.0, p["f_dec"] * 0.5 * sr)
        self._det_cents = self._unison_pos * float(p["detune"]) * 38.0
        self.det = 2.0 ** (self._det_cents / 1200.0)
        self._derive_osc()

    def _derive_osc(self) -> None:
        """Hook: oscillator-specific derived values."""

    # -- notes ---------------------------------------------------------------------
    def note_on(self, pitch: int, velocity: int) -> None:
        vb = self.vb
        p = self.p
        v = vb.allocate(pitch)
        f_new = midi_to_hz(pitch)
        if p["drift"] > 0:
            f_new *= 2.0 ** (self._rng.uniform(-1.0, 1.0) * p["drift"] / 1200.0)
        was = bool(vb.active[v])
        if vb.mono and was and p["glide"] > 0 and self.freq[v] > 0:
            cur = self.freq[v] * 2.0 ** self.glide_log[v]
            self.glide_log[v] = math.log2(cur / f_new)
        else:
            self.glide_log[v] = 0.0
        self.freq[v] = f_new
        if not was:
            self._fstate[v] = 0.0
            self._g_prev[v] = 0.0
            self._voice_start(v)
        vb.trigger(v, pitch, vel_gain(velocity) * self.VOICE_GAIN)
        vf = p["vel_filter"]
        self.fvel[v] = (1.0 - vf) + vf * (velocity / 127.0)
        self.vel01[v] = velocity / 127.0
        self._since_on = 0.0

    def _voice_start(self, v: int) -> None:
        """Hook: a voice starts from silence."""

    def note_off(self, pitch: int) -> None:
        self.vb.release(pitch)

    def all_notes_off(self) -> None:
        self.vb.release_all()

    def is_silent(self) -> bool:
        return not self.vb.any_active()

    # -- rendering -----------------------------------------------------------------
    def _lfo_inc(self) -> float:
        p = self.p
        if p["lfo_sync"] > 0.0:
            return self.bps / p["lfo_sync"]               # cycles per sample, locked to the tempo
        return p["lfo_rate"] / self.sr

    def clock(self, beat: float, bps: float, playing: bool) -> None:
        super().clock(beat, bps, playing)
        sync = self.p["lfo_sync"]
        if playing and sync > 0.0:
            self._lfo_ph = beat / sync                    # phase-locked to the bar, not to the note

    def _oscillators(self, idx, f, pm, lfo, n):  # pragma: no cover - interface
        """-> (left, right) float32 arrays of shape (A, n), not yet enveloped or filtered."""
        raise NotImplementedError

    def render(self, n: int) -> np.ndarray:
        p = self.p
        vb = self.vb
        sr = self.sr
        self._cut_oct += (self._cut_target - self._cut_oct) * min(1.0, n / 1500.0)
        lfo_inc = self._lfo_inc()
        ph0 = self._lfo_ph
        ph1 = ph0 + lfo_inc * n
        idx = vb.active_idx()
        if idx.size == 0:
            self._since_on += n
            self._lfo_ph = ph1
            return np.zeros((2, n), dtype=F32)

        shape = p["lfo_shape"]
        has_lfo = lfo_inc > 0.0
        lfo = None           # per-sample LFO, only when something needs audio-rate values
        if has_lfo and (p["lfo_pitch"] > 0 or p["lfo_amp"] > 0 or p["lfo_timbre"] > 0):
            lfo = lfo_value(shape, ph0 + lfo_inc * self._ar[:n])

        t_on = self._t_on = vb.t_on[idx].astype(F64)                         # before the clocks advance
        amp = vb.envelope(idx, n) * vb.vel[idx, None]                       # (A, n) float32
        if lfo is not None and p["lfo_amp"] > 0:
            amp = amp * (1.0 - p["lfo_amp"] * (0.5 - 0.5 * lfo)).astype(F32)[None, :]

        # pitch modulation: mono glide, vibrato, LFO
        pm = None
        if p["glide"] > 0:
            g = self.glide_log[idx]
            if np.any(np.abs(g) > 1e-4):
                tau = p["glide"] * sr
                pm = 2.0 ** (g[:, None] * np.exp(-self._ar[:n] / tau)[None, :])
                self.glide_log[idx] = g * math.exp(-n / tau)
        if p["vib_cents"] > 0:
            vib_t = self._vib_ph + self._ar[:n] * (p["vib_rate"] / sr)
            depth = p["vib_cents"] / 1200.0 * min(1.0, self._since_on / (0.25 * sr))   # delayed vibrato
            vib = 2.0 ** (depth * np.sin(TWO_PI * vib_t))
            self._vib_ph = float((vib_t[-1] + p["vib_rate"] / sr) % 1.0)
            pm = vib[None, :] if pm is None else pm * vib[None, :]
        if lfo is not None and p["lfo_pitch"] > 0:
            bend = 2.0 ** (lfo * (p["lfo_pitch"] / 1200.0))
            pm = bend[None, :] if pm is None else pm * bend[None, :]

        f = self.freq[idx]
        left, right = self._oscillators(idx, f, pm, lfo, n)

        if p["sub"] > 0:
            inc_s = (f * 0.5 / sr)[:, None]
            phs = self.ph_sub[idx][:, None] + (inc_s * self._ramp1[:n] if pm is None else np.cumsum(inc_s * pm, axis=1))
            phs -= np.floor(phs)
            self.ph_sub[idx] = phs[:, -1]
            sub = (np.sin(TWO_PI * phs) * p["sub"]).astype(F32)
            left = left + sub
            right = right + sub
        if p["noise"] > 0:
            o = int(self._rng.integers(0, sr - n))
            nz = self._noise[o:o + n] * F32(p["noise"])
            left = left + nz
            right = right + nz

        # per-voice filter + envelope
        if has_lfo and p["lfo_cutoff"] > 0:
            l0 = float(lfo_value(shape, np.float64(ph0))) * p["lfo_cutoff"]
            l1 = float(lfo_value(shape, np.float64(ph1 - 1e-9))) * p["lfo_cutoff"]
        else:
            l0 = l1 = 0.0
        base_oct = self._cut_oct + p["keytrack"] * (vb.pitch[idx] - 60) / 12.0
        env_oct = p["fenv_oct"] * self.fvel[idx]
        out = self._out[:, :n]
        out[:] = 0.0
        st = self._fstate[idx]
        gp = self._g_prev[idx]
        kernels.voice_filter_mix(
            np.ascontiguousarray(left, dtype=F32), np.ascontiguousarray(right, dtype=F32),
            np.ascontiguousarray(amp, dtype=F32), t_on, self._f_att, self._f_dec, float(p["f_sus"]),
            np.ascontiguousarray(env_oct, dtype=F64), np.ascontiguousarray(base_oct, dtype=F64),
            l0, l1, self._q, self._mode, float(sr), st, gp, out,
        )
        self._fstate[idx] = st
        self._g_prev[idx] = gp
        self._since_on += n
        self._lfo_ph = ph1

        drive = p["drive"]
        if drive > 0:
            g = 1.0 + drive * 5.0
            res = np.tanh(out * g) * (p["level"] / math.tanh(g) ** 0.6 / g ** 0.35)
        else:
            res = out * p["level"]
        return res.astype(F32)
