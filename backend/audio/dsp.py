"""Small vectorized DSP toolbox shared by the instruments and the FX rack.

Everything here works on whole NumPy blocks; there are no per-sample Python loops.
Stereo buffers are channels-first: shape (2, n), dtype float32.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

TWO_PI = 2.0 * math.pi
F32 = np.float32


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def midi_to_hz(m) -> float:
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan, normalized so that center is (1, 1)."""
    a = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
    return math.cos(a) * math.sqrt(2.0), math.sin(a) * math.sqrt(2.0)


def polyblep(t: np.ndarray, dt) -> np.ndarray:
    """Band-limiting residual for a unit step at phase wrap (t in [0,1), dt = phase inc)."""
    x1 = t / dt
    x2 = (t - 1.0) / dt
    return np.where(
        t < dt,
        x1 + x1 - x1 * x1 - 1.0,
        np.where(t > 1.0 - dt, x2 * x2 + x2 + x2 + 1.0, 0.0),
    )


def lowpass_sos(fc: float, q: float, sr: float) -> list[float]:
    """RBJ low-pass biquad as one scipy SOS row."""
    fc = min(max(fc, 20.0), sr * 0.45)
    w0 = TWO_PI * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    a0 = 1.0 + alpha
    b1 = (1.0 - cw) / a0
    return [b1 * 0.5, b1, b1 * 0.5, 1.0, -2.0 * cw / a0, (1.0 - alpha) / a0]


def highpass_sos(fc: float, q: float, sr: float) -> list[float]:
    fc = min(max(fc, 10.0), sr * 0.45)
    w0 = TWO_PI * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    a0 = 1.0 + alpha
    b1 = (1.0 + cw) / a0
    return [b1 * 0.5, -b1, b1 * 0.5, 1.0, -2.0 * cw / a0, (1.0 - alpha) / a0]


def peak_sos(fc: float, gain_db: float, q: float, sr: float) -> list[float]:
    """RBJ peaking EQ biquad (boost or cut around fc)."""
    fc = min(max(fc, 20.0), sr * 0.45)
    a = 10.0 ** (gain_db / 40.0)
    w0 = TWO_PI * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    a0 = 1.0 + alpha / a
    return [(1.0 + alpha * a) / a0, -2.0 * cw / a0, (1.0 - alpha * a) / a0, 1.0, -2.0 * cw / a0, (1.0 - alpha / a) / a0]


def shelf_sos(fc: float, gain_db: float, sr: float, high: bool = False) -> list[float]:
    """RBJ low / high shelf biquad (slope 1)."""
    fc = min(max(fc, 20.0), sr * 0.45)
    a = 10.0 ** (gain_db / 40.0)
    w0 = TWO_PI * fc / sr
    cw = math.cos(w0)
    alpha = math.sin(w0) / 2.0 * math.sqrt(2.0)
    sq = 2.0 * math.sqrt(a) * alpha
    if high:
        b0 = a * ((a + 1) + (a - 1) * cw + sq)
        b1 = -2 * a * ((a - 1) + (a + 1) * cw)
        b2 = a * ((a + 1) + (a - 1) * cw - sq)
        a0 = (a + 1) - (a - 1) * cw + sq
        a1 = 2 * ((a - 1) - (a + 1) * cw)
        a2 = (a + 1) - (a - 1) * cw - sq
    else:
        b0 = a * ((a + 1) - (a - 1) * cw + sq)
        b1 = 2 * a * ((a - 1) - (a + 1) * cw)
        b2 = a * ((a + 1) - (a - 1) * cw - sq)
        a0 = (a + 1) + (a - 1) * cw + sq
        a1 = -2 * ((a - 1) + (a + 1) * cw)
        a2 = (a + 1) + (a - 1) * cw - sq
    return [b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]


class StereoFilter:
    """Biquad cascade over a (channels, n) buffer whose state survives between blocks."""

    def __init__(self, n_sections: int, channels: int = 2):
        self.zi = np.zeros((n_sections, channels, 2), dtype=np.float64)

    def process(self, x: np.ndarray, sos) -> np.ndarray:
        y, self.zi = signal.sosfilt(np.asarray(sos, dtype=np.float64), x, axis=-1, zi=self.zi)
        return y

    def reset(self) -> None:
        self.zi[:] = 0.0


class ModDelay:
    """Feed-forward fractional delay line read with a per-sample modulated delay."""

    def __init__(self, max_delay_samples: float):
        self.h = int(max_delay_samples) + 8
        self.hist = np.zeros(self.h, dtype=F32)

    def process(self, x: np.ndarray, delay: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        buf = np.concatenate((self.hist, x.astype(F32, copy=False)))
        pos = (self.h + np.arange(n, dtype=np.float64)) - np.clip(delay, 1.0, self.h - 2.0)
        i0 = pos.astype(np.intp)
        frac = (pos - i0).astype(F32)
        y = buf[i0] * (1.0 - frac) + buf[i0 + 1] * frac
        self.hist = buf[-self.h:]
        return y


class RotarySpeaker:
    """Leslie-style rotary cabinet: 800 Hz crossover, horn + drum rotors, each with
    Doppler (modulated delay) and amplitude modulation, and realistic spin-up/down inertia."""

    SLOW = (0.80, 0.68)   # horn, drum (Hz) -- "chorale"
    FAST = (6.80, 5.85)   # "tremolo"

    def __init__(self, sr: int):
        self.sr = sr
        self._lp = signal.butter(2, 800.0, "low", fs=sr, output="sos")
        self._hp = signal.butter(2, 800.0, "high", fs=sr, output="sos")
        self._zlp = np.zeros((self._lp.shape[0], 2))
        self._zhp = np.zeros((self._hp.shape[0], 2))
        self.fast = False
        self.horn_hz, self.drum_hz = self.SLOW
        self.horn_ph = 0.0
        self.drum_ph = 1.3
        self.horn_depth = 0.00040 * sr     # +-0.40 ms of path change
        self.drum_depth = 0.00016 * sr
        base = 0.0012 * sr
        self._base = base
        self._dl = [ModDelay(base * 2 + 64) for _ in range(4)]

    def set_fast(self, fast: bool) -> None:
        self.fast = bool(fast)

    def _advance(self, cur: float, target: float, tau_up: float, tau_down: float, n: int):
        tau = tau_up if target > cur else tau_down
        new = cur + (target - cur) * (1.0 - math.exp(-(n / self.sr) / tau))
        return new

    def process(self, x: np.ndarray) -> np.ndarray:
        n = x.shape[1]
        mono = (x[0] + x[1]) * 0.5
        mono = np.tanh(mono * 1.3) * (1.0 / 1.3)          # gentle tube-amp rounding
        lo, self._zlp = signal.sosfilt(self._lp, mono, zi=self._zlp)
        hi, self._zhp = signal.sosfilt(self._hp, mono, zi=self._zhp)

        th, td = self.FAST if self.fast else self.SLOW
        new_h = self._advance(self.horn_hz, th, 0.9, 1.4, n)
        new_d = self._advance(self.drum_hz, td, 3.6, 4.6, n)
        t = np.arange(1, n + 1, dtype=np.float64) / self.sr
        dur = n / self.sr
        ph_h = self.horn_ph + TWO_PI * (self.horn_hz * t + 0.5 * (new_h - self.horn_hz) / dur * t * t)
        ph_d = self.drum_ph + TWO_PI * (self.drum_hz * t + 0.5 * (new_d - self.drum_hz) / dur * t * t)
        self.horn_ph = float(ph_h[-1] % TWO_PI)
        self.drum_ph = float(ph_d[-1] % TWO_PI)
        self.horn_hz, self.drum_hz = new_h, new_d

        base = self._base
        hl = self._dl[0].process(hi, base + self.horn_depth * np.sin(ph_h)) * (1.0 + 0.45 * np.cos(ph_h))
        hr = self._dl[1].process(hi, base + self.horn_depth * np.sin(ph_h + 2.3)) * (1.0 + 0.45 * np.cos(ph_h + 2.3))
        dl = self._dl[2].process(lo, base + self.drum_depth * np.sin(ph_d)) * (1.0 + 0.28 * np.cos(ph_d))
        dr = self._dl[3].process(lo, base + self.drum_depth * np.sin(ph_d + 1.9)) * (1.0 + 0.28 * np.cos(ph_d + 1.9))
        out = np.empty((2, n), dtype=F32)
        out[0] = hl + dl
        out[1] = hr + dr
        return out


def cosine_fade(n: int) -> np.ndarray:
    """Rising half-cosine window of n samples (0 -> 1)."""
    if n <= 0:
        return np.zeros(0, dtype=F32)
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n))).astype(F32)


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0
