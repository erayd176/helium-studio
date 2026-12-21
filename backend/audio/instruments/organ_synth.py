"""Additive Hammond-style drawbar organ.

The nine drawbars are baked into one band-limited wavetable per registration, so a
voice costs a single interpolated table read. On top: single-triggered harmonic
percussion, free-running tonewheel phase (the natural key click), and a scanner-style
vibrato/chorus. The Leslie itself lives in the FX rack (`rotary_leslie`) so it can spin
on any track; see backend.audio.dsp.RotarySpeaker.
"""
from __future__ import annotations

import math

import numpy as np

from backend.audio.dsp import TWO_PI, ModDelay, StereoFilter, lowpass_sos, midi_to_hz
from backend.audio.instruments.base import F32, Instrument, VoiceBank, vel_gain
from backend.config import SAMPLE_RATE

# drawbar footages 16' 5-1/3' 8' 4' 2-2/3' 2' 1-3/5' 1-1/3' 1' as harmonics of the 16' sub-octave
_DRAWBAR_HARMONICS = (1, 3, 2, 4, 6, 8, 10, 12, 16)
_TABLE = 4096

_BASE = dict(drawbars="888000000", perc=0.0, perc_harm=3, perc_decay=0.2, chorus=0.5, drive=0.15, level=1.0,
             attack=0.004, decay=0.1, sustain=1.0, release=0.035, cutoff=0.85, resonance=0.0, detune=0.5)


def _p(**kw):
    d = dict(_BASE)
    d.update(kw)
    return d


PRESETS: dict[str, dict] = {
    "hammond_b3": _p(drawbars="888000000", perc=0.55, perc_harm=3, perc_decay=0.22, chorus=0.6, drive=0.2),
    "jazz_organ": _p(drawbars="838000000", perc=0.7, perc_harm=2, perc_decay=0.3, chorus=0.5, drive=0.1),
    "gospel_organ": _p(drawbars="888888888", perc=0.0, chorus=0.7, drive=0.3, level=0.8),
    "rock_organ": _p(drawbars="888864200", perc=0.3, chorus=0.4, drive=0.75, level=0.85),
    "soul_organ": _p(drawbars="886000040", perc=0.45, perc_harm=2, chorus=0.6, drive=0.25),
    "soft_organ": _p(drawbars="008400020", perc=0.0, chorus=0.3, drive=0.0, attack=0.012, release=0.08),
    "house_organ": _p(drawbars="808000000", perc=0.9, perc_harm=2, perc_decay=0.12, chorus=0.15, drive=0.1,
                      attack=0.002, release=0.05),
    "reggae_organ": _p(drawbars="888000008", perc=0.0, chorus=0.35, drive=0.1, release=0.03),
    "church_organ": _p(drawbars="868868446", perc=0.0, chorus=0.0, drive=0.0, attack=0.05, release=0.22, level=0.7),
}


def _wavetable(drawbars: str) -> np.ndarray:
    ph = np.arange(_TABLE) / _TABLE
    tab = np.zeros(_TABLE)
    total = 0.0
    for d, h in zip(drawbars.ljust(9, "0")[:9], _DRAWBAR_HARMONICS):
        lv = int(d) if d.isdigit() else 0
        if lv <= 0:
            continue
        a = 10.0 ** ((lv - 8) * 3.0 / 20.0)        # each drawbar step is ~3 dB
        tab += a * np.sin(TWO_PI * h * ph)
        total += a
    if total > 0:
        tab /= max(1.0, total ** 0.75)
    return np.append(tab, tab[0]).astype(F32)


class OrganSynth(Instrument):
    engine = "organ"
    VOICES = 12

    def __init__(self, preset: str = "hammond_b3", patch=None, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        self.p = p = PRESETS.get(preset) or PRESETS["hammond_b3"]
        self.preset = preset
        self.table = _wavetable(p["drawbars"])
        self.vb = VoiceBank(self.VOICES, sr)
        V = self.vb.n
        self.freq = np.zeros(V, dtype=np.float64)
        self.phase = np.zeros(V, dtype=np.float64)          # phase of the 16' sub-octave cycle
        self.perc = np.zeros(V, dtype=F32)                  # percussion amplitude per voice
        self.t = np.zeros(V, dtype=F32)
        self._rng = np.random.default_rng(7)
        self._ramp1 = np.arange(1, 4097, dtype=np.float64)
        self._ar = np.arange(4096, dtype=F32)
        self._vib = ModDelay(0.004 * sr)
        self._vib_ph = 0.0
        self._tone = StereoFilter(1, channels=1)
        self.set_params(patch)

    def set_params(self, patch) -> None:
        p = self.p
        g = (lambda k: getattr(patch, k)) if patch is not None else (lambda k: p[k])
        self.vb.set_adsr(min(0.08, max(0.002, g("attack"))), 0.1, 1.0, min(0.6, max(0.02, g("release"))))
        self._tone_sos = [lowpass_sos(300.0 * 2.0 ** (float(g("cutoff")) * 6.0), 0.707, self.sr)]
        self._chorus = p["chorus"] * min(2.0, float(g("detune")) / 0.5)

    def note_on(self, pitch: int, velocity: int) -> None:
        vb = self.vb
        legato = vb.held_count() > 0
        v = vb.allocate(pitch)
        was = vb.trigger(v, pitch, 0.22 * (0.75 + 0.25 * vel_gain(velocity, 1.0)))
        self.freq[v] = midi_to_hz(pitch)
        self.t[v] = 0.0
        if not was:
            self.phase[v] = self._rng.random()        # tonewheels free-run -> natural key click
        # Hammond percussion is single-triggered: it only fires when no other key is held
        self.perc[v] = 0.0 if legato else self.p["perc"] * (0.6 + 0.4 * velocity / 127.0)

    def note_off(self, pitch: int) -> None:
        self.vb.release(pitch)

    def all_notes_off(self) -> None:
        self.vb.release_all()

    def is_silent(self) -> bool:
        return not self.vb.any_active()

    def render(self, n: int) -> np.ndarray:
        vb = self.vb
        p = self.p
        sr = self.sr
        idx = vb.active_idx()
        vib_inc = 6.9 / sr
        if idx.size == 0:
            mono = np.zeros(n, dtype=F32)
        else:
            env = vb.envelope(idx, n)
            ph = self.phase[idx][:, None] + (self.freq[idx] * 0.5 / sr)[:, None] * self._ramp1[:n]
            ph -= np.floor(ph)
            self.phase[idx] = ph[:, -1]
            x = ph * _TABLE
            i0 = x.astype(np.intp)
            frac = (x - i0).astype(F32)
            w = self.table[i0]
            w = w + frac * (self.table[i0 + 1] - w)
            perc = self.perc[idx]
            if np.any(perc > 0):
                t = self.t[idx, None] + self._ar[:n]
                pe = perc[:, None] * np.exp(-t / F32(p["perc_decay"] * 0.5 * sr))
                w = w + pe * np.sin(TWO_PI * (2 * p["perc_harm"]) * ph).astype(F32)
            self.t[idx] += n
            mono = np.einsum("an,an->n", w, env * vb.vel[idx, None]).astype(F32)

        # scanner vibrato/chorus: a pitch-wobbled copy blended with the straight signal
        if self._chorus > 0:
            vph = self._vib_ph + vib_inc * self._ar[:n].astype(np.float64)
            wet = self._vib.process(mono, 0.0016 * sr + 0.0007 * sr * np.sin(TWO_PI * vph))
            c = min(1.0, self._chorus)
            mono = mono * (1.0 - 0.5 * c) + wet * (0.5 * c)
        self._vib_ph = (self._vib_ph + vib_inc * n) % 1.0

        if idx.size == 0 and not np.any(mono):
            return np.zeros((2, n), dtype=F32)

        if p["drive"] > 0:
            g = 1.0 + p["drive"] * 6.0
            mono = np.tanh(mono * g) * (1.0 / g ** 0.6)
        mono = self._tone.process(mono[None, :], self._tone_sos)[0]
        out = np.empty((2, n), dtype=F32)
        out[0] = mono * p["level"]
        out[1] = out[0]
        return out
