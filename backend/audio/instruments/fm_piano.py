"""Vectorized FM synth: M1-style house piano, Rhodes/Wurli, slap & FM bass, plucks, mallets.

A patch is a few parallel "stacks": carrier <- modulator (<- optional second modulator).
Each stack has its own modulation-index envelope, which is what gives FM its
velocity-sensitive bright attack that mellows as the note rings.
"""
from __future__ import annotations

import math

import numpy as np

from backend.audio.dsp import TWO_PI, midi_to_hz
from backend.audio.instruments.base import F32, Instrument, VoiceBank, vel_gain
from backend.config import SAMPLE_RATE


def _s(ratio=1.0, level=1.0, mod=1.0, index=1.0, isus=0.3, idec=0.3, mod2=0.0, index2=0.0,
       cents=0.0, pan=0.0, sdec=0.0):
    """One FM stack. ratio/mod/mod2 are frequency ratios to the note; index decays from
    `index` to `index*isus` with time constant `idec`; `sdec` > 0 makes the whole stack a
    short transient (hammer thunk, tine ping, slap pop)."""
    return dict(ratio=ratio, level=level, mod=mod, index=index, isus=isus, idec=idec, mod2=mod2,
                index2=index2, cents=cents, pan=pan, sdec=sdec)


_BASE = dict(stacks=[_s()], trem_rate=0.0, trem_depth=0.0, autopan=0.0, drive=0.0, level=1.0, voices=12,
             vel_index=0.6, key_scale=0.5, mono=False,
             attack=0.002, decay=0.8, sustain=0.2, release=0.2, cutoff=0.75, resonance=0.2, detune=0.15)


def _p(**kw):
    d = dict(_BASE)
    d.update(kw)
    return d


PRESETS: dict[str, dict] = {
    "m1_house_piano": _p(
        stacks=[_s(1, 0.85, 1, 2.7, 0.2, 0.32, pan=-0.15),
                _s(2, 0.3, 2, 1.9, 0.1, 0.18, cents=5, pan=0.25),
                _s(1, 0.28, 7, 2.2, 0.0, 0.03, sdec=0.07)],
        attack=0.002, decay=1.3, sustain=0.08, release=0.16, vel_index=0.7),
    "rhodes": _p(
        stacks=[_s(1, 0.9, 1, 1.05, 0.25, 0.9, pan=-0.1),
                _s(1, 0.32, 14, 0.75, 0.0, 0.12, cents=3, pan=0.2, sdec=0.45)],
        autopan=0.25, trem_rate=4.6, attack=0.003, decay=2.2, sustain=0.12, release=0.22, vel_index=0.85),
    "wurli": _p(
        stacks=[_s(1, 0.9, 1, 1.9, 0.35, 0.3), _s(1, 0.2, 3, 1.2, 0.1, 0.1, cents=-4)],
        trem_rate=5.6, trem_depth=0.18, drive=0.25, attack=0.003, decay=1.4, sustain=0.18, release=0.14,
        vel_index=0.9),
    "dx_epiano": _p(
        stacks=[_s(1, 0.8, 1, 0.8, 0.3, 1.2, pan=-0.2), _s(1, 0.5, 1, 0.6, 0.3, 1.0, cents=7, pan=0.2),
                _s(1, 0.3, 14, 0.9, 0.0, 0.15, sdec=0.6)],
        attack=0.003, decay=2.6, sustain=0.1, release=0.3, vel_index=0.8),
    "clav": _p(
        stacks=[_s(1, 0.8, 3, 3.4, 0.35, 0.22), _s(2, 0.3, 1, 2.2, 0.3, 0.15, cents=4)],
        drive=0.2, attack=0.001, decay=0.6, sustain=0.2, release=0.05, vel_index=0.5),
    "slap_bass": _p(
        stacks=[_s(1, 0.95, 1, 4.6, 0.22, 0.07), _s(2, 0.42, 3.5, 2.6, 0.0, 0.03, sdec=0.05),
                _s(0.5, 0.25, 0.5, 0.4, 1.0, 1.0)],
        drive=0.3, mono=True, key_scale=0.2, attack=0.001, decay=0.4, sustain=0.4, release=0.07, vel_index=1.0),
    "fm_bass": _p(
        stacks=[_s(1, 0.9, 1, 3.3, 0.28, 0.12), _s(0.5, 0.45, 0.5, 0.6, 1.0, 1.0)],
        drive=0.2, mono=True, key_scale=0.2, attack=0.002, decay=0.35, sustain=0.6, release=0.08, vel_index=0.8),
    "finger_bass": _p(
        stacks=[_s(1, 0.95, 1, 1.5, 0.3, 0.16), _s(1, 0.2, 3, 0.9, 0.0, 0.04, sdec=0.06)],
        mono=True, key_scale=0.2, attack=0.004, decay=0.7, sustain=0.45, release=0.09, vel_index=0.7),
    "pluck_fm": _p(
        stacks=[_s(1, 0.9, 2, 3.0, 0.05, 0.1, pan=-0.15), _s(2, 0.25, 1, 1.5, 0.05, 0.08, cents=6, pan=0.2)],
        attack=0.001, decay=0.4, sustain=0.0, release=0.25, vel_index=0.6),
    "glass_bell": _p(
        stacks=[_s(1, 0.7, 3.5, 2.4, 0.15, 1.3, pan=-0.3), _s(4, 0.22, 5.5, 1.6, 0.1, 0.7, cents=5, pan=0.3)],
        attack=0.001, decay=2.4, sustain=0.0, release=1.2, vel_index=0.5, key_scale=0.8),
    "music_box": _p(
        stacks=[_s(1, 0.8, 5, 0.9, 0.1, 0.25), _s(4, 0.2, 4, 0.5, 0.0, 0.1, cents=4, pan=0.3)],
        attack=0.001, decay=0.9, sustain=0.0, release=0.5, vel_index=0.5, key_scale=0.8),
    "marimba": _p(
        stacks=[_s(1, 0.95, 4, 1.7, 0.0, 0.05), _s(1, 0.2, 9.4, 1.0, 0.0, 0.02, sdec=0.03)],
        attack=0.001, decay=0.5, sustain=0.0, release=0.3, vel_index=0.6),
    "vibes": _p(
        stacks=[_s(1, 0.85, 4, 0.9, 0.1, 0.4), _s(1, 0.2, 10, 0.5, 0.0, 0.08, sdec=0.2, cents=3)],
        trem_rate=4.8, trem_depth=0.25, autopan=0.2, attack=0.001, decay=2.8, sustain=0.0, release=0.8,
        vel_index=0.5),
    "kalimba": _p(
        stacks=[_s(1, 0.9, 5.4, 1.2, 0.0, 0.06), _s(1, 0.3, 1, 0.5, 0.3, 0.3, cents=3)],
        attack=0.001, decay=0.7, sustain=0.0, release=0.4, vel_index=0.6),
    "fm_brass": _p(
        stacks=[_s(1, 0.8, 1, 3.2, 0.75, 0.5, pan=-0.2), _s(1, 0.6, 1, 2.6, 0.75, 0.5, cents=8, pan=0.2)],
        attack=0.035, decay=0.4, sustain=0.8, release=0.15, vel_index=0.9, voices=8),
}


class FMSynth(Instrument):
    engine = "fm_piano"

    def __init__(self, preset: str = "m1_house_piano", patch=None, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        self.p = p = PRESETS.get(preset) or PRESETS["m1_house_piano"]
        self.preset = preset
        self.stacks = p["stacks"]
        S = len(self.stacks)
        self.vb = VoiceBank(int(p["voices"]), sr, mono=bool(p["mono"]))
        V = self.vb.n
        self.freq = np.zeros(V, dtype=np.float64)
        self.vel_idx = np.ones(V, dtype=F32)
        self.key_idx = np.ones(V, dtype=F32)
        self.phase = np.zeros((V, S, 3), dtype=np.float64)     # carrier, mod, mod2
        self.t = np.zeros(V, dtype=F32)                        # samples since note-on (index env)
        self.last_idx = np.zeros((V, S), dtype=F32)            # index reached at the end of the last block
        self.idx_from = np.full((V, S), -1.0, dtype=F32)       # >=0: retriggered voice glides from here
        self._retrig = max(16.0, 0.002 * sr)                   # 2 ms
        self._ramp1 = np.arange(1, 4097, dtype=np.float64)
        self._ar = np.arange(4096, dtype=F32)
        self._trem_ph = 0.0
        pans = np.array([s["pan"] for s in self.stacks])
        ang = (pans + 1.0) * math.pi / 4.0
        self._gl = np.cos(ang) * math.sqrt(2.0)
        self._gr = np.sin(ang) * math.sqrt(2.0)
        self.set_params(patch)

    def set_params(self, patch) -> None:
        p = self.p
        g = (lambda k: getattr(patch, k)) if patch is not None else (lambda k: p[k])
        self.vb.set_adsr(g("attack"), g("decay"), g("sustain"), g("release"))
        self._bright = 0.35 + 1.3 * float(g("cutoff")) / 0.75 * 0.5        # cutoff 0.75 -> 1.0
        self._detune = float(g("detune")) / 0.15                           # 0.15 -> preset cents

    def note_on(self, pitch: int, velocity: int) -> None:
        vb = self.vb
        v = vb.allocate(pitch)
        was = vb.trigger(v, pitch, vel_gain(velocity, 1.3) * 0.36)
        self.freq[v] = midi_to_hz(pitch)
        vn = velocity / 127.0
        self.vel_idx[v] = (1.0 - self.p["vel_index"]) + self.p["vel_index"] * vn * 1.25
        self.key_idx[v] = min(1.6, (261.6 / self.freq[v]) ** self.p["key_scale"])
        self.t[v] = 0.0
        if was:
            self.idx_from[v] = self.last_idx[v]       # already sounding: no jump in brightness
        else:
            self.idx_from[v] = -1.0
            self.phase[v] = 0.0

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
        trem_inc = p["trem_rate"] / sr
        if idx.size == 0:
            self._trem_ph = (self._trem_ph + trem_inc * n) % 1.0
            return np.zeros((2, n), dtype=F32)

        amp = vb.envelope(idx, n) * vb.vel[idx, None]            # (A, n)
        t = self.t[idx, None] + self._ar[:n]                     # (A, n) samples
        self.t[idx] += n
        f = self.freq[idx]
        ramp = self._ramp1[:n]
        idx_scale = (self.vel_idx[idx] * self.key_idx[idx] * self._bright)[:, None]
        left = np.zeros((idx.size, n), dtype=F32)
        right = np.zeros((idx.size, n), dtype=F32)

        for si, s in enumerate(self.stacks):
            det = 2.0 ** (s["cents"] * self._detune / 1200.0)
            base = (f * det / sr)[:, None]                        # (A, 1) cycles/sample
            st = self.phase[idx, si]                              # (A, 3)
            pc = st[:, 0:1] + base * s["ratio"] * ramp
            pm = st[:, 1:2] + base * s["mod"] * ramp
            self.phase[idx, si, 0] = pc[:, -1] % 1.0
            self.phase[idx, si, 1] = pm[:, -1] % 1.0
            ienv = (s["isus"] + (1.0 - s["isus"]) * np.exp(-t / F32(max(1.0, s["idec"] * sr)))) * (
                s["index"] * idx_scale
            )
            frm = self.idx_from[idx, si]
            retrig = frm >= 0.0
            fade = None
            if retrig.any():
                fade = np.minimum(F32(1.0), t / F32(self._retrig))
                glide = frm[:, None] + (ienv - frm[:, None]) * fade
                ienv = np.where(retrig[:, None], glide, ienv)
            self.last_idx[idx, si] = ienv[:, -1]
            if s["mod2"] > 0:
                p2 = st[:, 2:3] + base * s["mod2"] * ramp
                self.phase[idx, si, 2] = p2[:, -1] % 1.0
                m = np.sin(TWO_PI * pm + s["index2"] * np.sin(TWO_PI * p2))
            else:
                m = np.sin(TWO_PI * pm)
            c = np.sin(TWO_PI * pc + ienv * m).astype(F32)
            if s["sdec"] > 0:
                c *= np.exp(-t / F32(s["sdec"] * sr)) * F32(s["level"])
                if fade is not None:
                    c *= np.where(retrig[:, None], fade, F32(1.0))
            else:
                c *= F32(s["level"])
            left += c * F32(self._gl[si])
            right += c * F32(self._gr[si])

        out = np.empty((2, n), dtype=F32)
        np.einsum("an,an->n", left, amp, out=out[0])
        np.einsum("an,an->n", right, amp, out=out[1])

        if p["trem_rate"] > 0 and (p["trem_depth"] > 0 or p["autopan"] > 0):
            lfo = np.sin(TWO_PI * (self._trem_ph + trem_inc * self._ar[:n])).astype(F32)
            if p["trem_depth"] > 0:
                out *= 1.0 - p["trem_depth"] * (0.5 + 0.5 * lfo)
            if p["autopan"] > 0:
                out[0] *= 1.0 + p["autopan"] * lfo
                out[1] *= 1.0 - p["autopan"] * lfo
        self._trem_ph = (self._trem_ph + trem_inc * n) % 1.0

        if p["drive"] > 0:
            g = 1.0 + p["drive"] * 4.0
            out = (np.tanh(out * g) * (1.0 / g ** 0.55)).astype(F32)
        return out * F32(p["level"])
