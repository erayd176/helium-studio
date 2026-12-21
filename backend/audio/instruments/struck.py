"""Struck instruments by modal synthesis: pianos, mallets, bells, metal and glass.

Anything you hit rings as a set of partials, each with its own pitch, loudness and decay.
Here every partial is a tiny decaying resonator, and a strike is one impulse into the bank.

  * model "piano": stiff strings. Partials are stretched (inharmonicity grows up the keyboard),
    upper partials die faster, two or three slightly detuned strings per key give the slow
    beating and the long aftersound, a harder hit is brighter, and a felt thump sits under it.
  * model "partials": bars, tines, tubes, bowls and bells, each described by its own list of
    partial ratios (a marimba bar is tuned 1 : 4 : 10, a tubular bell is not harmonic at all).

Hitting a key that is still ringing adds energy to the same resonators, exactly as on the
real instrument, so repeated notes never sound like a sample being restarted.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from backend.audio import kernels
from backend.audio.dsp import highpass_sos, midi_to_hz, peak_sos, shelf_sos
from backend.audio.instruments.base import F32, Instrument
from backend.audio.instruments.common import effective, spec
from backend.config import SAMPLE_RATE

F64 = np.float64
P_MAX = 72

_BASE = dict(
    model="piano", voices=14,
    inharm=1.0, strings=2, strike=0.125, tilt=0.8, hi_damp=0.5, hammer_noise=0.25, noise_tone=0.3,
    ratios=(), beat=0.0, free=False, vel_bright=0.6, tremolo=0.0, tremolo_rate=5.2, spread=0.6, level=1.0,
    body=(),
    attack=0.001, decay=0.6, sustain=0.0, release=0.25, cutoff=0.6, resonance=0.0, detune=0.12,
)
RANGES = dict(
    voices=(2, 20), inharm=(0.0, 30.0), strings=(1, 2), strike=(0.03, 0.5), tilt=(0.0, 2.0), hi_damp=(0.0, 3.0),
    hammer_noise=(0.0, 1.5), noise_tone=(0.0, 1.0), beat=(0.0, 40.0), vel_bright=(0.0, 1.0), tremolo=(0.0, 1.0),
    tremolo_rate=(0.5, 12.0), spread=(0.0, 1.0), level=(0.05, 3.0),
)
CHOICES = dict(model=("piano", "partials"))
STRUCTURAL = ("voices", "model")

SPECS = [
    spec("hammer_noise", "Hammer / mallet noise", 0.0, 1.5, hint="the thump or click of the strike"),
    spec("vel_bright", "Touch sensitivity", 0.0, 1.0, hint="how much brighter hard notes get"),
    spec("hi_damp", "High damping", 0.0, 3.0, hint="how fast the shine fades after the strike"),
    spec("inharm", "String stiffness", 0.0, 8.0, hint="pianos only: higher = more metallic and bell-like"),
    spec("strike", "Strike position", 0.03, 0.5, hint="pianos only: changes which overtones speak"),
    spec("beat", "Shimmer (cents)", 0.0, 25.0, hint="mallets and bells: slow beating between partials"),
    spec("tremolo", "Motor tremolo", 0.0, 1.0, hint="the vibraphone wobble"),
    spec("tremolo_rate", "Tremolo speed (Hz)", 0.5, 12.0),
    spec("free", "Let it ring (no dampers)", kind="bool"),
    spec("spread", "Stereo width", 0.0, 1.0),
]
KNOBS = dict(attack="Strike softness", decay="Ring time", release="Damper time", cutoff="Hardness / brightness",
             detune="String detune")

PRESETS: dict[str, dict] = {}
META: dict[str, tuple[str, str]] = {}


def _add(name: str, cat: str, tags: str, **kw) -> None:
    d = dict(_BASE)
    d.update(kw)
    PRESETS[name] = d
    META[name] = (cat, tags)


_GRAND_BODY = (("hp", 28, 0, 0.7), ("peak", 190, 1.5, 1.2), ("peak", 2800, 1.5, 1.0))
_UPRIGHT_BODY = (("hp", 45, 0, 0.7), ("peak", 330, 3.5, 1.4), ("peak", 1200, 2.0, 1.2), ("hs", 6000, -4.0, 0))

# ---- pianos
_add("grand_piano", "Keys", "piano grand acoustic concert classical", body=_GRAND_BODY, decay=0.6, cutoff=0.65,
     detune=0.12, hammer_noise=0.22, release=0.22)
_add("bright_piano", "Keys", "piano bright pop rock cutting", body=_GRAND_BODY, decay=0.55, cutoff=0.85, tilt=0.65,
     detune=0.14, hammer_noise=0.3, release=0.2)
_add("upright_piano", "Keys", "piano upright honest warm living-room", body=_UPRIGHT_BODY, inharm=1.9, decay=0.42,
     cutoff=0.52, detune=0.32, hammer_noise=0.45, hi_damp=0.7, spread=0.35, release=0.2)
_add("felt_piano", "Keys", "piano felt soft intimate cinematic neo-classical", body=_UPRIGHT_BODY, inharm=1.4,
     attack=0.004, decay=0.45, cutoff=0.22, tilt=1.1, detune=0.22, hammer_noise=0.85, noise_tone=0.1, hi_damp=1.0,
     vel_bright=0.35, spread=0.5, release=0.45, level=1.5)
_add("honky_tonk", "Keys", "piano saloon detuned ragtime western", body=_UPRIGHT_BODY, inharm=1.7, decay=0.45,
     cutoff=0.7, detune=1.0, hammer_noise=0.4, spread=0.4, release=0.2)
_add("tack_piano", "Keys", "piano tack metallic bright harpsichord-like", body=_UPRIGHT_BODY, inharm=1.5, decay=0.4,
     cutoff=1.0, tilt=0.45, detune=0.3, hammer_noise=0.7, noise_tone=0.9, hi_damp=0.35, release=0.18, level=0.8)
_add("electric_grand", "Keys", "piano electric grand cp70 80s", inharm=0.6, decay=0.5, cutoff=0.78, tilt=0.7,
     detune=0.2, hammer_noise=0.12, hi_damp=0.3, strike=0.09, release=0.2)
_add("dream_piano", "Keys", "piano dreamy soft wide ambient", body=_GRAND_BODY, attack=0.02, decay=0.9, cutoff=0.38,
     tilt=1.0, detune=0.35, hammer_noise=0.1, hi_damp=0.8, spread=1.0, release=1.4, level=1.4)
_add("prepared_piano", "Textures & FX", "piano prepared strange metallic percussive", inharm=16.0, decay=0.22,
     cutoff=0.75, detune=0.7, hammer_noise=0.8, noise_tone=0.7, hi_damp=0.2, release=0.15)

# ---- mallets and bells: ratios = (frequency ratio, level, ring length relative to the fundamental)
_add("concert_marimba", "Bells & Mallets", "marimba wooden warm mallet", model="partials",
     ratios=((1.0, 1.0, 1.0), (4.0, 0.3, 0.22), (9.9, 0.12, 0.1), (17.0, 0.04, 0.05)),
     decay=0.13, cutoff=0.5, hammer_noise=0.35, noise_tone=0.35, free=True, release=0.3, level=1.5)
_add("vibraphone", "Bells & Mallets", "vibraphone vibes jazz metal mallet", model="partials",
     ratios=((1.0, 1.0, 1.0), (4.0, 0.28, 0.4), (10.0, 0.1, 0.14), (18.6, 0.03, 0.06)),
     decay=0.75, cutoff=0.5, hammer_noise=0.15, tremolo=0.45, tremolo_rate=5.2, release=0.35, level=1.4)
_add("xylophone", "Bells & Mallets", "xylophone bright wooden short", model="partials",
     ratios=((1.0, 1.0, 1.0), (3.0, 0.5, 0.4), (6.2, 0.25, 0.2), (10.3, 0.12, 0.1), (15.2, 0.05, 0.06)),
     decay=0.07, cutoff=0.8, hammer_noise=0.5, noise_tone=0.7, free=True, level=1.4)
_add("glockenspiel", "Bells & Mallets", "glockenspiel bells bright sparkle", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.756, 0.45, 0.6), (5.404, 0.3, 0.35), (8.933, 0.15, 0.2), (13.34, 0.07, 0.12)),
     decay=0.5, cutoff=0.75, hammer_noise=0.3, noise_tone=0.9, free=True, level=1.2)
_add("celesta", "Bells & Mallets", "celesta sugar-plum soft bell keys", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.0, 0.22, 0.5), (4.0, 0.2, 0.3), (5.4, 0.08, 0.2), (9.2, 0.03, 0.1)),
     decay=0.3, cutoff=0.5, hammer_noise=0.2, noise_tone=0.4, release=0.3, level=1.5)
_add("tubular_bells", "Bells & Mallets", "tubular bells chimes orchestral", model="partials",
     ratios=((0.617, 0.25, 1.2), (1.21, 0.55, 1.0), (2.0, 1.0, 0.9), (2.99, 0.9, 0.7), (4.17, 0.65, 0.5),
             (5.56, 0.4, 0.38), (7.14, 0.22, 0.28), (8.9, 0.1, 0.2)),
     decay=1.1, cutoff=0.7, hammer_noise=0.2, noise_tone=0.6, free=True, beat=1.5, level=0.9)
_add("church_bell", "Bells & Mallets", "church bell big deep tolling", model="partials",
     ratios=((0.5, 0.55, 1.4), (1.0, 0.8, 1.0), (1.2, 0.6, 0.85), (1.5, 0.35, 0.7), (2.0, 1.0, 0.6), (2.5, 0.3, 0.45),
             (3.0, 0.4, 0.38), (4.0, 0.28, 0.28), (5.33, 0.15, 0.2), (6.67, 0.1, 0.15)),
     decay=1.6, cutoff=0.7, hammer_noise=0.3, noise_tone=0.5, free=True, beat=3.0, level=0.8)
_add("thumb_piano", "Bells & Mallets", "kalimba mbira thumb piano african", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.0, 0.08, 0.5), (5.9, 0.22, 0.14), (12.3, 0.07, 0.06)),
     decay=0.2, cutoff=0.6, hammer_noise=0.5, noise_tone=0.55, free=True, level=1.6)
_add("steel_drum", "World", "steel pan caribbean calypso", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.0, 0.7, 0.8), (3.0, 0.35, 0.5), (4.0, 0.25, 0.4), (5.02, 0.1, 0.3), (6.0, 0.07, 0.25)),
     decay=0.16, cutoff=0.8, hammer_noise=0.25, noise_tone=0.5, free=True, beat=4.0, vel_bright=0.9, level=1.2)
_add("handpan", "World", "handpan hang meditative warm", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.0, 0.55, 0.85), (3.0, 0.38, 0.7), (4.02, 0.07, 0.4), (5.3, 0.04, 0.3)),
     decay=0.35, cutoff=0.5, hammer_noise=0.3, noise_tone=0.2, free=True, beat=1.2, level=1.5)
_add("gamelan", "World", "gamelan bali java shimmering metal", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.76, 0.42, 0.6), (4.72, 0.3, 0.45), (5.4, 0.2, 0.3), (7.9, 0.1, 0.2)),
     decay=0.6, cutoff=0.7, hammer_noise=0.25, noise_tone=0.6, free=True, beat=9.0, level=1.2)
_add("singing_bowl", "Textures & FX", "singing bowl tibetan meditation long", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.71, 0.6, 0.7), (5.15, 0.35, 0.45), (8.4, 0.15, 0.3)),
     attack=0.03, decay=1.8, cutoff=0.5, hammer_noise=0.05, free=True, beat=5.0, level=1.3)
_add("glass_harp", "Textures & FX", "glass harmonica swell ethereal", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.32, 0.25, 0.5), (4.25, 0.12, 0.3), (6.63, 0.05, 0.2)),
     attack=0.18, decay=1.0, cutoff=0.45, hammer_noise=0.0, free=True, beat=2.5, level=1.6)
_add("tongue_drum", "World", "tongue drum tank soft round", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.0, 0.3, 0.5), (3.0, 0.1, 0.3), (5.3, 0.05, 0.2)),
     decay=0.45, cutoff=0.4, hammer_noise=0.25, noise_tone=0.15, free=True, level=1.7)
_add("log_drum", "Percussion", "log drum wood block pitched percussion", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.6, 0.3, 0.3), (4.5, 0.2, 0.15), (7.1, 0.08, 0.1)),
     decay=0.035, cutoff=0.6, hammer_noise=0.6, noise_tone=0.4, free=True, level=1.8)
_add("timpani", "Percussion", "timpani kettle drum orchestral", model="partials",
     ratios=((1.0, 1.0, 1.0), (1.5, 0.7, 0.8), (1.98, 0.5, 0.6), (2.44, 0.3, 0.5), (2.9, 0.2, 0.4), (3.4, 0.1, 0.3)),
     decay=0.3, cutoff=0.5, hammer_noise=0.9, noise_tone=0.0, free=True, level=1.5)
_add("toy_piano", "Keys", "toy piano childlike plinky", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.9, 0.5, 0.4), (5.8, 0.35, 0.25), (9.6, 0.2, 0.15), (13.7, 0.1, 0.1)),
     decay=0.16, cutoff=0.8, hammer_noise=0.7, noise_tone=0.8, free=True, level=1.2)
_add("crotales", "Bells & Mallets", "crotales antique cymbals high pure", model="partials",
     ratios=((1.0, 1.0, 1.0), (2.0, 0.12, 0.5), (3.01, 0.3, 0.6), (5.2, 0.12, 0.3), (7.9, 0.05, 0.2)),
     decay=1.0, cutoff=0.7, hammer_noise=0.2, noise_tone=1.0, free=True, level=1.2)


class StruckModal(Instrument):
    engine = "struck"

    def __init__(self, preset: str = "grand_piano", patch=None, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        kernels.ensure_compiled()
        self.preset = preset
        self._base = PRESETS.get(preset) or PRESETS["grand_piano"]
        self.p = p = effective(self._base, patch, RANGES, CHOICES)
        self._frozen = {k: p[k] for k in STRUCTURAL}
        self.V = V = int(p["voices"])
        z = lambda: np.zeros((V, P_MAX), dtype=F64)
        self.c1, self.r2, self.s1, self.s2, self.pgl, self.pgr, self.imp = z(), z(), z(), z(), z(), z(), z()
        self.count = np.zeros(V, dtype=np.int64)
        self.active = np.zeros(V, dtype=np.bool_)
        self.vgain = np.zeros(V, dtype=F64)
        self.vtarget = np.ones(V, dtype=F64)
        self.vstep = np.ones(V, dtype=F64)
        self.vdecay = np.ones(V, dtype=F64)
        self.energy = np.zeros(V, dtype=F64)
        self.pitch = np.full(V, -1, dtype=np.int64)
        self.held = np.zeros(V, dtype=np.bool_)
        self.age = np.zeros(V, dtype=np.int64)
        self._rows: dict[int, tuple] = {}
        self._shots: list[list] = []
        self._trem_ph = 0.0
        self._out = np.zeros((2, 4096), dtype=F64)
        self._body_zi = None
        rng = np.random.default_rng(abs(hash(preset)) & 0xFFFF)
        self._rng = rng
        # strike noises: a dull thump, a mid knock and a bright click, mixed by `noise_tone`
        t = np.arange(int(0.06 * sr)) / sr
        nz = rng.standard_normal(t.size)
        but = lambda lo, hi: signal.sosfilt(signal.butter(2, [lo, hi], "band", fs=sr, output="sos"), nz)
        self._thump = (but(60, 320) * np.exp(-t / 0.014)).astype(F32)
        self._knock = (but(300, 1800) * np.exp(-t / 0.006)).astype(F32)
        self._click = (but(2200, 9000) * np.exp(-t / 0.0022)).astype(F32)
        for a in (self._thump, self._knock, self._click):
            a *= F32(1.0 / (np.abs(a).max() + 1e-9))
        self._derive()

    # -- params --------------------------------------------------------------------
    def set_params(self, patch) -> None:
        self.p = effective(self._base, patch, RANGES, CHOICES, self._frozen)
        self._derive()

    def _derive(self) -> None:
        p = self.p
        sr = self.sr
        self._rows.clear()
        rows = []
        for kind, f, g, q in p["body"] or ():
            if kind == "hp":
                rows.append(highpass_sos(f, q, sr))
            elif kind == "hs":
                rows.append(shelf_sos(f, g, sr, high=True))
            else:
                rows.append(peak_sos(f, g, q, sr))
        self._body_sos = np.asarray(rows, dtype=F64) if rows else None
        if self._body_sos is not None and (self._body_zi is None or self._body_zi.shape[0] != len(rows)):
            self._body_zi = np.zeros((len(rows), 2, 2))
        self._step = 1.0 / max(8.0, p["attack"] * sr)
        self._rel = math.exp(-1.0 / max(64.0, p["release"] * 0.45 * sr))

    def _row(self, pitch: int) -> tuple:
        """Everything about a key that does not depend on how hard it is hit."""
        hit = self._rows.get(pitch)
        if hit is not None:
            return hit
        p = self.p
        sr = self.sr
        f0 = midi_to_hz(pitch)
        top = 0.42 * sr
        if p["model"] == "piano":
            b = 7e-5 * (2.0 ** ((pitch - 36) / 8.5) if pitch >= 36 else 2.0 ** ((36 - pitch) / 14.0))
            b = min(0.03, b * p["inharm"])
            k = np.arange(1, 65, dtype=F64)
            f = f0 * k * np.sqrt(1.0 + b * k * k)
            keep = f < top
            k, f = k[keep], f[keep]
            t60 = 40.0 * p["decay"] * 2.0 ** (-(pitch - 21) / 22.0)
            t60k = t60 / (1.0 + p["hi_damp"] * 0.22 * (k - 1.0) ** 1.4)
            comb = np.abs(np.sin(math.pi * k * p["strike"])) + 0.06          # where the hammer hits
            gain = comb / k ** p["tilt"]
            double = p["strings"] >= 2 and pitch >= 40                       # the low keys have one string each
            nd = min(len(k), 12) if double else 0
            if nd:
                cents = (0.25 + 14.0 * p["detune"] ** 1.6) * (1.0 + 0.3 * math.sin(pitch * 1.7))
                r = 2.0 ** (cents / 1200.0)
                # the second string: a little sharp, quieter, and it rings on after the first has gone
                f = np.concatenate((f, f[:nd] * r))
                gain = np.concatenate((gain, gain[:nd] * 0.6))
                t60k = np.concatenate((t60k * np.where(np.arange(len(k)) < nd, 0.7, 1.0), t60k[:nd] * 1.7))
                k = np.concatenate((k, k[:nd]))
        else:
            ratios = p["ratios"] or ((1.0, 1.0, 1.0),)
            rr = np.array([r[0] for r in ratios], dtype=F64)
            gg = np.array([r[1] for r in ratios], dtype=F64)
            dd = np.array([r[2] for r in ratios], dtype=F64)
            t60 = 9.0 * p["decay"] * 2.0 ** (-(pitch - 60) / 30.0)
            f = f0 * rr
            t60k = t60 * dd / (1.0 + p["hi_damp"] * 0.15 * np.maximum(rr - 1.0, 0.0))
            gain = gg
            k = rr
            if p["beat"] > 0:                                               # doubled partials -> shimmer
                r = 2.0 ** (p["beat"] * (1.0 + 0.2 * math.sin(pitch * 2.3)) / 1200.0)
                f = np.concatenate((f, f * r))
                gain = np.concatenate((gain * 0.62, gain * 0.5))
                t60k = np.concatenate((t60k, t60k * 0.9))
                k = np.concatenate((k, k))
            keep = f < top
            f, t60k, gain, k = f[keep], t60k[keep], gain[keep], k[keep]
        n = min(P_MAX, len(f))
        f, t60k, gain, k = f[:n], np.maximum(t60k[:n], 0.02), gain[:n], k[:n]
        w = 2.0 * math.pi * f / sr
        r = np.exp(-6.908 / (t60k * sr))
        # low keys left, high keys right, each partial nudged a little for width
        centre = p["spread"] * max(-1.0, min(1.0, (pitch - 62) / 34.0)) * 0.7
        pan = np.clip(centre + p["spread"] * 0.22 * np.sin(np.arange(n) * 2.4 + pitch), -1.0, 1.0)
        ang = (pan + 1.0) * math.pi / 4.0
        row = (n, 2.0 * r * np.cos(w), r * r, np.cos(ang) * math.sqrt(2.0), np.sin(ang) * math.sqrt(2.0),
               gain * np.sin(w), k, f0)
        self._rows[pitch] = row
        return row

    # -- notes ---------------------------------------------------------------------
    def _alloc(self, pitch: int) -> int:
        same = np.nonzero(self.active & (self.pitch == pitch))[0]
        if same.size:
            return int(same[0])
        free = np.nonzero(~self.active)[0]
        if free.size:
            return int(free[0])
        rel = np.nonzero(~self.held)[0]
        pool = rel if rel.size else np.arange(self.V)
        return int(pool[np.argmin(self.energy[pool])])                      # steal the quietest

    def note_on(self, pitch: int, velocity: int) -> None:
        p = self.p
        pitch = int(min(120, max(12, pitch)))
        v = self._alloc(pitch)
        n, c1, r2, gl, gr, g_sin, k, f0 = self._row(pitch)
        again = bool(self.active[v]) and self.pitch[v] == pitch
        if not again:
            self.s1[v] = 0.0
            self.s2[v] = 0.0
            self.imp[v] = 0.0
            self.vgain[v] = 0.0
        self.c1[v, :n], self.r2[v, :n], self.pgl[v, :n], self.pgr[v, :n] = c1, r2, gl, gr
        self.count[v] = n
        vel = max(1, min(127, velocity)) / 127.0
        hard = min(1.0, max(0.0, p["cutoff"] * (1.0 - p["vel_bright"] * (1.0 - vel ** 0.7))))
        if p["model"] == "piano":
            kc = (1.2 + 34.0 * hard ** 2.6) * 2.0 ** ((60 - pitch) / 20.0)   # the hammer's spectral corner
            tone = np.exp(-(k - 1.0) / max(0.6, kc))
        else:
            tone = np.exp(-np.maximum(k - 1.0, 0.0) * (1.0 - hard) * 0.45)
        amp = vel ** 1.5 * 0.2
        self.imp[v, :n] += g_sin * tone * amp
        self.pitch[v] = pitch
        self.held[v] = True
        self.active[v] = True
        self.age[v] = 0
        self.vstep[v] = self._step
        self.vdecay[v] = 1.0
        hn = p["hammer_noise"]
        if hn > 0:
            tone_mix = p["noise_tone"]
            lowness = max(0.0, min(1.0, (84 - pitch) / 60.0))
            shot = (self._thump * F32((1.0 - tone_mix) * (0.4 + 0.6 * lowness)) + self._knock * F32(0.5)
                    + self._click * F32(tone_mix * (0.3 + 0.7 * hard)))
            g = F32(hn * amp * 0.5 * (0.5 + 0.5 * vel))
            pan = float(gl[0]), float(gr[0])
            self._shots.append([shot, 0, g * F32(pan[0]), g * F32(pan[1])])
            if len(self._shots) > 24:
                self._shots.pop(0)

    def note_off(self, pitch: int) -> None:
        m = self.active & self.held & (self.pitch == pitch)
        if not m.any():
            return
        self.held[m] = False
        p = self.p
        # dampers: none on free-ringing instruments, none on a piano's top octave and a half
        if p["free"] or (p["model"] == "piano" and pitch > 89):
            return
        self.vdecay[m] = self._rel

    def all_notes_off(self) -> None:
        self.held[:] = False
        self.vdecay[self.active] = min(self._rel, math.exp(-1.0 / (0.25 * self.sr)))

    def is_silent(self) -> bool:
        return not self.active.any() and not self._shots

    # -- rendering -----------------------------------------------------------------
    def render(self, n: int) -> np.ndarray:
        if not self.active.any() and not self._shots:
            return np.zeros((2, n), dtype=F32)
        p = self.p
        out = self._out[:, :n]
        out[:] = 0.0
        if self.active.any():
            kernels.modal_render(self.c1, self.r2, self.s1, self.s2, self.pgl, self.pgr, self.imp, self.count,
                                 self.active, self.vgain, self.vtarget, self.vstep, self.vdecay, out, self.energy)
            self.age[self.active] += n
            dead = self.active & (self.energy < 2e-10) & (self.age > int(p["attack"] * self.sr) + 1024)
            if dead.any():
                self.active[dead] = False
                self.held[dead] = False
                self.pitch[dead] = -1
        if self._shots:
            keep = []
            for sh in self._shots:
                snd, pos, gl, gr = sh
                m = min(n, snd.shape[0] - pos)
                if m > 0:
                    out[0, :m] += snd[pos:pos + m] * gl
                    out[1, :m] += snd[pos:pos + m] * gr
                sh[1] = pos + m
                if sh[1] < snd.shape[0]:
                    keep.append(sh)
            self._shots = keep
        x = out
        if self._body_sos is not None:
            x, self._body_zi = signal.sosfilt(self._body_sos, x, axis=1, zi=self._body_zi)
        trem = p["tremolo"]
        if trem > 0:
            inc = p["tremolo_rate"] / self.sr
            ph = self._trem_ph + inc * np.arange(n)
            self._trem_ph = float((ph[-1] + inc) % 1.0)
            lfo = np.sin(2.0 * math.pi * ph)
            x = np.stack((x[0] * (1.0 - trem * 0.5 * (1.0 + lfo)), x[1] * (1.0 - trem * 0.5 * (1.0 - lfo))))
        return (x * p["level"]).astype(F32)
