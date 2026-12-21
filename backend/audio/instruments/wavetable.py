"""Morphing wavetable synth: the part of the sound library that does not sound "analog".

A wavetable is a row of single-cycle waveforms ("frames"); the oscillator reads one cycle and
slides between frames while the note plays, so the timbre itself moves: vowels opening,
harmonics climbing, FM getting brighter, a string losing its shine. The position can follow an
envelope, the LFO, velocity, the keyboard and a slow free-running scan.

All tables are computed here from spectra (no samples on disk). Each frame is stored
band-limited once per octave, and a voice reads the octave that fits its pitch, so nothing
aliases, however bright the table.
"""
from __future__ import annotations

import math
import threading

import numpy as np

from backend.audio import kernels
from backend.audio.instruments.base import F32
from backend.audio.instruments.common import spec
from backend.audio.instruments.subtractive import (
    COMMON, COMMON_CHOICES, COMMON_RANGES, FILTER_SPECS, LFO_SPECS, VOICE_SPECS, F64, FilteredPoly,
)
from backend.config import SAMPLE_RATE

T = 2048                    # samples per cycle
H = T // 2                  # harmonics in the full-band octave
N_MIP = 10                  # octave m keeps H >> m harmonics
N_FRAMES = 16
_X = np.arange(T) / T * 2.0 * math.pi


# ------------------------------------------------------------------ table construction
def _interp_frames(anchors: np.ndarray, frames: int = N_FRAMES) -> np.ndarray:
    """Stretch a few anchor rows to `frames` rows by linear interpolation."""
    a = np.asarray(anchors)
    if a.shape[0] == frames:
        return a
    x = np.linspace(0.0, a.shape[0] - 1.0, frames)
    i = np.minimum(x.astype(int), a.shape[0] - 2)
    fr = (x - i)[:, None]
    return a[i] * (1.0 - fr) + a[i + 1] * fr


def _from_harmonics(amps: np.ndarray, phases: np.ndarray | None = None) -> np.ndarray:
    """(F, <=H) harmonic amplitudes (sine phase unless given) -> (F, H+1) complex spectrum."""
    amps = np.atleast_2d(np.asarray(amps, dtype=F64))
    spec_ = np.zeros((amps.shape[0], H + 1), dtype=np.complex128)
    k = min(H, amps.shape[1])
    ph = -0.5 * math.pi if phases is None else np.atleast_2d(phases)[:, :k] - 0.5 * math.pi
    spec_[:, 1:k + 1] = amps[:, :k] * np.exp(1j * ph)
    return spec_


def _from_time(frames: np.ndarray) -> np.ndarray:
    f = np.atleast_2d(np.asarray(frames, dtype=F64))
    f = f - f.mean(axis=1, keepdims=True)
    return np.fft.rfft(f, axis=1) / (T / 2.0)


def _finish(spectrum: np.ndarray) -> np.ndarray:
    """(F, H+1) spectrum -> (F, N_MIP, T+1) float32, every frame at the same loudness."""
    spectrum = np.array(spectrum, dtype=np.complex128)
    spectrum[:, 0] = 0.0
    F = spectrum.shape[0]
    out = np.zeros((F, N_MIP, T + 1), dtype=F32)
    full = np.fft.irfft(spectrum * (T / 2.0), n=T, axis=1)
    rms = np.sqrt((full ** 2).mean(axis=1)) + 1e-12
    peak = np.abs(full).max(axis=1) + 1e-12
    scale = np.minimum(0.42 / rms, 1.0 / peak)          # equal power, but never above full scale
    for m in range(N_MIP):
        s = spectrum.copy()
        s[:, (H >> m) + 1:] = 0.0
        w = np.fft.irfft(s * (T / 2.0), n=T, axis=1) * scale[:, None]
        out[:, m, :T] = w
        out[:, m, T] = w[:, 0]
    return out


_K = np.arange(1, H + 1, dtype=F64)


def _saw():
    return 1.0 / _K


def _square():
    a = 1.0 / _K
    a[1::2] = 0.0
    return a


def _tri():
    a = 1.0 / _K ** 2
    a[1::2] = 0.0
    a[2::4] *= -1.0
    return a


def _sine():
    a = np.zeros(H)
    a[0] = 1.0
    return a


def _formant_env(centres, widths, gains, f0=110.0):
    f = _K * f0
    env = np.zeros(H)
    for c, w, g in zip(centres, widths, gains):
        env += g / (1.0 + ((f - c) / w) ** 2)
    return env


_VOWELS = {
    "a": ((800, 1150, 2900, 3900), (80, 90, 120, 130), (1.0, 0.5, 0.25, 0.1)),
    "e": ((400, 1700, 2600, 3300), (60, 80, 100, 120), (1.0, 0.35, 0.25, 0.1)),
    "i": ((270, 2300, 3000, 3600), (50, 90, 100, 120), (1.0, 0.25, 0.2, 0.08)),
    "o": ((450, 800, 2830, 3500), (70, 80, 100, 130), (1.0, 0.45, 0.1, 0.05)),
    "u": ((325, 700, 2700, 3300), (50, 60, 100, 120), (1.0, 0.3, 0.06, 0.03)),
}


def _t_classic():
    pulse = _from_time(np.where(_X < 2 * math.pi * 0.12, 1.0, -1.0))[0]
    rows = np.stack([_from_harmonics(a)[0] for a in (_sine(), _tri(), _saw(), _square())] + [pulse])
    return _interp_frames(rows)


def _t_pwm():
    duty = np.linspace(0.5, 0.04, N_FRAMES)
    return _from_time(np.where(_X[None, :] < 2 * math.pi * duty[:, None], 1.0, -1.0))


def _t_saw_stack():
    rows = []
    for w2, w3, w4 in ((0, 0, 0), (0.7, 0, 0), (0.7, 0.6, 0), (0.7, 0.6, 0.6), (1.0, 1.0, 1.0)):
        a = _saw().copy()
        for mult, w in ((2, w2), (3, w3), (4, w4)):
            if w:
                a[mult - 1::mult] += w * _saw()[: len(a[mult - 1::mult])]
        rows.append(a)
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_vowels():
    rows = [_saw() * (0.03 + _formant_env(*_VOWELS[v])) for v in "aeiou"]
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_choir():
    rng = np.random.default_rng(11)
    rows = []
    for v, f0 in (("u", 220.0), ("o", 220.0), ("a", 220.0), ("e", 220.0)):
        env = _formant_env(*_VOWELS[v], f0=f0)
        rows.append(_saw() ** 1.25 * (0.02 + env))
    amps = _interp_frames(np.stack(rows))
    phases = np.tile(rng.uniform(0, 2 * math.pi, H), (N_FRAMES, 1))     # soft, breathy edge
    phases[:, :3] = 0.0
    return _from_harmonics(amps, phases)


def _t_resonant():
    c = np.geomspace(1.5, 70.0, N_FRAMES)[:, None]
    k = _K[None, :]
    amp = (1.0 / k) * (1.0 + 7.0 * np.exp(-((np.log2(k) - np.log2(c)) / 0.28) ** 2)) / (1.0 + (k / (c * 1.6)) ** 4)
    return _from_harmonics(amp)


def _t_fm(ratio: int, top: float):
    idx = np.linspace(0.0, top, N_FRAMES)[:, None]
    return _from_time(np.sin(_X[None, :] + idx * np.sin(ratio * _X[None, :])))


def _t_fold():
    g = np.linspace(1.0, 11.0, N_FRAMES)[:, None]
    return _from_time(np.sin(g * np.sin(_X[None, :])))


def _t_sync():
    ratio = np.linspace(1.0, 6.5, N_FRAMES)[:, None]
    ph = (_X[None, :] / (2 * math.pi) * ratio) % 1.0
    win = 0.5 - 0.5 * np.cos(_X[None, :])                # window hides the reset edge: smooth "formant sync"
    return _from_time((2.0 * ph - 1.0) * win)


def _t_organ():
    bars = [1, 2, 3, 4, 6, 8, 10, 12, 16]
    regs = ["800000000", "880000000", "888000000", "888800000", "868600004", "888888888", "008080800", "800000888"]
    rows = []
    for r in regs:
        a = np.zeros(H)
        for h, d in zip(bars, r):
            a[h - 1] += int(d) / 8.0
        rows.append(a)
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_ladder():
    n = np.geomspace(1.0, 96.0, N_FRAMES)[:, None]
    k = _K[None, :]
    amp = (1.0 / np.sqrt(k)) / (1.0 + np.exp(np.minimum((k - n) * 1.5 / np.sqrt(n), 60.0)))
    return _from_harmonics(amp)


def _t_odd_even():
    odd = _square()
    even = np.zeros(H)
    even[1::2] = 1.0 / _K[1::2]
    even[0] = 0.35
    rows = [odd, odd * 0.6 + _saw() * 0.4, _saw(), even * 0.7 + _saw() * 0.3, even]
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_glass():
    rng = np.random.default_rng(5)
    rows = []
    for shift in range(5):
        a = np.zeros(H)
        k = 1
        step = 3
        while k < 96:
            a[k - 1] = 1.0 / (1.0 + 0.045 * k) * rng.uniform(0.5, 1.0)
            k += step + shift
            step += 1
        a[0] = 1.0
        rows.append(a)
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_ensemble():
    rng = np.random.default_rng(3)
    rows = [_saw() * 10.0 ** (rng.uniform(-9.0, 5.0, H) / 20.0) for _ in range(6)]
    for r in rows:
        r[:2] = _saw()[:2]
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_cloud():
    rng = np.random.default_rng(17)
    amps = np.stack([rng.uniform(0.0, 1.0, H) ** 2.5 / _K ** 0.75 for _ in range(6)])
    for a in amps:
        a[0] = 1.0
    phases = np.stack([rng.uniform(0, 2 * math.pi, H) for _ in range(6)])
    return _from_harmonics(_interp_frames(amps), _interp_frames(phases))


def _t_chip():
    levels = np.array([2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 10, 12, 16, 20, 26, 32], dtype=F64)[:, None]
    steps = np.array([4, 6, 8, 8, 10, 12, 16, 16, 20, 24, 32, 32, 48, 64, 96, 128])[:, None]
    ph = np.floor(_X[None, :] / (2 * math.pi) * steps) / steps
    w = np.sin(2 * math.pi * ph)
    return _from_time(np.round(w * levels / 2.0) / (levels / 2.0))


def _t_decay():
    d = np.geomspace(0.012, 2.2, N_FRAMES)[:, None]
    k = _K[None, :]
    comb = 0.25 + np.abs(np.sin(math.pi * k * 0.137))             # plucked at ~1/7 of the string
    return _from_harmonics(np.exp(-(k - 1) * d) * comb / k ** 0.6)


def _t_brass():
    c = np.geomspace(2.0, 40.0, N_FRAMES)[:, None]
    k = _K[None, :]
    return _from_harmonics((1.0 / k ** 0.35) / (1.0 + (k / c) ** 3.2))


def _t_reed():
    rows = []
    for bright in (3.0, 6.0, 12.0, 24.0):
        a = 1.0 / _K ** 0.8 / (1.0 + (_K / bright) ** 2.5)
        a[1::2] *= 0.12 + 0.02 * bright                           # even harmonics creep in when blown hard
        rows.append(a * (0.3 + _formant_env((1400, 2600), (500, 600), (1.0, 0.5), f0=220.0)))
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_bell():
    sets = [((1, 1.0), (3, 0.6), (5, 0.25)), ((1, 1.0), (3, 0.7), (6, 0.5), (9, 0.3)),
            ((1, 0.9), (4, 0.7), (7, 0.6), (11, 0.4), (16, 0.25)),
            ((1, 0.8), (5, 0.7), (8, 0.6), (13, 0.5), (19, 0.35), (27, 0.2))]
    rows = []
    for st in sets:
        a = np.zeros(H)
        for h, g in st:
            a[h - 1] = g
        rows.append(a)
    return _from_harmonics(_interp_frames(np.stack(rows)))


def _t_flute():
    rows = []
    for breath in (0.0, 0.3, 0.6, 1.0):
        a = np.zeros(H)
        a[:8] = np.array([1.0, 0.45, 0.2, 0.09, 0.05, 0.025, 0.012, 0.006]) ** (1.0 - 0.45 * breath)
        rows.append(a)
    return _from_harmonics(_interp_frames(np.stack(rows)))


_BUILDERS = {
    "classic": _t_classic, "pwm": _t_pwm, "saw_stack": _t_saw_stack, "vowels": _t_vowels, "choir": _t_choir,
    "resonant": _t_resonant, "fm_soft": lambda: _t_fm(1, 3.2), "fm_glass": lambda: _t_fm(3, 5.0),
    "fm_metal": lambda: _t_fm(7, 6.0), "fold": _t_fold, "sync": _t_sync, "organ": _t_organ, "ladder": _t_ladder,
    "odd_even": _t_odd_even, "glass": _t_glass, "ensemble": _t_ensemble, "cloud": _t_cloud, "chip": _t_chip,
    "decay": _t_decay, "brass": _t_brass, "reed": _t_reed, "bell": _t_bell, "flute": _t_flute,
}
TABLES = tuple(_BUILDERS)
_cache: dict[str, np.ndarray] = {}
_cache_lock = threading.Lock()


def get_table(name: str) -> np.ndarray:
    """(F, N_MIP, T+1) float32. Built on first use (a few ms) and then shared."""
    t = _cache.get(name)
    if t is None:
        with _cache_lock:
            t = _cache.get(name)
            if t is None:
                t = _cache[name] = np.ascontiguousarray(_finish(_BUILDERS[name]()))
    return t


# ------------------------------------------------------------------ presets
_BASE = dict(
    COMMON,
    table="classic", pos=0.0, pos_env=0.0, p_att=0.005, p_dec=0.4, p_sus=0.0, pos_vel=0.0, pos_key=0.0,
    scan_depth=0.0, scan_rate=0.1,
    table2=None, pos2=0.0, osc2_semi=0.0, osc2_fine=6.0, osc2_mix=0.5,
    cutoff=1.0, resonance=0.0, unison=1,
)

RANGES = dict(
    COMMON_RANGES,
    pos=(0.0, 1.0), pos_env=(-1.0, 1.0), p_att=(0.001, 6.0), p_dec=(0.01, 10.0), p_sus=(0.0, 1.0),
    pos_vel=(-1.0, 1.0), pos_key=(-1.0, 1.0), scan_depth=(0.0, 1.0), scan_rate=(0.005, 8.0), pos2=(0.0, 1.0),
    osc2_semi=(-24.0, 24.0), osc2_fine=(-50.0, 50.0), osc2_mix=(0.0, 1.0),
)
CHOICES = dict(COMMON_CHOICES, table=TABLES, table2=TABLES + (None,))
STRUCTURAL = FilteredPoly.STRUCTURAL + ("table", "table2")

SPECS = [
    spec("table", "Wavetable", choices=TABLES, hint="the family of shapes this sound moves through"),
    spec("pos", "Position", 0.0, 1.0, hint="where in the table the sound sits"),
    spec("pos_env", "Position envelope", -1.0, 1.0, hint="each note sweeps through the table"),
    spec("p_dec", "Sweep time", 0.02, 6.0),
    spec("scan_depth", "Slow drift", 0.0, 1.0, hint="the table keeps moving by itself"),
    spec("scan_rate", "Drift speed (Hz)", 0.01, 4.0),
    spec("lfo_timbre", "LFO to position", 0.0, 1.0),
    spec("pos_vel", "Velocity to position", -1.0, 1.0, hint="harder notes sound brighter"),
    spec("table2", "Second wavetable", choices=TABLES + ("none",)),
    spec("osc2_mix", "Second level", 0.0, 1.0),
    spec("osc2_semi", "Second pitch (semitones)", -24, 24, kind="int"),
] + FILTER_SPECS + LFO_SPECS + VOICE_SPECS

KNOBS = dict(attack="Attack", decay="Decay", sustain="Sustain", release="Release", cutoff="Filter cutoff",
             resonance="Resonance", detune="Detune")

PRESETS: dict[str, dict] = {}
META: dict[str, tuple[str, str]] = {}


def _add(name: str, cat: str, tags: str, **kw) -> None:
    d = dict(_BASE)
    d.update(kw)
    PRESETS[name] = d
    META[name] = (cat, tags)


# ---- pads that move
_add("vowel_pad", "Pads", "vocal vowels morphing aah ooh", table="vowels", pos=0.2, scan_depth=0.75, scan_rate=0.07,
     unison=5, spread=0.95, attack=0.5, decay=1.0, sustain=0.9, release=1.2, cutoff=0.8, detune=0.25)
_add("crystal_pad", "Pads", "glassy bright airy digital", table="glass", pos=0.3, scan_depth=0.6, scan_rate=0.11,
     table2="fm_glass", pos2=0.2, osc2_semi=12, osc2_mix=0.3, unison=4, spread=1.0, attack=0.35, decay=1.5,
     sustain=0.8, release=1.8, cutoff=0.9, detune=0.22)
_add("evolving_pad", "Pads", "evolving cinematic slow morph", table="cloud", pos=0.5, scan_depth=1.0, scan_rate=0.045,
     table2="ensemble", pos2=0.4, osc2_mix=0.45, unison=5, spread=1.0, fenv_oct=0.6, f_att=1.5, f_dec=3.0, f_sus=0.5,
     attack=1.2, decay=2.0, sustain=0.9, release=2.5, cutoff=0.62, resonance=0.15, detune=0.3)
_add("harmonic_pad", "Pads", "overtones rising shimmer", table="ladder", pos=0.15, pos_env=0.6, p_att=2.2, p_dec=4.0,
     p_sus=0.5, scan_depth=0.3, scan_rate=0.09, unison=4, spread=0.9, attack=0.4, decay=1.5, sustain=0.9, release=1.6,
     cutoff=0.95, detune=0.24)
_add("silk_pad", "Pads", "soft smooth warm gentle", table="classic", pos=0.3, scan_depth=0.25, scan_rate=0.13,
     unison=5, spread=0.9, filter_mode="lp12", attack=0.6, decay=1.5, sustain=0.9, release=1.6, cutoff=0.6,
     resonance=0.1, detune=0.3)
_add("fm_pad", "Pads", "electric dx shimmering 80s", table="fm_soft", pos=0.2, pos_env=0.4, p_att=0.8, p_dec=2.5,
     p_sus=0.3, lfo_rate=0.2, lfo_timbre=0.2, table2="fm_glass", pos2=0.25, osc2_semi=12, osc2_mix=0.25, unison=3,
     spread=1.0, attack=0.3, decay=1.2, sustain=0.85, release=1.3, cutoff=0.9, detune=0.2)
_add("fold_pad", "Pads", "buzzing west-coast growing", table="fold", pos=0.1, pos_env=0.5, p_att=2.0, p_dec=3.0,
     p_sus=0.4, lfo_shape="triangle", lfo_sync=8.0, lfo_timbre=0.25, unison=4, spread=0.9, filter_mode="lp12",
     attack=0.5, decay=1.5, sustain=0.9, release=1.4, cutoff=0.7, detune=0.26)
_add("sync_pad", "Pads", "formant sweeping synced motion", table="sync", pos=0.3, lfo_shape="triangle", lfo_sync=4.0,
     lfo_timbre=0.55, unison=4, spread=0.9, attack=0.15, decay=1.0, sustain=0.9, release=0.8, cutoff=0.8,
     detune=0.25)
_add("space_choir", "Strings & Choir", "choir voices ethereal aah", table="choir", pos=0.55, scan_depth=0.4,
     scan_rate=0.06, unison=7, spread=1.0, vib_cents=7.0, vib_rate=4.9, attack=0.35, decay=1.2, sustain=0.9,
     release=1.3, cutoff=0.78, detune=0.3, drift=10.0)
_add("ooh_choir", "Strings & Choir", "choir ooh soft dark", table="choir", pos=0.08, scan_depth=0.15, scan_rate=0.08,
     unison=7, spread=1.0, vib_cents=6.0, vib_rate=4.6, filter_mode="lp12", attack=0.3, decay=1.0, sustain=0.9,
     release=1.0, cutoff=0.6, detune=0.3, drift=10.0)
_add("ensemble_strings", "Strings & Choir", "strings section lush", table="ensemble", pos=0.5, scan_depth=1.0,
     scan_rate=0.31, unison=7, spread=1.0, vib_cents=5.0, attack=0.18, decay=0.8, sustain=0.9, release=0.6,
     cutoff=0.78, detune=0.36, drift=8.0)

# ---- keys, organs, bells
_add("digital_keys", "Keys", "dx electric piano tine", table="fm_soft", pos=0.1, pos_env=0.55, p_dec=0.5, pos_vel=0.5,
     table2="fm_glass", pos2=0.12, osc2_semi=12, osc2_mix=0.18, unison=2, spread=0.6, attack=0.002, decay=1.6,
     sustain=0.15, release=0.4, cutoff=0.95, detune=0.1)
_add("glass_keys", "Keys", "glassy bright keys", table="glass", pos=0.2, pos_env=0.5, p_dec=0.35, pos_vel=0.3,
     unison=2, spread=0.7, attack=0.002, decay=1.2, sustain=0.1, release=0.5, cutoff=0.95, detune=0.12)
_add("wave_organ", "Organs", "drawbar additive organ", table="organ", pos=0.45, pos_vel=0.0, unison=2, spread=0.5,
     drift=1.0, attack=0.004, decay=0.1, sustain=1.0, release=0.06, cutoff=1.0, detune=0.06)
_add("pipe_organ", "Organs", "church pipes full big", table="organ", pos=0.68, table2="flute", pos2=0.2,
     osc2_semi=12, osc2_mix=0.3, unison=3, spread=0.9, drift=2.0, attack=0.05, decay=0.2, sustain=1.0, release=0.35,
     cutoff=1.0, detune=0.1)
_add("crystal_bell", "Bells & Mallets", "bell glassy ringing", table="bell", pos=0.75, pos_env=-0.5, p_dec=1.6,
     unison=2, spread=0.8, attack=0.002, decay=2.6, sustain=0.0, release=1.8, cutoff=1.0, detune=0.14)
_add("fm_bell", "Bells & Mallets", "metallic bell tubular dx", table="fm_metal", pos=0.55, pos_env=-0.45, p_dec=1.2,
     pos_vel=0.3, unison=2, spread=0.7, attack=0.002, decay=2.4, sustain=0.0, release=1.6, cutoff=1.0, detune=0.1)
_add("tine_box", "Bells & Mallets", "music box tiny sweet", table="bell", pos=0.3, pos_env=-0.3, p_dec=0.4,
     attack=0.001, decay=1.3, sustain=0.0, release=1.0, cutoff=1.0, detune=0.0, keytrack=0.0)

# ---- plucks / arps
_add("wave_pluck", "Plucks & Arps", "natural string-like pluck", table="decay", pos=0.0, pos_env=-0.0, p_dec=0.5,
     pos_vel=-0.25, scan_depth=0.0, unison=2, spread=0.6, attack=0.002, decay=1.1, sustain=0.0, release=0.5,
     cutoff=1.0, detune=0.08)
_add("harp_pluck", "Plucks & Arps", "harp soft pluck", table="decay", pos=0.35, pos_env=0.4, p_att=0.002, p_dec=0.7,
     p_sus=1.0, unison=2, spread=0.7, attack=0.002, decay=1.8, sustain=0.0, release=1.0, cutoff=0.9, detune=0.06)
_add("digital_pluck", "Plucks & Arps", "bright digital pluck ppg", table="ladder", pos=0.05, pos_env=0.75,
     p_att=0.001, p_dec=0.18, unison=3, spread=0.8, attack=0.002, decay=0.4, sustain=0.0, release=0.3, cutoff=1.0,
     detune=0.18)
_add("vowel_pluck", "Plucks & Arps", "talking pluck vocal", table="vowels", pos=0.0, pos_env=0.9, p_att=0.001,
     p_dec=0.22, unison=2, spread=0.6, attack=0.002, decay=0.45, sustain=0.05, release=0.25, cutoff=0.95, detune=0.14)
_add("fm_pluck", "Plucks & Arps", "dx pluck percussive", table="fm_glass", pos=0.0, pos_env=0.7, p_att=0.001,
     p_dec=0.12, pos_vel=0.3, unison=2, spread=0.7, attack=0.001, decay=0.5, sustain=0.0, release=0.3, cutoff=1.0,
     detune=0.1)
_add("sync_arp", "Plucks & Arps", "sync sweep arp sharp", table="sync", pos=0.15, pos_env=0.7, p_att=0.001, p_dec=0.2,
     unison=3, spread=0.9, attack=0.002, decay=0.35, sustain=0.1, release=0.25, cutoff=0.9, detune=0.2)
_add("chip_arp", "Plucks & Arps", "8bit lofi game arp", table="chip", pos=0.25, pos_env=0.4, p_dec=0.15, drift=0.0,
     attack=0.001, decay=0.2, sustain=0.4, release=0.08, cutoff=1.0, detune=0.0, level=0.7)

# ---- leads
_add("vox_lead", "Leads", "vocal talking lead", table="vowels", pos=0.1, pos_env=0.5, p_att=0.15, p_dec=0.6,
     p_sus=0.4, lfo_rate=0.6, lfo_timbre=0.2, mono=True, glide=0.06, vib_cents=10, unison=2, spread=0.4,
     attack=0.01, decay=0.3, sustain=0.85, release=0.2, cutoff=0.9, detune=0.15)
_add("sync_lead", "Leads", "hard sync screaming", table="sync", pos=0.2, pos_env=0.65, p_att=0.01, p_dec=0.7,
     p_sus=0.3, mono=True, glide=0.04, vib_cents=9, unison=2, spread=0.4, drive=0.25, attack=0.004, decay=0.3,
     sustain=0.85, release=0.16, cutoff=0.9, detune=0.15)
_add("reed_lead", "Brass & Winds", "sax clarinet reed woodwind", table="reed", pos=0.35, pos_env=0.35, p_att=0.05,
     p_dec=0.5, p_sus=0.6, pos_vel=0.4, mono=True, glide=0.03, vib_cents=9, vib_rate=5.0, noise=0.015, attack=0.03,
     decay=0.3, sustain=0.9, release=0.14, cutoff=0.85, detune=0.0)
_add("wave_flute", "Brass & Winds", "flute breathy airy", table="flute", pos=0.25, pos_env=0.4, p_att=0.03, p_dec=0.3,
     p_sus=0.3, mono=True, glide=0.025, vib_cents=10, vib_rate=5.0, noise=0.045, filter_mode="lp12", attack=0.05,
     decay=0.3, sustain=0.9, release=0.18, cutoff=0.8, detune=0.0, level=1.4)
_add("wave_brass", "Brass & Winds", "brass section horns", table="brass", pos=0.25, pos_env=0.55, p_att=0.06,
     p_dec=0.5, p_sus=0.6, pos_vel=0.4, unison=3, spread=0.6, vib_cents=5, attack=0.04, decay=0.4, sustain=0.85,
     release=0.2, cutoff=0.9, detune=0.14, drift=6.0)
_add("fold_lead", "Leads", "buzzy aggressive west-coast", table="fold", pos=0.2, pos_env=0.5, p_att=0.01, p_dec=0.4,
     p_sus=0.4, pos_vel=0.3, mono=True, glide=0.04, vib_cents=8, unison=2, spread=0.3, attack=0.004, decay=0.3,
     sustain=0.85, release=0.15, cutoff=0.85, detune=0.12)
_add("chip_square", "Leads", "8bit chiptune nes", table="chip", pos=0.0, mono=True, vib_cents=7, drift=0.0,
     attack=0.002, decay=0.1, sustain=0.85, release=0.05, cutoff=1.0, detune=0.0, level=0.6)

# ---- basses
_add("dx_bass", "Basses", "dx bass punchy 80s", table="fm_soft", pos=0.1, pos_env=0.7, p_att=0.001, p_dec=0.14,
     pos_vel=0.3, mono=True, sub=0.35, drift=0.0, attack=0.002, decay=0.4, sustain=0.5, release=0.08, cutoff=0.9,
     detune=0.0)
_add("growl_bass", "Basses", "dubstep growl talking", table="vowels", pos=0.3, lfo_shape="triangle", lfo_sync=0.5,
     lfo_timbre=0.7, mono=True, glide=0.03, sub=0.5, drive=0.6, unison=2, spread=0.3, attack=0.004, decay=0.3,
     sustain=0.9, release=0.08, cutoff=0.8, detune=0.2)
_add("fold_bass", "Basses", "gritty buzzing bass", table="fold", pos=0.1, pos_env=0.6, p_att=0.001, p_dec=0.2,
     mono=True, sub=0.4, drive=0.3, attack=0.003, decay=0.3, sustain=0.7, release=0.08, cutoff=0.6, resonance=0.15,
     detune=0.0)
_add("reso_bass", "Basses", "resonant sweep bass", table="resonant", pos=0.1, pos_env=0.65, p_att=0.001, p_dec=0.16,
     mono=True, glide=0.02, sub=0.3, attack=0.003, decay=0.3, sustain=0.6, release=0.07, cutoff=0.8, detune=0.0)
_add("wave_sub", "Basses", "clean deep sub", table="classic", pos=0.08, mono=True, glide=0.02, sub=0.3, drift=0.0,
     drive=0.15, attack=0.005, decay=0.3, sustain=0.9, release=0.1, cutoff=0.6, detune=0.0)

# ---- textures
_add("spectral_texture", "Textures & FX", "noisy evolving texture drone", table="cloud", pos=0.5, scan_depth=1.0,
     scan_rate=0.2, table2="cloud", pos2=0.9, osc2_semi=7, osc2_mix=0.4, unison=5, spread=1.0, lfo_rate=0.08,
     lfo_cutoff=0.7, attack=1.5, decay=2.0, sustain=1.0, release=3.0, cutoff=0.6, resonance=0.3, detune=0.5,
     drift=20.0)
_add("robot_talk", "Textures & FX", "robot talking random vowels", table="vowels", pos=0.5, lfo_shape="random",
     lfo_sync=0.5, lfo_timbre=1.0, mono=True, glide=0.02, attack=0.005, decay=0.2, sustain=0.9, release=0.1,
     cutoff=0.9, detune=0.0)
_add("metal_drone", "Textures & FX", "metallic dark dissonant", table="fm_metal", pos=0.3, scan_depth=0.6,
     scan_rate=0.05, table2="bell", pos2=0.8, osc2_semi=-12, osc2_mix=0.4, unison=3, spread=1.0, attack=1.8, decay=2.0,
     sustain=1.0, release=3.0, cutoff=0.7, detune=0.4, drift=15.0)


class WavetableSynth(FilteredPoly):
    engine = "wavetable"
    RANGES = RANGES
    CHOICES = CHOICES
    STRUCTURAL = STRUCTURAL

    def __init__(self, preset: str = "vowel_pad", patch=None, sr: int = SAMPLE_RATE):
        base = PRESETS.get(preset) or PRESETS["vowel_pad"]
        self._scan_ph = 0.0
        super().__init__(base, preset, patch, sr)
        V, U = self.vb.n, self.U
        self.wph1 = self._rng.random((V, U))
        self.wph2 = self._rng.random((V, U))
        self._t1 = get_table(self.p["table"])
        self._t2 = get_table(self.p["table2"]) if self.p["table2"] else None
        self._wl = np.zeros((V, 4096), dtype=F32)
        self._wr = np.zeros((V, 4096), dtype=F32)
        self._wl2 = np.zeros((V, 4096), dtype=F32)
        self._wr2 = np.zeros((V, 4096), dtype=F32)
        self._ones = np.ones((1, 1), dtype=F64)

    def _derive_osc(self) -> None:
        p = self.p
        self.det2 = 2.0 ** ((self._det_cents * 1.07 + p["osc2_fine"] + 100.0 * p["osc2_semi"]) / 1200.0)
        self._p_att = max(8.0, p["p_att"] * self.sr)
        self._p_dec = max(32.0, p["p_dec"] * 0.5 * self.sr)

    def _voice_start(self, v: int) -> None:
        self.wph1[v] = self._rng.random(self.U)
        self.wph2[v] = self._rng.random(self.U)

    def _pos_env(self, t: np.ndarray) -> np.ndarray:
        sus = self.p["p_sus"]
        return np.where(t < self._p_att, t / self._p_att,
                        sus + (1.0 - sus) * np.exp(-np.maximum(t - self._p_att, 0.0) / self._p_dec))

    def _oscillators(self, idx, f, pm, lfo, n):
        p = self.p
        sr = self.sr
        A = idx.size
        # where each voice sits in the table at the start and the end of this segment
        scan_inc = p["scan_rate"] / sr
        s0 = self._scan_ph
        s1 = s0 + scan_inc * n
        self._scan_ph = s1 % 1.0
        depth = p["scan_depth"] * 0.5
        static = p["pos"] + p["pos_vel"] * (self.vel01[idx] - 0.6) + p["pos_key"] * (self.vb.pitch[idx] - 60) / 36.0
        t0 = self._t_on
        pos0 = static + depth * math.sin(2 * math.pi * s0)
        pos1 = static + depth * math.sin(2 * math.pi * s1)
        if p["pos_env"] != 0.0:
            pos0 = pos0 + p["pos_env"] * self._pos_env(t0)
            pos1 = pos1 + p["pos_env"] * self._pos_env(t0 + n)
        if lfo is not None and p["lfo_timbre"] > 0:
            pos0 = pos0 + 0.5 * p["lfo_timbre"] * lfo[0]
            pos1 = pos1 + 0.5 * p["lfo_timbre"] * lfo[-1]
        pos0 = np.ascontiguousarray(np.clip(pos0, 0.0, 1.0), dtype=F64)
        pos1 = np.ascontiguousarray(np.clip(pos1, 0.0, 1.0), dtype=F64)

        use_pm = pm is not None
        pmc = np.array(np.broadcast_to(pm, (A, n)), dtype=F64, order="C") if use_pm else self._ones
        top = 0.575 * sr / H
        fmax = f * float(self.det.max()) * (float(pmc.max()) if use_pm else 1.0)
        mip = np.clip(np.ceil(np.log2(np.maximum(fmax / top, 1e-9))), 0, N_MIP - 1).astype(np.int64)
        inc = np.ascontiguousarray((f[:, None] * self.det[None, :]) / sr)
        ph = self.wph1[idx]
        left, right = self._wl[:A, :n], self._wr[:A, :n]
        kernels.wt_osc(self._t1, mip, ph, inc, pos0, pos1, self.gl, self.gr, pmc, use_pm, left, right)
        self.wph1[idx] = ph
        mix2 = p["osc2_mix"]
        if self._t2 is not None and mix2 > 0:
            fmax2 = f * float(self.det2.max()) * (float(pmc.max()) if use_pm else 1.0)
            mip2 = np.clip(np.ceil(np.log2(np.maximum(fmax2 / top, 1e-9))), 0, N_MIP - 1).astype(np.int64)
            inc2 = np.ascontiguousarray((f[:, None] * self.det2[None, :]) / sr)
            ph = self.wph2[idx]
            l2, r2 = self._wl2[:A, :n], self._wr2[:A, :n]
            off = p["pos2"] - p["pos"]
            q0 = np.ascontiguousarray(np.clip(pos0 + off, 0.0, 1.0))
            q1 = np.ascontiguousarray(np.clip(pos1 + off, 0.0, 1.0))
            kernels.wt_osc(self._t2, mip2, ph, inc2, q0, q1, self.gl, self.gr, pmc, use_pm, l2, r2)
            self.wph2[idx] = ph
            left = left * F32(1.0 - mix2) + l2 * F32(mix2)
            right = right * F32(1.0 - mix2) + r2 * F32(mix2)
        return left, right
