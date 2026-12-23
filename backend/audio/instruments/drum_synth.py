"""Synthesized drum kits: 909, 808, acoustic-style "live", disco, lo-fi + hand percussion.

Every hit is synthesized once (offline, when a kit is first requested) into a stereo
one-shot, with round-robin variations for noise-based sounds. At play time a hit is just
a slice-add, so the kit costs almost nothing in the render thread. Notes follow the
General MIDI drum map, so patterns are interchangeable with SoundFont kits.
"""
from __future__ import annotations

import math
import threading

import numpy as np
from scipy import signal

from backend.audio.dsp import TWO_PI, pan_gains
from backend.audio.instruments.base import F32, Instrument
from backend.config import SAMPLE_RATE

SR = SAMPLE_RATE

# GM drum notes
KICK, RIM, SNARE, CLAP, SNARE2 = 36, 37, 38, 39, 40
TOM_LO, CHH, TOM_LO2, PHH, TOM_MID, OHH, TOM_MID2, TOM_HI = 41, 42, 43, 44, 45, 46, 47, 48
CRASH, TOM_HI2, RIDE, RIDE_BELL, TAMB, COWBELL = 49, 50, 51, 53, 54, 56
BONGO_HI, BONGO_LO, CONGA_MUTE, CONGA_HI, CONGA_LO = 60, 61, 62, 63, 64
CABASA, MARACAS, CLAVES, WOOD_HI, WOOD_LO, TRI_MUTE, TRI_OPEN, SHAKER = 69, 70, 75, 76, 77, 80, 81, 82
SNAP = 58   # (GM vibraslap slot reused for a finger snap)

_ALIAS = {35: KICK, 40: SNARE, 43: TOM_LO, 47: TOM_MID, 50: TOM_HI, 52: CRASH, 55: CRASH, 57: CRASH,
          59: RIDE, 65: CONGA_HI, 66: CONGA_LO, 67: COWBELL, 68: COWBELL, 71: TRI_MUTE, 72: TRI_OPEN,
          73: CABASA, 74: CABASA, 78: CONGA_MUTE, 79: CONGA_HI}

_PAN = {KICK: 0.0, SNARE: 0.0, RIM: -0.1, CLAP: 0.05, CHH: 0.22, PHH: 0.22, OHH: 0.24, CRASH: -0.3,
        RIDE: 0.35, RIDE_BELL: 0.35, TOM_LO: 0.4, TOM_MID: 0.05, TOM_HI: -0.3, TAMB: -0.35, COWBELL: 0.3,
        BONGO_HI: -0.4, BONGO_LO: -0.25, CONGA_MUTE: 0.3, CONGA_HI: 0.35, CONGA_LO: 0.45, CABASA: -0.3,
        MARACAS: 0.4, CLAVES: -0.45, WOOD_HI: 0.4, WOOD_LO: 0.3, TRI_MUTE: -0.5, TRI_OPEN: -0.5,
        SHAKER: 0.35, SNAP: 0.15}


# ------------------------------------------------------------------------------ helpers
def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def _noise(n: int, rng) -> np.ndarray:
    return rng.standard_normal(n)


def _bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, min(hi, SR * 0.48)], "band", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def _hp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "high", fs=SR, output="sos"), x)


def _lp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, min(fc, SR * 0.48), "low", fs=SR, output="sos"), x)


def _sweep(t, f_end, f_start, tau):
    """Sine whose pitch falls exponentially from f_start to f_end."""
    f = f_end + (f_start - f_end) * np.exp(-t / tau)
    return np.sin(TWO_PI * np.cumsum(f) / SR)


def _fade_tail(x, ms=8.0):
    n = min(len(x), int(SR * ms / 1000))
    if n > 1:
        x[-n:] *= np.linspace(1.0, 0.0, n)
    return x


def _norm(x, level=0.9):
    m = np.max(np.abs(x))
    return x * (level / m) if m > 1e-9 else x


def _metal(t, base=1.0, rng=None):
    """Six detuned square oscillators: the classic 808/909 cymbal core."""
    out = np.zeros_like(t)
    for f in (205.3, 304.4, 369.6, 522.7, 540.0, 800.0):
        out += signal.square(TWO_PI * f * base * t + (rng.random() * 6.28 if rng is not None else 0.0))
    return out / 6.0


# ------------------------------------------------------------------------------ voices
def kick_909(rng, v=0):
    t = _t(0.45)
    body = _sweep(t, 47.0, 230.0, 0.021) * np.exp(-t / 0.15)
    punch = _sweep(t, 60.0, 900.0, 0.004) * np.exp(-t / 0.012) * 0.5
    click = _hp(_noise(len(t), rng), 3000) * np.exp(-t / 0.0025) * 0.25
    return _norm(np.tanh((body + punch + click) * 2.2), 0.95)


def kick_808(rng, v=0):
    t = _t(0.9)
    body = _sweep(t, 44.0, 130.0, 0.035) * np.exp(-t / 0.38)
    click = _lp(_noise(len(t), rng), 2500) * np.exp(-t / 0.003) * 0.3
    return _norm(np.tanh((body + click) * 1.6), 0.95)


def kick_live(rng, v=0):
    t = _t(0.4)
    body = _sweep(t, 54.0, 150.0, 0.014) * np.exp(-t / 0.095)
    shell = np.sin(TWO_PI * 96 * t) * np.exp(-t / 0.05) * 0.25
    beater = _bp(_noise(len(t), rng), 1800, 5200) * np.exp(-t / 0.006) * (0.45 + 0.1 * v)
    air = _lp(_noise(len(t), rng), 300) * np.exp(-t / 0.07) * 0.1
    return _norm(np.tanh((body + shell + beater + air) * 1.7), 0.95)


def kick_disco(rng, v=0):
    t = _t(0.32)
    body = _sweep(t, 58.0, 165.0, 0.012) * np.exp(-t / 0.075)
    beater = _bp(_noise(len(t), rng), 1500, 4500) * np.exp(-t / 0.005) * 0.5
    return _norm(np.tanh((body + beater) * 1.9), 0.95)


def snare_909(rng, v=0):
    t = _t(0.32)
    tone = (_sweep(t, 182.0, 290.0, 0.012) + 0.6 * _sweep(t, 330.0, 470.0, 0.01)) * np.exp(-t / 0.07)
    nz = _hp(_noise(len(t), rng), 1400) * np.exp(-t / 0.11)
    return _norm(np.tanh((tone * 0.7 + nz * 0.55) * 1.5), 0.9)


def snare_808(rng, v=0):
    t = _t(0.3)
    tone = (np.sin(TWO_PI * 178 * t) + 0.5 * np.sin(TWO_PI * 331 * t)) * np.exp(-t / 0.06)
    nz = _bp(_noise(len(t), rng), 2000, 9000) * np.exp(-t / 0.085)
    return _norm(tone * 0.6 + nz * 0.6, 0.9)


def snare_live(rng, v=0):
    t = _t(0.45)
    body = sum(a * np.sin(TWO_PI * f * (1 + 0.25 * np.exp(-t / 0.008)) * t) * np.exp(-t / d)
               for f, a, d in ((186, 1.0, 0.07), (287, 0.55, 0.05), (412, 0.3, 0.035)))
    wires = _bp(_noise(len(t), rng), 1500, 9500) * np.exp(-t / (0.12 + 0.02 * v))
    stick = _hp(_noise(len(t), rng), 4000) * np.exp(-t / 0.003) * 0.6
    return _norm(np.tanh((body * 0.55 + wires * 0.6 + stick) * 1.4), 0.9)


def rim(rng, v=0):
    t = _t(0.09)
    x = (np.sin(TWO_PI * 1710 * t) + 0.6 * np.sin(TWO_PI * 460 * t)) * np.exp(-t / 0.012)
    x += _hp(_noise(len(t), rng), 3000) * np.exp(-t / 0.002) * 0.5
    return _norm(x, 0.8)


def clap(rng, v=0):
    t = _t(0.42)
    nz = _bp(_noise(len(t), rng), 850, 3600)
    env = np.zeros_like(t)
    for k, off in enumerate((0.0, 0.0105 + 0.001 * v, 0.0212, 0.0315)):
        m = t >= off
        env[m] += np.exp(-(t[m] - off) / 0.0065) * (0.7 + 0.1 * k)
    m = t >= 0.03
    env[m] += np.exp(-(t[m] - 0.03) / 0.085) * 0.75
    return _norm(nz * env, 0.9)


def snap(rng, v=0):
    t = _t(0.12)
    x = _bp(_noise(len(t), rng), 1800, 4200) * np.exp(-t / 0.012)
    return _norm(x, 0.8)


def hat(rng, v=0, decay=0.035, style="909"):
    t = _t(max(0.08, decay * 6))
    if style == "live":
        nz = _hp(_noise(len(t), rng), 5200, 3)
        nz += 0.6 * _bp(_noise(len(t), rng), 7200, 11500)
        x = nz * 0.7 + _hp(_metal(t, 1.9, rng), 6000) * 0.5
    elif style == "808":
        x = _bp(_metal(t, 1.0, rng), 6500, 13000) * 2.5 + _hp(_noise(len(t), rng), 8000) * 0.15
    else:
        x = _hp(_metal(t, 1.45, rng), 6800, 3) * 1.8 + _hp(_noise(len(t), rng), 7500) * 0.35
    env = np.exp(-t / decay)
    if decay > 0.1:
        env = 0.6 * env + 0.4 * np.exp(-t / (decay * 0.3))
    return _norm(_fade_tail(x * env), 0.7)


def ride(rng, v=0, bell=False):
    t = _t(1.6)
    shimmer = _hp(_metal(t, 1.32, rng), 4500) * np.exp(-t / 0.55)
    ping = (np.sin(TWO_PI * 5100 * t) + np.sin(TWO_PI * 3420 * t)) * np.exp(-t / 0.09) * 0.4
    if bell:
        ping = (np.sin(TWO_PI * 870 * t) + 0.7 * np.sin(TWO_PI * 1305 * t) + 0.5 * np.sin(TWO_PI * 2370 * t)) * np.exp(-t / 0.4)
        return _norm(_fade_tail(shimmer * 0.5 + ping, 40), 0.7)
    return _norm(_fade_tail(shimmer + ping, 40), 0.6)


def crash(rng, v=0):
    t = _t(2.2)
    x = _hp(_noise(len(t), rng), 3200) * 0.8 + _hp(_metal(t, 1.71, rng), 4000) * 0.9
    env = 0.7 * np.exp(-t / 0.5) + 0.3 * np.exp(-t / 0.12)
    return _norm(_fade_tail(x * env, 60), 0.7)


def tom(rng, v=0, f=110.0):
    t = _t(0.5)
    x = _sweep(t, f, f * 1.7, 0.03) * np.exp(-t / (0.16 + 8.0 / f))
    x += _bp(_noise(len(t), rng), 900, 4000) * np.exp(-t / 0.01) * 0.25
    return _norm(np.tanh(x * 1.4), 0.9)


def cowbell(rng, v=0):
    t = _t(0.4)
    x = signal.square(TWO_PI * 540 * t) + signal.square(TWO_PI * 800 * t)
    x = _bp(x, 500, 4500)
    env = 0.7 * np.exp(-t / 0.02) + 0.3 * np.exp(-t / 0.11)
    return _norm(x * env, 0.75)


def tambourine(rng, v=0):
    t = _t(0.3)
    jingle = _bp(_noise(len(t), rng), 6500, 13500, 3) + 0.4 * _hp(_metal(t, 2.6, rng), 7000)
    env = np.zeros_like(t)
    for off in (0.0, 0.011 + 0.002 * v, 0.024):          # jingles rattle a few times per shake
        m = t >= off
        env[m] += np.exp(-(t[m] - off) / 0.045)
    return _norm(_fade_tail(jingle * env), 0.7)


def shaker(rng, v=0, bright=1.0):
    t = _t(0.14)
    x = _bp(_noise(len(t), rng), 4800 * bright, 11000)
    env = np.minimum(1.0, t / 0.012) * np.exp(-np.maximum(0.0, t - 0.012) / 0.03)
    return _norm(_fade_tail(x * env), 0.6)


def conga(rng, v=0, f=220.0, kind="open"):
    t = _t(0.5)
    dec = {"open": 0.16, "mute": 0.05, "slap": 0.07}[kind]
    x = _sweep(t, f, f * 1.25, 0.02) * np.exp(-t / dec)
    x += 0.35 * np.sin(TWO_PI * f * 2.02 * t) * np.exp(-t / (dec * 0.5))
    slap_amt = {"open": 0.2, "mute": 0.3, "slap": 0.8}[kind]
    x += _bp(_noise(len(t), rng), 1500, 5000) * np.exp(-t / 0.006) * slap_amt
    return _norm(x, 0.85)


def ping(rng, v=0, f=2500.0, dec=0.03, partials=(1.0,)):
    t = _t(max(0.06, dec * 7))
    x = sum(np.sin(TWO_PI * f * r * t) / (i + 1) for i, r in enumerate(partials)) * np.exp(-t / dec)
    return _norm(_fade_tail(x), 0.7)


# ------------------------------------------------------------------------------ kits
def _percussion(rng) -> dict:
    return {
        TAMB: [tambourine(rng, v) for v in range(3)],
        SHAKER: [shaker(rng, v) for v in range(3)],
        MARACAS: [shaker(rng, v, 1.3) for v in range(3)],
        CABASA: [shaker(rng, v, 1.6) for v in range(2)],
        COWBELL: [cowbell(rng)],
        CONGA_MUTE: [conga(rng, v, 240, "mute") for v in range(2)],
        CONGA_HI: [conga(rng, v, 232, "open") for v in range(2)],
        CONGA_LO: [conga(rng, v, 160, "open") for v in range(2)],
        BONGO_HI: [conga(rng, v, 410, "slap") for v in range(2)],
        BONGO_LO: [conga(rng, v, 300, "open") for v in range(2)],
        CLAVES: [ping(rng, 0, 2480, 0.025)],
        WOOD_HI: [ping(rng, 0, 1250, 0.02, (1.0, 2.7))],
        WOOD_LO: [ping(rng, 0, 820, 0.025, (1.0, 2.7))],
        TRI_MUTE: [ping(rng, 0, 4800, 0.04, (1.0, 1.52, 2.31))],
        TRI_OPEN: [ping(rng, 0, 4800, 0.5, (1.0, 1.52, 2.31))],
        SNAP: [snap(rng, v) for v in range(2)],
    }


def _vary(x, pitch=1.0, decay=None, drive=0.0, lp=None, hp=None):
    """Re-voice a one-shot: repitch, shorten, saturate, filter."""
    x = np.asarray(x, dtype=np.float64)
    if pitch != 1.0:
        n2 = max(64, int(len(x) / pitch))
        x = np.interp(np.arange(n2) * pitch, np.arange(len(x)), x)
    if decay:
        x = x * np.exp(-np.arange(len(x)) / (decay * SR))
    if drive:
        x = np.tanh(x * (1.0 + drive * 6.0))
    if lp:
        x = _lp(x, lp)
    if hp:
        x = _hp(x, hp)
    return _fade_tail(_norm(x, 0.95))


_KICKS, _SNARES, _HATS = (KICK,), (SNARE, RIM, CLAP), (CHH, PHH, OHH)

# kits derived from the three base machines: base, per-group re-voicing, room (wet, size), lo-fi
KIT_SPECS: dict[str, dict] = {
    "trap_drums": dict(base="808_drums", kick=dict(drive=0.45), snare=dict(pitch=1.15, hp=180),
                       hat=dict(pitch=1.22, decay=0.05)),
    "techno_drums": dict(base="909_drums", kick=dict(pitch=0.93, drive=0.6), snare=dict(pitch=0.9, drive=0.2),
                         hat=dict(pitch=1.1), room=(0.03, 0.12)),
    "house_drums": dict(base="909_drums", kick=dict(pitch=0.97, lp=7000), snare=dict(pitch=1.05),
                        hat=dict(pitch=0.94), room=(0.035, 0.15)),
    "dnb_drums": dict(base="live_drums", kick=dict(pitch=1.14, decay=0.07, drive=0.3),
                      snare=dict(pitch=1.25, drive=0.25), hat=dict(pitch=1.1), room=(0.02, 0.1)),
    "rock_drums": dict(base="live_drums", kick=dict(pitch=0.92, drive=0.2), snare=dict(pitch=0.92),
                       hat=dict(pitch=0.96), room=(0.12, 0.4)),
    "boom_bap": dict(base="live_drums", kick=dict(pitch=0.9, drive=0.4, lp=5000), snare=dict(pitch=0.95, drive=0.2),
                     hat=dict(pitch=0.92, lp=9000), room=(0.04, 0.2), lofi=True),
    "electro_drums": dict(base="808_drums", kick=dict(pitch=1.12, decay=0.16), snare=dict(pitch=1.3),
                          hat=dict(pitch=1.05)),
    "minimal_drums": dict(base="909_drums", kick=dict(pitch=1.05, decay=0.07), snare=dict(pitch=1.5, decay=0.035),
                          hat=dict(pitch=1.3, decay=0.02)),
    "garage_drums": dict(base="909_drums", kick=dict(pitch=1.08, decay=0.09), snare=dict(pitch=1.3, decay=0.07),
                         hat=dict(pitch=1.18, decay=0.045), room=(0.03, 0.12)),
}


def _build_kit(name: str) -> dict[int, list[np.ndarray]]:
    rng = np.random.default_rng(sum(map(ord, name)))      # deterministic per kit
    spec_ = KIT_SPECS.get(name)
    base = spec_["base"] if spec_ else name
    kit = _raw_kit(base, rng)
    if spec_:
        for group, key in ((_KICKS, "kick"), (_SNARES, "snare"), (_HATS, "hat")):
            if spec_.get(key):
                for note in group:
                    kit[note] = [_vary(x, **spec_[key]) for x in kit[note]]
    if spec_:
        room_cfg = spec_.get("room")
        lofi_on = bool(spec_.get("lofi"))
    else:
        room_cfg = (0.045, 0.18) if name in ("live_drums", "disco_drums", "lofi_drums") else None
        lofi_on = name == "lofi_drums"
    return _to_stereo(kit, room_cfg, lofi_on)


def _raw_kit(name: str, rng) -> dict[int, list[np.ndarray]]:
    if name == "808_drums":
        kit = {
            KICK: [kick_808(rng)], SNARE: [snare_808(rng, v) for v in range(2)], RIM: [rim(rng)],
            CLAP: [clap(rng, v) for v in range(2)],
            CHH: [hat(rng, v, 0.03, "808") for v in range(3)], PHH: [hat(rng, 0, 0.05, "808")],
            OHH: [hat(rng, v, 0.3, "808") for v in range(2)],
            TOM_LO: [tom(rng, 0, 85)], TOM_MID: [tom(rng, 0, 125)], TOM_HI: [tom(rng, 0, 170)],
            CRASH: [crash(rng)], RIDE: [ride(rng)], RIDE_BELL: [ride(rng, bell=True)],
        }
    elif name in ("live_drums", "disco_drums", "lofi_drums"):
        disco = name == "disco_drums"
        kit = {
            KICK: [(kick_disco if disco else kick_live)(rng, v) for v in range(2)],
            SNARE: [snare_live(rng, v) for v in range(3)], RIM: [rim(rng)],
            CLAP: [clap(rng, v) for v in range(3)],
            CHH: [hat(rng, v, 0.028 + 0.004 * v, "live") for v in range(4)],
            PHH: [hat(rng, v, 0.045, "live") for v in range(2)],
            OHH: [hat(rng, v, 0.26 if disco else 0.34, "live") for v in range(2)],
            TOM_LO: [tom(rng, 0, 92)], TOM_MID: [tom(rng, 0, 138)], TOM_HI: [tom(rng, 0, 190)],
            CRASH: [crash(rng)], RIDE: [ride(rng, v) for v in range(2)], RIDE_BELL: [ride(rng, bell=True)],
        }
    else:  # 909_drums and anything unknown
        kit = {
            KICK: [kick_909(rng)], SNARE: [snare_909(rng, v) for v in range(2)], RIM: [rim(rng)],
            CLAP: [clap(rng, v) for v in range(2)],
            CHH: [hat(rng, v, 0.032) for v in range(3)], PHH: [hat(rng, 0, 0.05)],
            OHH: [hat(rng, v, 0.24) for v in range(2)],
            TOM_LO: [tom(rng, 0, 90)], TOM_MID: [tom(rng, 0, 130)], TOM_HI: [tom(rng, 0, 180)],
            CRASH: [crash(rng)], RIDE: [ride(rng)], RIDE_BELL: [ride(rng, bell=True)],
        }
    kit.update(_percussion(rng))
    return kit


def _to_stereo(kit: dict, room_cfg, lofi_on: bool) -> dict[int, list[np.ndarray]]:
    stereo: dict[int, list[np.ndarray]] = {}
    room = None
    if room_cfg:
        import pedalboard as pb
        room = pb.Pedalboard([pb.Reverb(room_size=room_cfg[1], damping=0.6, wet_level=room_cfg[0], dry_level=0.5,
                                        width=1.0)])
    lofi = None
    if lofi_on:
        import pedalboard as pb
        lofi = pb.Pedalboard([pb.Bitcrush(bit_depth=11), pb.LowpassFilter(cutoff_frequency_hz=5200),
                              pb.Distortion(drive_db=7), pb.Gain(gain_db=-5)])
    for note, variants in kit.items():
        gl, gr = pan_gains(_PAN.get(note, 0.0))
        outs = []
        for mono in variants:
            mono = np.asarray(mono, dtype=np.float64)
            st = np.stack((mono * gl, mono * gr)).astype(F32)
            if room is not None and note not in (KICK,):
                st = np.concatenate((st, np.zeros((2, int(SR * 0.35)), dtype=F32)), axis=1)
                st = room(st, SR)
            if lofi is not None:
                st = lofi(st, SR)
            n = min(st.shape[1], int(SR * 0.01))
            st[:, -n:] *= np.linspace(1.0, 0.0, n, dtype=F32)
            outs.append(np.ascontiguousarray(st, dtype=F32))
        stereo[note] = outs
    return stereo


_KITS: dict[str, dict] = {}
_KIT_LOCK = threading.Lock()
_KIT_LOCKS: dict[str, threading.Lock] = {}

PRESETS: dict[str, dict] = {
    "909_drums": {}, "808_drums": {}, "live_drums": {}, "disco_drums": {}, "lofi_drums": {},
    **{k: {} for k in KIT_SPECS},
    "tambourine": {"kit": "live_drums"}, "percussion": {"kit": "live_drums"},
}

META: dict[str, tuple[str, str]] = {
    "909_drums": ("Drums", "909 house techno classic drum machine"),
    "808_drums": ("Drums", "808 hip-hop electro boomy drum machine"),
    "live_drums": ("Drums", "acoustic live kit natural band"),
    "disco_drums": ("Drums", "disco funk tight dry 70s"),
    "lofi_drums": ("Drums", "lofi dusty crunchy chill"),
    "trap_drums": ("Drums", "trap 808 long kick crisp hats"),
    "techno_drums": ("Drums", "techno hard driving distorted kick"),
    "house_drums": ("Drums", "house round warm four-on-the-floor"),
    "dnb_drums": ("Drums", "drum and bass jungle tight crack breakbeat"),
    "rock_drums": ("Drums", "rock big room powerful"),
    "boom_bap": ("Drums", "boom bap 90s hip-hop dusty punchy"),
    "electro_drums": ("Drums", "electro synth-pop 80s short"),
    "minimal_drums": ("Drums", "minimal clicky micro tiny"),
    "garage_drums": ("Drums", "uk garage 2-step snappy skippy"),
    "tambourine": ("Percussion", "tambourine jingle shaker"),
    "percussion": ("Percussion", "congas bongos shaker cowbell latin"),
}


def get_kit(preset: str) -> dict:
    name = PRESETS.get(preset, {}).get("kit", preset if preset in PRESETS else "909_drums")
    kit = _KITS.get(name)
    if kit is None:
        with _KIT_LOCK:
            lock = _KIT_LOCKS.setdefault(name, threading.Lock())
        with lock:                      # one for each kit: nobody queues behind the warm-up, which builds them all
            kit = _KITS.get(name)
            if kit is None:
                kit = _KITS[name] = _build_kit(name)
    return kit


class DrumSynth(Instrument):
    engine = "drum_synth"
    MAX_VOICES = 24
    _CHOKE = {CHH: OHH, PHH: OHH}        # closed/pedal hat chokes the open hat

    def __init__(self, preset: str = "909_drums", patch=None, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        self.preset = preset
        self.kit = get_kit(preset)
        self._rr: dict[int, int] = {}
        self._voices: list[list] = []     # [sample, pos, gain, note, fade_left, fade_len]

    def note_on(self, pitch: int, velocity: int) -> None:
        note = pitch if pitch in self.kit else _ALIAS.get(pitch)
        if note is None or note not in self.kit:
            return
        variants = self.kit[note]
        i = self._rr.get(note, 0)
        self._rr[note] = (i + 1) % len(variants)
        choke = self._CHOKE.get(note)
        if choke is not None:
            for v in self._voices:
                if v[3] == choke and v[4] < 0:
                    v[4] = v[5] = 220        # ~5 ms fade
        if len(self._voices) >= self.MAX_VOICES:
            self._voices.pop(0)
        vn = max(1, min(127, velocity)) / 127.0
        self._voices.append([variants[i], 0, F32(vn ** 1.6), note, -1, 1])

    def note_off(self, pitch: int) -> None:
        pass

    def all_notes_off(self) -> None:
        for v in self._voices:
            if v[4] < 0:
                v[4] = v[5] = 2600           # ~60 ms fade so swapped-out kits never click

    def is_silent(self) -> bool:
        return not self._voices

    def render(self, n: int) -> np.ndarray:
        out = np.zeros((2, n), dtype=F32)
        if not self._voices:
            return out
        alive = []
        for v in self._voices:
            smp, pos, gain, _note, fade, fade_len = v
            m = min(n, smp.shape[1] - pos)
            if m <= 0:
                continue
            if fade >= 0:
                k = min(m, fade)
                if k > 0:
                    ramp = np.linspace(fade / fade_len, (fade - k) / fade_len, k, dtype=F32)
                    out[:, :k] += smp[:, pos:pos + k] * (gain * ramp)
                v[4] = fade - k
                v[1] = pos + k
                if v[4] > 0 and v[1] < smp.shape[1]:
                    alive.append(v)
                continue
            out[:, :m] += smp[:, pos:pos + m] * gain
            v[1] = pos + m
            if v[1] < smp.shape[1]:
                alive.append(v)
        self._voices = alive
        return out
