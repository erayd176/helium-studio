"""Virtual-analog polysynth: pads, strings, brass, leads, plucks, basses, textures.

Two PolyBLEP oscillators (saw / pulse / triangle / sine) with unison, pulse-width modulation,
ring modulation and FM between them, a sub oscillator and noise, then the shared per-voice
filter / envelope / LFO section from `subtractive.py`.
"""
from __future__ import annotations

import numpy as np

from backend.audio.dsp import TWO_PI, polyblep
from backend.audio.instruments.base import F32
from backend.audio.instruments.common import spec
from backend.audio.instruments.subtractive import (
    COMMON, COMMON_CHOICES, COMMON_RANGES, FILTER_SPECS, LFO_SPECS, VOICE_SPECS, FilteredPoly,
)
from backend.config import SAMPLE_RATE

SHAPES = ("saw", "pulse", "tri", "sine")

_BASE = dict(
    COMMON,
    osc1="saw", osc2=None, osc2_semi=0.0, osc2_fine=7.0, osc2_mix=0.5, pw=0.5, pwm_depth=0.0, pwm_rate=0.7,
    ring=0.0, fm=0.0,
)

RANGES = dict(
    COMMON_RANGES,
    osc2_semi=(-24.0, 24.0), osc2_fine=(-50.0, 50.0), osc2_mix=(0.0, 1.0), pw=(0.06, 0.94),
    pwm_depth=(0.0, 0.44), pwm_rate=(0.02, 12.0), ring=(0.0, 1.0), fm=(0.0, 4.0),
)
CHOICES = dict(COMMON_CHOICES, osc1=SHAPES, osc2=SHAPES + (None,))

SPECS = [
    spec("osc1", "Oscillator 1", choices=SHAPES),
    spec("osc2", "Oscillator 2", choices=SHAPES + ("none",)),
    spec("osc2_mix", "Osc 2 level", 0.0, 1.0),
    spec("osc2_semi", "Osc 2 pitch (semitones)", -24, 24, kind="int"),
    spec("pw", "Pulse width", 0.06, 0.94, hint="0.5 = square, lower = thinner"),
    spec("pwm_depth", "Pulse width motion", 0.0, 0.44, hint="the moving, chorus-like pulse sound"),
    spec("ring", "Ring mod", 0.0, 1.0, hint="metallic, bell-like"),
    spec("fm", "FM (osc 2 bends osc 1)", 0.0, 4.0),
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


# ---------------------------------------------------------------- pads
_add("disco_pad", "Pads", "warm lush disco classic", osc1="saw", osc2="saw", osc2_fine=9, unison=5, spread=0.85,
     fenv_oct=0.7, f_att=0.3, f_dec=1.4, f_sus=0.55, lfo_rate=0.22, lfo_cutoff=0.12, attack=0.16, decay=0.9,
     sustain=0.85, release=0.5, cutoff=0.6, resonance=0.12, detune=0.3)
_add("warm_pad", "Pads", "warm soft slow", osc1="saw", osc2="tri", osc2_semi=-12, osc2_mix=0.45, unison=4, spread=0.8,
     fenv_oct=0.5, f_att=0.6, f_dec=2.0, f_sus=0.6, lfo_rate=0.12, lfo_cutoff=0.18, attack=0.45, decay=1.2,
     sustain=0.9, release=1.1, cutoff=0.5, resonance=0.1, detune=0.25)
_add("pwm_pad", "Pads", "moving chorus vintage juno", osc1="pulse", osc2="pulse", osc2_fine=5, osc2_mix=0.5, pw=0.5,
     pwm_depth=0.34, pwm_rate=0.42, unison=2, spread=0.9, sub=0.25, fenv_oct=0.4, f_att=0.5, f_dec=1.6, f_sus=0.6,
     attack=0.3, decay=1.0, sustain=0.9, release=0.9, cutoff=0.55, resonance=0.1, detune=0.12)
_add("dark_pad", "Pads", "dark deep cinematic", osc1="saw", osc2="pulse", osc2_semi=-12, osc2_mix=0.5, pw=0.4,
     pwm_depth=0.2, pwm_rate=0.15, unison=4, spread=0.9, fenv_oct=0.9, f_att=1.8, f_dec=3.0, f_sus=0.4,
     lfo_rate=0.07, lfo_cutoff=0.35, attack=1.1, decay=2.0, sustain=0.85, release=2.2, cutoff=0.32, resonance=0.22,
     detune=0.3)
_add("glass_pad", "Pads", "airy bright thin shimmer", osc1="pulse", osc2="saw", osc2_semi=12, osc2_mix=0.5, pw=0.3,
     pwm_depth=0.2, pwm_rate=0.3, unison=5, spread=1.0, filter_mode="hp", fenv_oct=-0.8, f_att=0.8, f_dec=2.0,
     f_sus=0.5, keytrack=0.6, lfo_rate=0.18, lfo_cutoff=0.3, attack=0.6, decay=1.5, sustain=0.8, release=1.6,
     cutoff=0.52, resonance=0.18, detune=0.34)
_add("sweep_pad", "Pads", "moving filter sweep evolving", osc1="saw", osc2="saw", osc2_fine=11, unison=5, spread=0.9,
     lfo_shape="triangle", lfo_sync=16.0, lfo_cutoff=1.7, attack=0.25, decay=1.0, sustain=0.9, release=0.9,
     cutoff=0.47, resonance=0.42, detune=0.3)
_add("hollow_pad", "Pads", "hollow nasal woody", osc1="pulse", osc2="tri", osc2_semi=12, osc2_mix=0.35, pw=0.5,
     unison=3, spread=0.8, filter_mode="bp", fenv_oct=0.6, f_att=0.9, f_dec=2.2, f_sus=0.5, keytrack=0.7,
     lfo_rate=0.1, lfo_cutoff=0.4, attack=0.5, decay=1.2, sustain=0.9, release=1.2, cutoff=0.5, resonance=0.25,
     detune=0.2, level=1.7)
_add("ambient_wash", "Pads", "ambient breath noise slow", osc1="tri", osc2="saw", osc2_semi=7, osc2_mix=0.3,
     unison=5, spread=1.0, noise=0.22, fenv_oct=1.2, f_att=2.5, f_dec=4.0, f_sus=0.5, lfo_rate=0.05, lfo_cutoff=0.5,
     attack=1.8, decay=3.0, sustain=0.8, release=3.0, cutoff=0.42, resonance=0.3, detune=0.4)
_add("oberheim_pad", "Pads", "fat brassy 80s", osc1="saw", osc2="saw", osc2_fine=14, osc2_mix=0.5, unison=2,
     spread=1.0, filter_mode="lp12", fenv_oct=1.4, f_att=0.25, f_dec=1.2, f_sus=0.5, attack=0.12, decay=1.0,
     sustain=0.85, release=0.7, cutoff=0.5, resonance=0.2, detune=0.5, drift=9.0)
_add("fifth_pad", "Pads", "open fifths epic", osc1="saw", osc2="saw", osc2_semi=7, osc2_mix=0.45, unison=5,
     spread=0.9, fenv_oct=0.8, f_att=0.5, f_dec=1.8, f_sus=0.5, lfo_rate=0.15, lfo_cutoff=0.15, attack=0.3,
     decay=1.2, sustain=0.85, release=1.0, cutoff=0.55, resonance=0.12, detune=0.28)
_add("tremolo_pad", "Pads", "pulsing rhythmic synced", osc1="saw", osc2="pulse", osc2_mix=0.4, pw=0.35, unison=4,
     spread=0.9, lfo_shape="square", lfo_sync=0.5, lfo_amp=0.85, attack=0.05, decay=0.8, sustain=0.9, release=0.5,
     cutoff=0.6, resonance=0.15, detune=0.3)

# ---------------------------------------------------------------- strings / brass / keys
_add("string_machine", "Strings & Choir", "solina ensemble vintage", osc1="saw", osc2="pulse", osc2_semi=12,
     osc2_mix=0.3, pw=0.35, pwm_depth=0.15, pwm_rate=0.9, unison=7, spread=1.0, attack=0.1, decay=0.6, sustain=0.9,
     release=0.45, cutoff=0.72, resonance=0.05, detune=0.38)
_add("tape_strings", "Strings & Choir", "mellotron wobbly lofi", osc1="saw", osc2="saw", osc2_semi=12, osc2_mix=0.2,
     unison=5, spread=0.7, filter_mode="lp12", lfo_rate=5.6, lfo_pitch=7.0, vib_cents=5.0, vib_rate=0.8, drift=14.0,
     noise=0.03, attack=0.07, decay=0.8, sustain=0.85, release=0.35, cutoff=0.58, resonance=0.1, detune=0.3)
_add("supersaw", "Leads", "trance big wide anthem", osc1="saw", osc2="saw", osc2_semi=12, osc2_mix=0.25, unison=7,
     spread=1.0, fenv_oct=0.6, f_dec=0.5, f_sus=0.5, attack=0.008, decay=0.4, sustain=0.8, release=0.3, cutoff=0.82,
     resonance=0.1, detune=0.42)
_add("brass_stab", "Brass & Winds", "synth brass punchy funk", osc1="saw", osc2="saw", osc2_fine=6, unison=3,
     spread=0.5, fenv_oct=2.6, f_att=0.035, f_dec=0.3, f_sus=0.35, attack=0.02, decay=0.3, sustain=0.7, release=0.14,
     cutoff=0.42, resonance=0.18, detune=0.2)
_add("analog_brass", "Brass & Winds", "slow swell fanfare 80s", osc1="saw", osc2="saw", osc2_fine=8, unison=2,
     spread=0.7, filter_mode="lp12", fenv_oct=2.4, f_att=0.16, f_dec=0.9, f_sus=0.55, vib_cents=6.0, attack=0.07,
     decay=0.6, sustain=0.85, release=0.3, cutoff=0.38, resonance=0.15, detune=0.26, drift=7.0)
_add("pwm_keys", "Keys", "synth keys bright", osc1="pulse", osc2="saw", osc2_mix=0.3, pw=0.3, pwm_depth=0.12,
     unison=3, spread=0.6, fenv_oct=1.6, f_dec=0.35, f_sus=0.25, attack=0.005, decay=0.5, sustain=0.5, release=0.25,
     cutoff=0.5, resonance=0.15, detune=0.18)
_add("poly_keys", "Keys", "soft analog keys mellow", osc1="tri", osc2="saw", osc2_mix=0.35, unison=2, spread=0.6,
     filter_mode="lp12", fenv_oct=1.8, f_dec=0.5, f_sus=0.2, attack=0.004, decay=0.8, sustain=0.35, release=0.4,
     cutoff=0.45, resonance=0.1, detune=0.14)
_add("synth_clav", "Keys", "funky nasal sharp", osc1="pulse", osc2="pulse", osc2_semi=12, osc2_mix=0.3, pw=0.16,
     filter_mode="bp", fenv_oct=2.6, f_dec=0.14, f_sus=0.1, keytrack=0.7, attack=0.002, decay=0.3, sustain=0.2,
     release=0.08, cutoff=0.5, resonance=0.3, detune=0.05, level=1.8)
_add("synth_stab", "Plucks & Arps", "stab chord house", osc1="saw", osc2="saw", osc2_semi=7, osc2_mix=0.35, unison=4,
     spread=0.8, fenv_oct=2.2, f_dec=0.16, f_sus=0.1, attack=0.003, decay=0.25, sustain=0.2, release=0.18,
     cutoff=0.45, resonance=0.2, detune=0.28)
_add("rave_stab", "Plucks & Arps", "rave 90s hoover hard", osc1="saw", osc2="pulse", osc2_semi=-12, osc2_mix=0.5,
     pw=0.4, pwm_depth=0.3, pwm_rate=3.2, unison=7, spread=1.0, fenv_oct=1.6, f_dec=0.3, f_sus=0.4, drive=0.35,
     attack=0.004, decay=0.35, sustain=0.6, release=0.16, cutoff=0.62, resonance=0.2, detune=0.6)

# ---------------------------------------------------------------- leads
_add("lead_saw", "Leads", "classic mono cutting", osc1="saw", osc2="pulse", osc2_fine=5, osc2_mix=0.4, unison=3,
     spread=0.4, mono=True, glide=0.045, vib_cents=9, fenv_oct=1.2, f_dec=0.4, f_sus=0.5, attack=0.004, decay=0.3,
     sustain=0.8, release=0.16, cutoff=0.7, resonance=0.28, detune=0.2)
_add("lead_square", "Leads", "hollow mono retro", osc1="pulse", pw=0.5, osc2="pulse", osc2_semi=12, osc2_mix=0.2,
     unison=2, spread=0.3, mono=True, glide=0.03, vib_cents=10, attack=0.004, decay=0.2, sustain=0.85, release=0.14,
     cutoff=0.74, resonance=0.2, detune=0.1)
_add("chip_lead", "Leads", "8bit chiptune game", osc1="pulse", pw=0.25, unison=1, mono=True, vib_cents=6, drift=0.0,
     attack=0.002, decay=0.1, sustain=0.8, release=0.06, cutoff=1.0, resonance=0.0, detune=0.0, level=0.6)
_add("soft_lead", "Leads", "gentle round flute-like", osc1="tri", osc2="sine", osc2_semi=12, osc2_mix=0.25, unison=2,
     spread=0.4, mono=True, glide=0.06, vib_cents=12, attack=0.02, decay=0.3, sustain=0.85, release=0.3, cutoff=0.8,
     resonance=0.05, detune=0.12)
_add("whistle_lead", "Leads", "whistle pure breathy", osc1="sine", osc2="tri", osc2_mix=0.12, noise=0.05, mono=True,
     glide=0.05, vib_cents=16, vib_rate=5.8, filter_mode="bp", keytrack=1.0, attack=0.04, decay=0.2, sustain=0.9,
     release=0.2, cutoff=0.62, resonance=0.35, detune=0.0, level=2.2)
_add("talk_lead", "Leads", "vowel wah talking funk", osc1="saw", osc2="pulse", osc2_mix=0.4, pw=0.3, unison=2,
     spread=0.3, mono=True, glide=0.05, filter_mode="bp", fenv_oct=2.6, f_att=0.09, f_dec=0.5, f_sus=0.3,
     keytrack=0.2, vib_cents=8, attack=0.005, decay=0.3, sustain=0.85, release=0.15, cutoff=0.42, resonance=0.62,
     detune=0.15, level=1.6)
_add("trance_lead", "Leads", "big poly anthem bright", osc1="saw", osc2="saw", osc2_semi=12, osc2_mix=0.3, unison=7,
     spread=1.0, fenv_oct=1.2, f_dec=0.3, f_sus=0.5, attack=0.004, decay=0.3, sustain=0.75, release=0.25,
     cutoff=0.78, resonance=0.15, detune=0.5)
_add("theremin", "Leads", "eerie sliding sci-fi", osc1="sine", osc2="tri", osc2_mix=0.15, mono=True, glide=0.14,
     vib_cents=22, vib_rate=5.2, drift=0.0, attack=0.06, decay=0.3, sustain=0.95, release=0.25, cutoff=0.8,
     resonance=0.0, detune=0.0, level=1.4)
_add("fifth_lead", "Leads", "power fifths rock", osc1="saw", osc2="saw", osc2_semi=7, osc2_mix=0.45, unison=3,
     spread=0.5, mono=True, glide=0.035, vib_cents=8, fenv_oct=1.0, f_dec=0.4, f_sus=0.5, drive=0.3, attack=0.004,
     decay=0.3, sustain=0.85, release=0.18, cutoff=0.68, resonance=0.2, detune=0.25)
_add("ring_lead", "Leads", "metallic strange clangy", osc1="sine", osc2="tri", osc2_semi=19, osc2_mix=0.0, ring=0.85,
     unison=2, spread=0.5, mono=True, glide=0.04, vib_cents=6, attack=0.004, decay=0.4, sustain=0.7, release=0.2,
     cutoff=0.85, resonance=0.1, detune=0.1, level=1.5)
_add("acid_lead", "Leads", "squelchy resonant 303", osc1="pulse", pw=0.5, mono=True, glide=0.06, fenv_oct=3.0,
     f_dec=0.18, f_sus=0.05, keytrack=0.5, drive=0.45, attack=0.002, decay=0.25, sustain=0.6, release=0.08,
     cutoff=0.42, resonance=0.82, detune=0.0)

# ---------------------------------------------------------------- plucks / arps
_add("pluck", "Plucks & Arps", "short bright synth pluck", osc1="saw", osc2="pulse", osc2_mix=0.35, unison=2,
     spread=0.5, fenv_oct=3.4, f_dec=0.09, f_sus=0.0, attack=0.002, decay=0.28, sustain=0.0, release=0.2,
     cutoff=0.36, resonance=0.25, detune=0.15)
_add("sparkle_arp", "Plucks & Arps", "sparkly glittery high", osc1="saw", osc2="tri", osc2_semi=12, osc2_mix=0.5,
     unison=3, spread=0.9, fenv_oct=2.6, f_dec=0.12, f_sus=0.1, keytrack=0.5, attack=0.002, decay=0.22, sustain=0.08,
     release=0.28, cutoff=0.55, resonance=0.22, detune=0.22)
_add("analog_pluck", "Plucks & Arps", "round warm pluck", osc1="pulse", osc2="saw", osc2_mix=0.3, pw=0.42, unison=2,
     spread=0.5, filter_mode="lp12", fenv_oct=3.0, f_dec=0.16, f_sus=0.0, attack=0.002, decay=0.4, sustain=0.0,
     release=0.3, cutoff=0.3, resonance=0.3, detune=0.12)
_add("bell_pluck", "Plucks & Arps", "glassy fm bell-like", osc1="sine", osc2="sine", osc2_semi=19, osc2_fine=3,
     osc2_mix=0.0, fm=1.6, unison=2, spread=0.7, fenv_oct=1.5, f_dec=0.3, attack=0.002, decay=0.9, sustain=0.0,
     release=0.7, cutoff=0.8, resonance=0.05, detune=0.1, level=1.3)
_add("trance_pluck", "Plucks & Arps", "wide supersaw pluck", osc1="saw", osc2="saw", osc2_semi=12, osc2_mix=0.3,
     unison=7, spread=1.0, fenv_oct=3.6, f_dec=0.12, f_sus=0.05, attack=0.002, decay=0.3, sustain=0.05, release=0.3,
     cutoff=0.4, resonance=0.2, detune=0.4)
_add("dark_pluck", "Plucks & Arps", "muted dull deep", osc1="saw", osc2="tri", osc2_semi=-12, osc2_mix=0.4,
     filter_mode="lp24", fenv_oct=2.2, f_dec=0.07, f_sus=0.0, attack=0.002, decay=0.22, sustain=0.0, release=0.15,
     cutoff=0.24, resonance=0.35, detune=0.1, level=1.3)
_add("sync_sequence", "Plucks & Arps", "sequencer random filter berlin", osc1="saw", osc2="pulse", osc2_semi=-12,
     osc2_mix=0.4, pw=0.3, lfo_shape="random", lfo_sync=0.25, lfo_cutoff=1.6, fenv_oct=1.6, f_dec=0.1, f_sus=0.0,
     attack=0.002, decay=0.2, sustain=0.1, release=0.12, cutoff=0.4, resonance=0.5, detune=0.1)

# ---------------------------------------------------------------- basses
_add("synth_bass", "Basses", "punchy all-round", osc1="saw", osc2="pulse", osc2_mix=0.45, sub=0.5, unison=1,
     mono=True, fenv_oct=2.3, f_dec=0.17, f_sus=0.15, keytrack=0.4, drive=0.25, attack=0.003, decay=0.3, sustain=0.6,
     release=0.07, cutoff=0.4, resonance=0.24, detune=0.0)
_add("sub_bass", "Basses", "deep sine 808-ish", osc1="sine", osc2="tri", osc2_mix=0.25, sub=0.0, mono=True,
     glide=0.02, drive=0.35, keytrack=0.2, drift=0.0, attack=0.006, decay=0.3, sustain=0.9, release=0.1, cutoff=0.36,
     resonance=0.0, detune=0.0)
_add("acid_bass", "Basses", "303 squelch resonant", osc1="saw", mono=True, glide=0.055, fenv_oct=3.3, f_dec=0.13,
     f_sus=0.0, keytrack=0.5, drive=0.5, attack=0.002, decay=0.22, sustain=0.5, release=0.05, cutoff=0.36,
     resonance=0.85, detune=0.0)
_add("reese_bass", "Basses", "dnb detuned growling", osc1="saw", osc2="saw", osc2_fine=22, osc2_mix=0.5, unison=3,
     spread=0.35, mono=True, glide=0.03, lfo_rate=0.3, lfo_cutoff=0.5, drive=0.3, attack=0.01, decay=0.4,
     sustain=0.9, release=0.12, cutoff=0.38, resonance=0.2, detune=0.35)
_add("moog_bass", "Basses", "fat round analog", osc1="pulse", pw=0.45, osc2="saw", osc2_semi=-12, osc2_mix=0.5,
     mono=True, glide=0.02, fenv_oct=1.9, f_dec=0.22, f_sus=0.2, drive=0.3, attack=0.003, decay=0.3, sustain=0.7,
     release=0.08, cutoff=0.37, resonance=0.3, detune=0.0)
_add("wobble_bass", "Basses", "dubstep wobble synced", osc1="saw", osc2="pulse", osc2_semi=-12, osc2_mix=0.5,
     mono=True, lfo_shape="sine", lfo_sync=0.5, lfo_cutoff=2.4, drive=0.5, attack=0.005, decay=0.3, sustain=0.9,
     release=0.08, cutoff=0.4, resonance=0.55, detune=0.0)
_add("pulse_bass", "Basses", "pwm hollow 80s", osc1="pulse", osc2="pulse", osc2_semi=-12, osc2_mix=0.4, pw=0.4,
     pwm_depth=0.28, pwm_rate=1.1, mono=True, fenv_oct=1.6, f_dec=0.25, f_sus=0.3, drive=0.2, attack=0.003,
     decay=0.3, sustain=0.75, release=0.08, cutoff=0.42, resonance=0.2, detune=0.0)
_add("rubber_bass", "Basses", "bouncy short funky", osc1="tri", osc2="pulse", osc2_mix=0.35, pw=0.3, mono=True,
     glide=0.015, fenv_oct=3.0, f_dec=0.08, f_sus=0.0, keytrack=0.5, attack=0.002, decay=0.18, sustain=0.25,
     release=0.06, cutoff=0.34, resonance=0.45, detune=0.0, level=1.3)
_add("fm_growl", "Basses", "growl aggressive metallic", osc1="sine", osc2="sine", osc2_semi=12, osc2_mix=0.0,
     fm=2.4, mono=True, glide=0.03, lfo_shape="triangle", lfo_sync=1.0, lfo_cutoff=1.2, drive=0.6, attack=0.004,
     decay=0.3, sustain=0.9, release=0.08, cutoff=0.5, resonance=0.35, detune=0.0)
_add("deep_house_bass", "Basses", "round organ-like deep", osc1="sine", osc2="tri", osc2_semi=12, osc2_mix=0.3,
     mono=True, fenv_oct=1.0, f_dec=0.12, drive=0.2, drift=0.0, attack=0.003, decay=0.25, sustain=0.5, release=0.1,
     cutoff=0.45, resonance=0.1, detune=0.0, level=1.2)
_add("neuro_bass", "Basses", "neuro talking moving dnb", osc1="saw", osc2="pulse", osc2_fine=17, osc2_mix=0.5,
     pw=0.35, unison=3, spread=0.4, mono=True, glide=0.04, filter_mode="bp", lfo_shape="triangle", lfo_sync=0.75,
     lfo_cutoff=2.2, drive=0.7, attack=0.004, decay=0.3, sustain=0.9, release=0.1, cutoff=0.45, resonance=0.6,
     detune=0.3, level=1.5)
_add("unison_bass", "Basses", "wide trance offbeat", osc1="saw", osc2="saw", osc2_semi=-12, osc2_mix=0.4, unison=5,
     spread=0.6, mono=True, fenv_oct=2.0, f_dec=0.14, f_sus=0.2, drive=0.2, attack=0.003, decay=0.25, sustain=0.6,
     release=0.08, cutoff=0.45, resonance=0.2, detune=0.3)
_add("garage_bass", "Basses", "uk garage sliding square", osc1="pulse", pw=0.5, osc2="sine", osc2_semi=-12,
     osc2_mix=0.5, mono=True, glide=0.09, fenv_oct=0.8, f_dec=0.3, f_sus=0.4, drive=0.25, attack=0.004, decay=0.3,
     sustain=0.85, release=0.1, cutoff=0.34, resonance=0.25, detune=0.0)
_add("long_808", "Basses", "808 trap long boomy", osc1="sine", osc2="tri", osc2_mix=0.1, mono=True, glide=0.07,
     drive=0.55, keytrack=0.1, drift=0.0, attack=0.003, decay=1.6, sustain=0.35, release=0.3, cutoff=0.42,
     resonance=0.0, detune=0.0)

# ---------------------------------------------------------------- textures / fx
_add("wind", "Textures & FX", "noise wind breath atmosphere", osc1="sine", osc2=None, noise=1.0, unison=1,
     filter_mode="bp", lfo_rate=0.13, lfo_cutoff=1.3, keytrack=1.0, attack=0.9, decay=1.0, sustain=0.9, release=1.6,
     cutoff=0.6, resonance=0.55, detune=0.0, level=0.9)
_add("computer", "Textures & FX", "random bleeps sci-fi sample-and-hold", osc1="pulse", pw=0.3, mono=True,
     lfo_shape="random", lfo_sync=0.25, lfo_cutoff=2.6, lfo_pitch=700.0, attack=0.002, decay=0.2, sustain=0.8,
     release=0.08, cutoff=0.45, resonance=0.6, detune=0.0)
_add("siren", "Textures & FX", "siren rise fall dub", osc1="tri", osc2="saw", osc2_mix=0.2, mono=True,
     lfo_shape="triangle", lfo_sync=4.0, lfo_pitch=700.0, attack=0.02, decay=0.3, sustain=0.9, release=0.3,
     cutoff=0.7, resonance=0.2, detune=0.0)
_add("noise_sweep", "Textures & FX", "riser sweep whoosh synced", osc1="sine", osc2=None, noise=1.0,
     filter_mode="bp", lfo_shape="ramp", lfo_sync=16.0, lfo_cutoff=3.0, keytrack=0.0, attack=0.2, decay=1.0,
     sustain=1.0, release=0.6, cutoff=0.55, resonance=0.5, detune=0.0, level=0.8)
_add("drone", "Textures & FX", "drone dark low sustained", osc1="saw", osc2="pulse", osc2_semi=-12, osc2_fine=4,
     osc2_mix=0.5, pwm_depth=0.3, pwm_rate=0.09, unison=5, spread=1.0, sub=0.4, ring=0.2, lfo_rate=0.04,
     lfo_cutoff=0.8, attack=2.5, decay=3.0, sustain=1.0, release=3.5, cutoff=0.34, resonance=0.4, detune=0.45,
     drift=12.0)


def _wave(kind: str, ph: np.ndarray, dt, pw) -> np.ndarray:
    if kind == "saw":
        return 2.0 * ph - 1.0 - polyblep(ph, dt)
    if kind in ("pulse", "square"):
        ph2 = ph + (1.0 - pw)
        ph2 -= np.floor(ph2)
        return np.where(ph < pw, F32(1.0), F32(-1.0)) + polyblep(ph, dt) - polyblep(ph2, dt)
    if kind == "tri":
        return 4.0 * np.abs(ph - 0.5) - 1.0
    return np.sin(TWO_PI * ph)


class PolySynth(FilteredPoly):
    engine = "poly_synth"
    RANGES = RANGES
    CHOICES = CHOICES

    def __init__(self, preset: str = "disco_pad", patch=None, sr: int = SAMPLE_RATE):
        base = PRESETS.get(preset) or PRESETS["disco_pad"]
        self._pwm_ph = 0.0
        super().__init__(base, preset, patch, sr)
        V, U = self.vb.n, self.U
        self.ph1 = self._rng.random((V, U))
        self.ph2 = self._rng.random((V, U))

    def _derive_osc(self) -> None:
        p = self.p
        self.det2 = 2.0 ** ((self._det_cents * 1.07 + p["osc2_fine"] + 100.0 * p["osc2_semi"]) / 1200.0)
        self.gl32 = self.gl.astype(F32)
        self.gr32 = self.gr.astype(F32)

    def _phases(self, store: np.ndarray, idx: np.ndarray, inc: np.ndarray, pm, n: int):
        if pm is None:
            dt = inc[:, :, None]
            ph = store[idx][:, :, None] + dt * self._ramp1[:n]
        else:
            dt = inc[:, :, None] * pm[:, None, :]
            ph = store[idx][:, :, None] + np.cumsum(dt, axis=2)
        ph -= np.floor(ph)
        store[idx] = ph[:, :, -1]
        return ph.astype(F32), dt.astype(F32)

    def _oscillators(self, idx, f, pm, lfo, n):
        p = self.p
        sr = self.sr
        pw = p["pw"]
        timbre = p["lfo_timbre"] if lfo is not None else 0.0
        if p["pwm_depth"] > 0 or timbre > 0:
            t = self._pwm_ph + self._ar[:n] * (p["pwm_rate"] / sr)
            pwa = pw + p["pwm_depth"] * np.sin(TWO_PI * t)
            self._pwm_ph = float((t[-1] + p["pwm_rate"] / sr) % 1.0)
            if timbre > 0:
                pwa = pwa + 0.4 * timbre * lfo
            pw = np.clip(pwa, 0.06, 0.94).astype(F32)
        w2 = None
        if p["osc2"]:
            inc2 = (f[:, None] * self.det2[None, :]) / sr
            ph, dt = self._phases(self.ph2, idx, inc2, pm, n)
            w2 = _wave(p["osc2"], ph, dt, pw)
        inc1 = (f[:, None] * self.det[None, :]) / sr
        ph, dt = self._phases(self.ph1, idx, inc1, pm, n)
        if w2 is not None and p["fm"] > 0:
            ph = ph + F32(p["fm"] * 0.5) * w2
            ph -= np.floor(ph)
        w = _wave(p["osc1"], ph, dt, pw)
        if w2 is not None:
            ring = p["ring"]
            if ring > 0:
                w = w * F32(1.0 - ring) + (w * w2) * F32(ring)
            mix2 = p["osc2_mix"]
            if mix2 > 0:
                w = w * F32(1.0 - mix2) + w2 * F32(mix2)
        left = np.tensordot(self.gl32, w, axes=([0], [1]))                   # (A, n)
        right = np.tensordot(self.gr32, w, axes=([0], [1]))
        return left, right
