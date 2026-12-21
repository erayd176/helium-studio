"""Plucked strings by physical modelling: guitars, basses, harp, koto, banjo, harpsichord.

Each sounding string is a delay line one period long that feeds back into itself through a
tiny loss filter (extended Karplus-Strong). The pluck is what gets loaded into the line:
a soft triangular displacement for a fingertip, a noise burst for a pick, both shaped by where
along the string it is plucked. Nothing is sampled, so every note is a little different, and
brightness, damping, pick position and palm muting are real parameters instead of filters on
top of a recording.

After the strings: an acoustic body (a few resonances) or an electric pickup followed by an
amp and speaker cabinet for crunch, lead and fuzz tones.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal

from backend.audio import kernels
from backend.audio.dsp import highpass_sos, lowpass_sos, midi_to_hz, peak_sos, shelf_sos
from backend.audio.instruments.base import F32, Instrument, vel_gain
from backend.audio.instruments.common import effective, spec
from backend.config import SAMPLE_RATE

F64 = np.float64
BL = 2048                       # delay line length: enough for the lowest bass note

# body = list of (kind, Hz, dB, Q)
BODIES: dict[str, list[tuple]] = {
    "none": [],
    "nylon": [("hp", 70, 0, 0.7), ("peak", 105, 6.0, 3.0), ("peak", 210, 4.5, 3.0), ("peak", 420, 2.0, 2.0),
              ("hs", 4500, -5.0, 0)],
    "steel": [("hp", 75, 0, 0.7), ("peak", 110, 5.0, 3.0), ("peak", 220, 3.5, 3.0), ("peak", 2600, 3.0, 1.2),
              ("hs", 7000, 2.5, 0)],
    "jazz": [("hp", 70, 0, 0.7), ("peak", 180, 4.0, 2.0), ("peak", 600, 2.0, 1.2), ("lp", 3200, 0, 0.7)],
    "banjo": [("hp", 180, 0, 0.7), ("peak", 620, 7.0, 2.5), ("peak", 1400, 6.0, 2.5), ("peak", 2900, 4.0, 2.0)],
    "harp": [("hp", 50, 0, 0.7), ("peak", 160, 3.5, 1.5), ("peak", 320, 2.5, 2.0), ("hs", 5000, -3.0, 0)],
    "koto": [("hp", 110, 0, 0.7), ("peak", 420, 4.5, 2.5), ("peak", 1100, 5.0, 2.5), ("peak", 3300, 3.5, 2.0)],
    "small": [("hp", 150, 0, 0.7), ("peak", 330, 5.5, 3.0), ("peak", 700, 4.0, 2.5), ("peak", 2400, 2.5, 1.5)],
    "bass": [("hp", 32, 0, 0.7), ("peak", 80, 3.5, 1.4), ("peak", 800, 2.0, 1.0), ("lp", 4200, 0, 0.7)],
    "upright": [("hp", 32, 0, 0.7), ("peak", 95, 5.0, 2.0), ("peak", 190, 4.0, 2.5), ("peak", 900, 2.5, 1.5),
                ("lp", 2800, 0, 0.7)],
    "harpsichord": [("hp", 60, 0, 0.7), ("peak", 240, 3.0, 2.0), ("peak", 1900, 4.0, 1.5), ("hs", 6000, 4.0, 0)],
}
# amp = (pre-gain range, asymmetry, cabinet low-pass Hz, presence dB)
AMPS: dict[str, tuple] = {
    "none": (0.0, 0.0, 0.0, 0.0),
    "clean": (1.5, 0.05, 5200.0, 2.0),
    "crunch": (9.0, 0.12, 4800.0, 3.0),
    "lead": (40.0, 0.18, 4300.0, 4.0),
    "fuzz": (140.0, 0.3, 3600.0, 1.0),
}

_BASE = dict(
    strings=1, course_detune=6.0, course_octave=False, voices=10,
    pick_pos=0.14, pick_hard=0.6, pick_noise=0.6, vel_bright=0.5, damp=0.0, ring=1.0,
    body="steel", pickup=0.0, pickup_pos=0.16, amp="none", gain=0.3, spread=0.3, level=1.0,
    attack=0.002, decay=0.6, sustain=0.0, release=0.25, cutoff=0.7, resonance=0.6, detune=0.1,
)
RANGES = dict(
    strings=(1, 2), course_detune=(0.0, 30.0), voices=(1, 16), pick_pos=(0.03, 0.5), pick_hard=(0.0, 1.0),
    pick_noise=(0.0, 1.0), vel_bright=(0.0, 1.0), damp=(0.0, 1.0), ring=(0.1, 3.0), pickup=(0.0, 1.0),
    pickup_pos=(0.04, 0.45), gain=(0.0, 1.0), spread=(0.0, 1.0), level=(0.05, 3.0),
)
CHOICES = dict(body=tuple(BODIES), amp=tuple(AMPS))
STRUCTURAL = ("strings", "voices")

SPECS = [
    spec("pick_pos", "Pluck position", 0.03, 0.5, hint="near the bridge = thin and twangy, middle = round"),
    spec("pick_hard", "Pick hardness", 0.0, 1.0),
    spec("pick_noise", "Pick or finger", 0.0, 1.0, hint="0 = soft fingertip, 1 = hard pick"),
    spec("damp", "Palm mute", 0.0, 1.0),
    spec("ring", "Sustain length", 0.1, 3.0),
    spec("body", "Body", choices=tuple(BODIES)),
    spec("pickup", "Pickup amount", 0.0, 1.0, hint="electric-guitar pickup tone"),
    spec("pickup_pos", "Pickup position", 0.04, 0.45, hint="small = bridge (bright), large = neck (warm)"),
    spec("amp", "Amp", choices=tuple(AMPS)),
    spec("gain", "Amp gain", 0.0, 1.0),
    spec("strings", "Double strings (12-string)", 1, 2, kind="int"),
    spec("spread", "Stereo spread", 0.0, 1.0),
]
KNOBS = dict(decay="Ring time", release="Damping time", cutoff="Brightness", resonance="Body resonance",
             detune="String detune")

PRESETS: dict[str, dict] = {}
META: dict[str, tuple[str, str]] = {}


def _add(name: str, cat: str, tags: str, **kw) -> None:
    d = dict(_BASE)
    d.update(kw)
    PRESETS[name] = d
    META[name] = (cat, tags)


# ---- acoustic guitars
_add("nylon_guitar", "Guitars", "classical spanish soft warm acoustic", body="nylon", pick_pos=0.2, pick_hard=0.35,
     pick_noise=0.22, decay=0.5, release=0.3, cutoff=0.55, resonance=0.7)
_add("steel_guitar", "Guitars", "acoustic folk strum bright", body="steel", pick_pos=0.13, pick_hard=0.7,
     pick_noise=0.7, decay=0.7, release=0.3, cutoff=0.78, resonance=0.65)
_add("fingerstyle_guitar", "Guitars", "acoustic gentle fingerpicking intimate", body="steel", pick_pos=0.22,
     pick_hard=0.3, pick_noise=0.3, decay=0.65, release=0.4, cutoff=0.62, resonance=0.75)
_add("twelve_string", "Guitars", "12-string shimmering jangly chorus", body="steel", strings=2, course_octave=True,
     course_detune=7.0, pick_pos=0.12, pick_hard=0.75, pick_noise=0.75, decay=0.75, release=0.3, cutoff=0.82,
     resonance=0.6, level=0.8)
_add("muted_acoustic", "Guitars", "palm mute percussive acoustic", body="steel", damp=0.6, pick_pos=0.1,
     pick_hard=0.75, pick_noise=0.7, decay=0.5, release=0.1, cutoff=0.7, resonance=0.8, level=1.5)
# ---- electric guitars
_add("clean_electric", "Guitars", "electric clean strat glassy", body="none", pickup=0.75, pickup_pos=0.22,
     amp="clean", gain=0.3, pick_pos=0.14, pick_hard=0.65, pick_noise=0.6, decay=0.8, release=0.25, cutoff=0.75,
     resonance=0.3)
_add("funk_guitar", "Guitars", "funk chops bright skank nile", body="none", pickup=0.9, pickup_pos=0.09, amp="clean",
     gain=0.45, pick_pos=0.09, pick_hard=0.9, pick_noise=0.8, decay=0.5, release=0.07, cutoff=0.88, resonance=0.2)
_add("jazz_guitar", "Guitars", "jazz hollow warm mellow", body="jazz", pickup=0.5, pickup_pos=0.3, amp="clean",
     gain=0.2, pick_pos=0.25, pick_hard=0.3, pick_noise=0.35, decay=0.55, release=0.2, cutoff=0.42, resonance=0.5)
_add("tele_twang", "Guitars", "country twang bridge snappy", body="none", pickup=0.95, pickup_pos=0.07, amp="clean",
     gain=0.5, pick_pos=0.07, pick_hard=0.95, pick_noise=0.85, decay=0.7, release=0.15, cutoff=0.92, resonance=0.2)
_add("muted_electric", "Guitars", "palm mute electric chug tight", body="none", pickup=0.8, pickup_pos=0.12,
     amp="clean", gain=0.45, damp=0.65, pick_pos=0.1, pick_hard=0.8, pick_noise=0.7, decay=0.5, release=0.08,
     cutoff=0.7, resonance=0.2, level=1.6)
_add("crunch_guitar", "Guitars", "crunch rock rhythm overdriven", body="none", pickup=0.8, pickup_pos=0.1,
     amp="crunch", gain=0.55, pick_pos=0.11, pick_hard=0.8, pick_noise=0.7, decay=0.9, release=0.12, cutoff=0.75,
     resonance=0.2)
_add("overdrive_guitar", "Guitars", "lead overdrive singing sustain solo", body="none", pickup=0.7, pickup_pos=0.24,
     amp="lead", gain=0.5, ring=1.8, pick_pos=0.14, pick_hard=0.7, pick_noise=0.6, decay=1.0, release=0.12,
     cutoff=0.7, resonance=0.2)
_add("distortion_guitar", "Guitars", "distorted heavy metal rock power chords", body="none", pickup=0.85,
     pickup_pos=0.08, amp="lead", gain=0.85, ring=1.6, pick_pos=0.1, pick_hard=0.85, pick_noise=0.7, decay=1.0,
     release=0.1, cutoff=0.72, resonance=0.2)
_add("metal_chug", "Guitars", "metal palm mute chug djent heavy", body="none", pickup=0.85, pickup_pos=0.08,
     amp="lead", gain=0.9, damp=0.5, pick_pos=0.09, pick_hard=0.9, pick_noise=0.75, decay=0.6, release=0.06,
     cutoff=0.7, resonance=0.2)
_add("fuzz_guitar", "Guitars", "fuzz psychedelic 60s buzzy", body="none", pickup=0.7, pickup_pos=0.25, amp="fuzz",
     gain=0.7, ring=2.0, pick_pos=0.15, pick_hard=0.7, pick_noise=0.6, decay=1.0, release=0.12, cutoff=0.65,
     resonance=0.2)
# ---- basses
_add("electric_bass", "Basses", "bass guitar fingered round live", body="bass", pickup=0.6, pickup_pos=0.2,
     pick_pos=0.2, pick_hard=0.35, pick_noise=0.25, ring=1.3, decay=0.8, release=0.1, cutoff=0.5, resonance=0.5,
     spread=0.0, voices=6, level=1.6)
_add("pick_bass", "Basses", "bass guitar picked rock punchy", body="bass", pickup=0.75, pickup_pos=0.12, amp="clean",
     gain=0.5, pick_pos=0.1, pick_hard=0.85, pick_noise=0.7, ring=1.2, decay=0.8, release=0.08, cutoff=0.68,
     resonance=0.4, spread=0.0, voices=6, level=1.3)
_add("muted_bass", "Basses", "motown muted thumpy vintage foam", body="bass", pickup=0.5, pickup_pos=0.25, damp=0.55,
     pick_pos=0.25, pick_hard=0.3, pick_noise=0.3, decay=0.6, release=0.08, cutoff=0.42, resonance=0.6, spread=0.0,
     voices=6, level=2.4)
_add("upright_bass", "Basses", "double bass jazz acoustic woody", body="upright", pick_pos=0.3, pick_hard=0.25,
     pick_noise=0.3, ring=0.55, decay=0.6, release=0.12, cutoff=0.4, resonance=0.85, spread=0.0, voices=6, level=2.0)
_add("fuzz_bass", "Basses", "fuzz bass distorted gritty", body="bass", pickup=0.8, pickup_pos=0.12, amp="crunch",
     gain=0.8, pick_pos=0.12, pick_hard=0.8, pick_noise=0.6, ring=1.4, decay=0.9, release=0.08, cutoff=0.6,
     resonance=0.3, spread=0.0, voices=6)
# ---- harps, zithers, world
_add("concert_harp", "World", "harp glissando angelic", body="harp", pick_pos=0.3, pick_hard=0.3, pick_noise=0.15,
     ring=1.4, decay=0.8, release=1.2, cutoff=0.6, resonance=0.6, spread=0.7, voices=14)
_add("koto", "World", "japanese koto zither asian", body="koto", pick_pos=0.07, pick_hard=0.9, pick_noise=0.6,
     ring=0.9, decay=0.7, release=0.5, cutoff=0.8, resonance=0.8, spread=0.4)
_add("banjo", "World", "banjo bluegrass country twangy", body="banjo", pick_pos=0.08, pick_hard=0.95, pick_noise=0.8,
     ring=0.28, decay=0.5, release=0.2, cutoff=0.9, resonance=1.0, spread=0.2)
_add("mandolin", "World", "mandolin folk double strings bright", body="small", strings=2, course_detune=5.0,
     pick_pos=0.1, pick_hard=0.85, pick_noise=0.75, ring=0.45, decay=0.5, release=0.2, cutoff=0.85, resonance=0.85,
     level=0.9)
_add("ukulele", "World", "ukulele hawaii small happy", body="small", pick_pos=0.22, pick_hard=0.4, pick_noise=0.3,
     ring=0.4, decay=0.5, release=0.25, cutoff=0.62, resonance=0.9)
_add("oud", "World", "oud arabic lute deep", body="nylon", strings=2, course_detune=4.0, pick_pos=0.1, pick_hard=0.7,
     pick_noise=0.6, ring=0.7, decay=0.55, release=0.25, cutoff=0.62, resonance=0.9, level=0.9)
_add("bouzouki", "World", "bouzouki greek metallic double strings", body="small", strings=2, course_octave=True,
     course_detune=6.0, pick_pos=0.08, pick_hard=0.9, pick_noise=0.8, ring=0.7, decay=0.6, release=0.2, cutoff=0.9,
     resonance=0.7, level=0.8)
_add("hammered_dulcimer", "World", "dulcimer santur hammered shimmering", body="harp", strings=2, course_detune=4.0,
     pick_pos=0.18, pick_hard=0.55, pick_noise=0.12, ring=1.6, decay=0.8, release=1.5, cutoff=0.8, resonance=0.5,
     spread=0.8, voices=14, level=0.9)
# ---- keys / orchestral that are really plucked strings
_add("harpsichord", "Keys", "harpsichord baroque plucked bright", body="harpsichord", strings=2, course_octave=True,
     course_detune=3.0, pick_pos=0.09, pick_hard=1.0, pick_noise=0.5, ring=0.8, decay=0.7, release=0.09, cutoff=0.95,
     resonance=0.6, spread=0.5, voices=12, level=0.8)
_add("pizzicato", "Strings & Choir", "pizzicato strings plucked orchestra short", body="jazz", pick_pos=0.3,
     pick_hard=0.3, pick_noise=0.2, ring=0.14, decay=0.5, release=0.2, cutoff=0.5, resonance=0.8, spread=0.5,
     level=2.2)

_NOISE = np.random.default_rng(42).standard_normal(1 << 16)


class PluckedString(Instrument):
    engine = "plucked"

    def __init__(self, preset: str = "steel_guitar", patch=None, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        kernels.ensure_compiled()
        self.preset = preset
        self._base = PRESETS.get(preset) or PRESETS["steel_guitar"]
        self.p = p = effective(self._base, patch, RANGES, CHOICES)
        self._frozen = {k: p[k] for k in STRUCTURAL}
        self.C = C = int(p["strings"])                   # strings per note (courses)
        self.V = V = int(p["voices"])
        S = V * C
        self.buf = np.zeros((S, BL), dtype=F64)
        self.widx = np.zeros(S, dtype=np.int64)
        self.dlen = np.full(S, 100, dtype=np.int64)
        self.ap_c = np.zeros(S, dtype=F64)
        self.ap_x = np.zeros(S, dtype=F64)
        self.ap_y = np.zeros(S, dtype=F64)
        self.lp_s = np.zeros(S, dtype=F64)
        self.lp_x = np.zeros(S, dtype=F64)
        self.rho = np.zeros(S, dtype=F64)
        self.rho_rel = np.zeros(S, dtype=F64)
        self.active = np.zeros(S, dtype=np.bool_)
        self.gl = np.ones(S, dtype=F64)
        self.gr = np.ones(S, dtype=F64)
        self.tap = np.ones(S, dtype=np.int64)
        self.energy = np.zeros(S, dtype=F64)
        self.pitch = np.full(V, -1, dtype=np.int64)
        self.held = np.zeros(V, dtype=np.bool_)
        self.serial = np.zeros(V, dtype=np.int64)
        self._count = 0
        self._noise_pos = 0
        self._rng = np.random.default_rng(abs(hash(preset)) & 0xFFFF)
        self._out = np.zeros((2, 4096), dtype=F64)
        self._body_zi = None
        self._amp_zi = None
        self._pre_zi = None
        self._up_prev = np.zeros(2)
        self._derive()

    # -- params --------------------------------------------------------------------
    def set_params(self, patch) -> None:
        old_body, old_amp = self.p["body"], self.p["amp"]
        self.p = effective(self._base, patch, RANGES, CHOICES, self._frozen)
        self._derive(reset=(old_body != self.p["body"] or old_amp != self.p["amp"]))

    def _derive(self, reset: bool = True) -> None:
        p = self.p
        sr = self.sr
        rows = []
        for kind, f, g, q in BODIES.get(p["body"], []):
            amt = min(1.5, p["resonance"] / 0.6)             # resonance knob scales the body peaks
            if kind == "hp":
                rows.append(highpass_sos(f, q, sr))
            elif kind == "lp":
                rows.append(lowpass_sos(f, q, sr))
            elif kind == "hs":
                rows.append(shelf_sos(f, g, sr, high=True))
            else:
                rows.append(peak_sos(f, g * amt, q, sr))
        self._body_sos = np.asarray(rows, dtype=F64) if rows else None
        if self._body_sos is not None and (reset or self._body_zi is None or self._body_zi.shape[0] != len(rows)):
            self._body_zi = np.zeros((len(rows), 2, 2))
        pre, asym, cab, presence = AMPS.get(p["amp"], AMPS["none"])
        self._amp_on = pre > 0.0
        if self._amp_on:
            self._amp_gain = 1.0 + pre * p["gain"] ** 1.5
            self._amp_bias = asym
            self._pre_sos = np.asarray([highpass_sos(95.0, 0.7, sr), lowpass_sos(6500.0, 0.7, sr)], dtype=F64)
            self._amp_sos = np.asarray([highpass_sos(85.0, 0.7, sr), peak_sos(2400.0, presence, 1.2, sr),
                                        lowpass_sos(cab, 0.8, sr), lowpass_sos(cab * 1.15, 0.6, sr)], dtype=F64)
            if reset or self._amp_zi is None:
                self._amp_zi = np.zeros((4, 2, 2))
                self._pre_zi = np.zeros((2, 2, 2))
            g = self._amp_gain
            # louder amps are turned down so that gain changes tone, not volume
            self._amp_out = 0.9 / (math.tanh(g * 0.25) + 0.05) * 0.3

    # -- notes ---------------------------------------------------------------------
    def _alloc(self, pitch: int) -> int:
        same = np.nonzero(self.pitch == pitch)[0]
        if same.size:
            return int(same[0])
        C = self.C
        idle = [v for v in range(self.V) if not self.active[v * C:(v + 1) * C].any()]
        if idle:
            return idle[0]
        rel = np.nonzero(~self.held)[0]
        pool = rel if rel.size else np.arange(self.V)
        return int(pool[np.argmin(self.serial[pool])])

    def note_on(self, pitch: int, velocity: int) -> None:
        p = self.p
        sr = self.sr
        pitch = int(min(108, max(23, pitch)))
        v = self._alloc(pitch)
        self._count += 1
        self.serial[v] = self._count
        self.pitch[v] = pitch
        self.held[v] = True
        vel = velocity / 127.0
        amp = vel_gain(velocity, 1.2) * 0.5

        bright = min(1.0, max(0.0, p["cutoff"] + p["vel_bright"] * 0.35 * (vel - 0.7)))
        damp = p["damp"]
        C = self.C
        for j in range(C):
            s = v * C + j
            semis = 0.0
            cents = (self._rng.uniform(-1.0, 1.0) * 2.0) * p["detune"] * 4.0
            if j == 1:
                if p["course_octave"] and pitch < 62:
                    semis = 12.0
                cents += p["course_detune"]
            f = midi_to_hz(pitch + semis) * 2.0 ** (cents / 1200.0)
            f = min(f, sr * 0.24)
            # loss filter: how fast the highs die. High strings get a gentler one or they would not ring.
            ls = 0.5 * (1.0 - bright) ** 1.4 * min(1.0, (260.0 / f) ** 0.5) + 0.012
            ls = min(0.5, ls + damp * (0.5 - ls) * 0.9)
            total = sr / f - ls
            d = int(math.floor(total - 0.2))
            d = max(4, min(BL - 4, d))
            frac = total - d
            self.dlen[s] = d
            self.ap_c[s] = (1.0 - frac) / (1.0 + frac)
            self.lp_s[s] = ls
            # ring time: low strings sing longer than high ones
            t60 = 7.0 * p["decay"] * p["ring"] * 2.0 ** ((52 - pitch) / 22.0) * (1.0 - 0.93 * damp)
            t60 = min(30.0, max(0.05, t60))
            w0 = 2.0 * math.pi * f / sr
            g1 = math.sqrt(max(1e-6, 1.0 - 2.0 * ls * (1.0 - ls) * (1.0 - math.cos(w0))))    # filter loss at f
            self.rho[s] = min(0.99999, 10.0 ** (-3.0 / (f * t60)) / g1)
            t_rel = max(0.03, p["release"] * 0.6)
            self.rho_rel[s] = min(self.rho[s], 10.0 ** (-3.0 / (f * t_rel)))
            self.tap[s] = max(1, int(round(p["pickup_pos"] * d)))
            # stereo position: spread the notes a little, like strings across a soundboard
            pan = p["spread"] * (((pitch * 7 + j * 3) % 12) / 11.0 * 2.0 - 1.0) * 0.6
            ang = (pan + 1.0) * math.pi / 4.0
            self.gl[s] = math.cos(ang) * math.sqrt(2.0)
            self.gr[s] = math.sin(ang) * math.sqrt(2.0)

            # ---- the pluck itself
            pos = min(0.5, max(0.03, p["pick_pos"]))
            k = max(1, int(round(pos * d)))
            tri = np.concatenate((np.linspace(0.0, 1.0, k, endpoint=False), np.linspace(1.0, 0.0, d - k, endpoint=False)))
            tri = (tri - tri.mean()) * 1.6
            o = self._noise_pos
            self._noise_pos = (o + d + 17) & 0x7FFF
            nz = _NOISE[o:o + d]
            hard = min(1.0, max(0.02, p["pick_hard"] * (0.55 + 0.45 * vel) * (0.4 + 0.6 * bright) + 0.04))
            a = math.exp(-2.0 * math.pi * (300.0 + 9000.0 * hard ** 2) / sr)
            nz = signal.lfilter([1.0 - a], [1.0, -a], nz)
            nz = nz - np.roll(nz, k)                                  # pluck-position comb
            nz *= 0.55 / (np.sqrt(np.mean(nz * nz)) + 1e-9)
            pn = p["pick_noise"]
            exc = ((1.0 - pn) * tri + pn * nz) * amp * (0.75 if j else 1.0)
            if p["attack"] > 0.004:                                     # soft attack: fade the pluck in
                m = min(d, int(p["attack"] * sr))
                exc[:m] *= np.linspace(0.0, 1.0, m)
            w = int(self.widx[s])
            idx = (w - d + np.arange(d)) % BL
            if self.active[s]:
                self.buf[s] *= 0.25
                self.buf[s, idx] += exc
            else:
                self.buf[s] = 0.0
                self.buf[s, idx] = exc
                self.ap_x[s] = self.ap_y[s] = self.lp_x[s] = 0.0
            self.active[s] = True

    def note_off(self, pitch: int) -> None:
        C = self.C
        for v in np.nonzero((self.pitch == pitch) & self.held)[0]:
            self.held[v] = False
            sl = slice(v * C, (v + 1) * C)
            self.rho[sl] = self.rho_rel[sl]
            self.lp_s[sl] = np.maximum(self.lp_s[sl], 0.3)

    def all_notes_off(self) -> None:
        self.held[:] = False
        np.minimum(self.rho, self.rho_rel, out=self.rho)

    def is_silent(self) -> bool:
        return not self.active.any()

    # -- rendering -----------------------------------------------------------------
    def render(self, n: int) -> np.ndarray:
        if not self.active.any():
            return np.zeros((2, n), dtype=F32)
        p = self.p
        out = self._out[:, :n]
        out[:] = 0.0
        kernels.ks_render(self.buf, self.widx, self.dlen, self.ap_c, self.ap_x, self.ap_y, self.lp_s, self.lp_x,
                          self.rho, self.active, self.gl, self.gr, self.tap, float(p["pickup"]), out, self.energy)
        dead = self.active & (self.energy < 1e-10)
        if dead.any():
            self.active[dead] = False
            C = self.C
            for v in range(self.V):
                if not self.active[v * C:(v + 1) * C].any():
                    self.pitch[v] = -1
                    self.held[v] = False
        x = out
        if self._amp_on:
            x, self._pre_zi = signal.sosfilt(self._pre_sos, x, axis=1, zi=self._pre_zi)
            mono = (x[0] + x[1]) * 0.5
            # 2x oversampled waveshaper keeps the fizz of heavy gain from folding back down
            up = np.empty(2 * n)
            up[1::2] = mono
            up[0::2] = 0.5 * (mono + np.concatenate(([self._up_prev[0]], mono[:-1])))
            self._up_prev[0] = mono[-1]
            g, b = self._amp_gain, self._amp_bias
            sh = np.tanh(up * g + b) - math.tanh(b)
            mono = 0.5 * (sh[0::2] + sh[1::2]) * self._amp_out
            x, self._amp_zi = signal.sosfilt(self._amp_sos, np.stack((mono, mono)), axis=1, zi=self._amp_zi)
        if self._body_sos is not None:
            x, self._body_zi = signal.sosfilt(self._body_sos, x, axis=1, zi=self._body_zi)
        return (x * p["level"]).astype(F32)
