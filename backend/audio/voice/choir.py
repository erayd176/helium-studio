"""The lead and the voices around it, all made from one recording.

Backing voices are described relative to the lead (tuning.Part) and are worked out when the loop is
rendered. A lead that is turned into a woman's voice, pitched or tuned therefore takes its choir
along, and setting it back gives exactly the choir from before."""
from __future__ import annotations

import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from backend.ai.music_theory import scale_degree_up
from backend.audio.voice import tuning
from backend.audio.voice.analysis import FRAME_S, notes_of, track
from backend.audio.voice.dsp import PAD_FRAMES, Character, Source, voice
from backend.audio.voice.tuning import STYLES, Harmony, Part

log = logging.getLogger("helium.vocal")
F32 = np.float32
MAX_CENTS = 35.0             # further off than this and the lead is tuned a second time
SIBILANTS = 0.4              # consonants of the backing voices: five "s" at once would hiss

# single harmony voices, counted in steps of the key (the third above, the sixth above ...)
_STEPS = {"third": 2, "fifth": 4, "low_third": -2, "sixth": 5}
_OCTAVES = {"octave_up": 1, "octave_down": -1}
_PANS = (-0.65, 0.65, -0.35, 0.35, -0.8, 0.8)


@dataclass
class Sung:
    lead: np.ndarray                       # mono, one loop
    backing: np.ndarray | None             # stereo, one loop
    melody: np.ndarray                     # per frame of the loop the pitch the lead sings (nan: none)
    off_cents: float | None = None         # how far the tuned lead is from its notes


def workers(jobs: int) -> int:
    """Voices are rendered side by side, but the sound card's thread needs a core of its own."""
    return max(1, min(jobs, 3, (os.cpu_count() or 2) // 4))


def _wander(frames: int, seed: int, cents: float) -> np.ndarray:
    """Nobody holds a pitch exactly, and no two singers drift the same way."""
    rng = np.random.default_rng(seed)
    knots = rng.standard_normal(max(4, int(frames * FRAME_S / 0.35) + 2))
    return np.interp(np.arange(frames), np.linspace(0, frames - 1, len(knots)), knots) * cents / 100.0


def _pan(mono: np.ndarray, pan: float, delay_ms: float, sr: int) -> np.ndarray:
    if delay_ms:
        mono = np.roll(mono, int(delay_ms * sr / 1000.0))
    a = (pan + 1.0) * math.pi / 4.0
    return np.stack((mono * F32(math.cos(a) * math.sqrt(2)), mono * F32(math.sin(a) * math.sqrt(2))))


def sing(x: np.ndarray, sr: int, cfg, song, loop_beats: float, transpose: int = 0, wobble: np.ndarray | None = None,
         amount: float | None = None, retune_ms: float | None = None, extra_formant: float = 0.0) -> Sung | None:
    """`cfg` is a VocalConfig, `wobble` semitones per sample on top of everything. None when there is
    hardly a pitch in the recording (beatboxing, whispering): nothing here applies to that."""
    src = Source(x, sr)
    if src.voiced_share < 0.2:
        return None
    frames = src.frames
    bps = loop_beats / (src.n / sr)
    beats = (src.seconds * bps) % loop_beats
    amount = cfg.autotune_strength if amount is None else amount
    retune_ms = cfg.retune_speed * 220.0 if retune_ms is None else retune_ms
    tract = tuning.singer(cfg.voice, src.median_hz)
    shift = cfg.semitone_shift + transpose + tract.pitch
    gender = {"female": 1.0, "male": -1.0}.get(cfg.voice, 0.0)
    sung = src.pitch.midi + shift                                         # what the lead sings, untuned

    parts = STYLES[cfg.harmony][1] if cfg.harmony in STYLES else ()
    singles = [v for v in cfg.add_harmonies if v in _STEPS or v in _OCTAVES]
    # only what the user turned up needs a key; a choir needs to know the notes in any case
    harmony = Harmony.of(song, loop_beats)
    target = tuning.targets(sung, beats, harmony, cfg.tune_to) if amount > 0.01 or parts or singles else sung
    tune = tuning.correction(sung, target, amount, retune_ms, cfg.humanize)
    onsets = [x_.start - src.pad / sr for x_ in notes_of(src.pitch, src.x, sr)] \
        if cfg.tighten > 0.01 or any(p.tighten for p in parts) else []

    def timing(how_much: float) -> np.ndarray | None:
        """tighten_map counts from its first frame, which lies PAD_FRAMES before the loop."""
        lead_in = src.pad / sr
        return tuning.tighten_map(frames, [o + lead_in for o in onsets], -lead_in * bps, bps, min(1.0, how_much), 0.25, song.swing)

    def at_time(curve: np.ndarray, at: np.ndarray | None) -> np.ndarray:
        return curve if at is None else np.interp(at, np.arange(frames), curve)

    # ---- the lead
    who = Character(cfg.formant_shift + tract.formant, gender, 1.0 if gender > 0 else 0.0, tract.low_cut, tract.air_db, 11)
    lead_at = timing(cfg.tighten)
    curve = shift + tune
    if wobble is not None:
        curve = curve + np.interp((src.seconds % (src.n / sr)) * sr, np.arange(src.n), wobble)
    lead = voice(src, at_time(curve, lead_at), who, lead_at)
    off = None
    if amount >= 0.6 and retune_ms <= 60.0 and wobble is None:
        off, fix = _check(lead, sr, src, sung + tune, target, lead_at)
        if off is not None and off > MAX_CENTS:
            again = voice(src, at_time(curve + fix, lead_at), who, lead_at)
            better, _ = _check(again, sr, src, sung + tune, target, lead_at)
            if better is not None and better < off:
                lead, off = again, better
    melody = (sung + tune)[PAD_FRAMES:]

    # ---- everybody else
    wide = tuning.spread(shift)
    jobs = []
    if parts:
        firm = tuning.correction(sung, target, max(amount, 0.85), 25.0, 0.0)
        for i, (part, note) in enumerate(zip(parts, tuning.part_curves(parts, target - shift, beats, shift, harmony))):
            own = tune if part.step == 0 and amount < 0.85 else \
                tuning.correction(sung, target, max(amount, 0.85), max(18.0, retune_ms), part.humanize) if amount > 0.01 or part.step else firm
            jobs.append((part, _held(note - target) + own, 31 + i))
    for i, v in enumerate(singles):
        note = target + 12.0 * _OCTAVES[v] if v in _OCTAVES else _degrees(target, _STEPS[v], song)
        note = np.where(np.abs(note - (target - shift)) > tuning.REACH + 0.01, note - 12.0 * np.sign(note - target), note)
        own = tuning.correction(sung, target, max(amount, 0.85), max(1.0, retune_ms), 0.3) if v in _STEPS or amount > 0.01 else tune
        part = Part(v, 1 if v in _STEPS else 0, 0, _PANS[i % len(_PANS)], 12.0 + 7.0 * i, 0.42 if v in _OCTAVES else 0.55, extra_formant)
        jobs.append((part, _held(note - target) + own, 61 + i))
    if not jobs:
        return Sung(lead, None, melody, off)

    def one(job) -> np.ndarray:
        part, move, seed = job
        at = timing(cfg.tighten + 0.5 * part.tighten)
        drift = _wander(frames, seed, 5.0 * (0.5 + part.humanize)) + part.cents / 100.0
        c = Character(who.formant + part.formant * wide, gender, who.breath + 1.5 * part.air, tract.low_cut, tract.air_db, seed)
        y = voice(src, at_time(shift + move + drift, at), c, at)
        near = np.arange(frames) if at is None else np.clip(np.round(at).astype(int), 0, frames - 1)
        vowel = np.convolve(src.pitch.voiced[near].astype(float), np.ones(5) / 5.0, "same")[PAD_FRAMES:]
        level = SIBILANTS + (1.0 - SIBILANTS) * np.interp(np.arange(src.n), np.arange(len(vowel)) * src.hop, vowel)
        return _pan((y * level * part.gain).astype(F32), part.pan, part.delay_ms, sr)

    k = workers(len(jobs))
    if k == 1:
        voices = [one(j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=k, thread_name_prefix="helium-voice") as pool:
            voices = list(pool.map(one, jobs))
    return Sung(lead, np.sum(voices, axis=0).astype(F32), melody, off)


def _held(x: np.ndarray) -> np.ndarray:
    """Keep the last interval through consonants and pauses, and glide to the next within 20 ms."""
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros(len(x))
    last = np.maximum.accumulate(np.where(ok, np.arange(len(x)), -1))
    y = np.where(last >= 0, x[np.maximum(last, 0)], x[int(np.argmax(ok))])
    return np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3.0, "valid")


def _degrees(target: np.ndarray, steps: int, song) -> np.ndarray:
    out = np.full(len(target), np.nan)
    ok = np.isfinite(target)
    for m in np.unique(target[ok]):
        out[target == m] = scale_degree_up(int(round(m)), steps, song.key, song.mode)
    return out


def _check(y: np.ndarray, sr: int, src: Source, want: np.ndarray, target: np.ndarray, at: np.ndarray | None) -> tuple[float | None, np.ndarray]:
    """Listen to the tuned voice: how many cents is it off (median over the notes), and what would
    have to be added to put it right."""
    p = track(y, sr)
    n = min(len(p), src.frames - PAD_FRAMES)
    expect = want if at is None else np.where(np.isfinite(want), want, np.nan)[np.clip(np.round(at).astype(int), 0, src.frames - 1)]
    d = expect[PAD_FRAMES:PAD_FRAMES + n] - p.midi[:n]
    ok = np.isfinite(d) & (np.abs(d) < 6.0)                               # an octave slip of the tracker is not out of tune
    fix = np.zeros(src.frames)
    if ok.sum() < 20:
        return None, fix
    d = np.where(ok, d, 0.0)
    k = np.ones(15)
    fix[PAD_FRAMES:PAD_FRAMES + n] = np.convolve(d, k, "same") / np.maximum(1.0, np.convolve(ok.astype(float), k, "same"))
    return float(np.median(np.abs(d[ok]))) * 100.0, np.clip(fix, -2.0, 2.0)
