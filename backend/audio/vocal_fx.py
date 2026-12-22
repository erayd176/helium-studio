"""Offline vocal styling: pitch / formant shifting, autotune with a retune speed, in-key
harmony stacks, doubling, vocoder / talkbox / whisper resynthesis, rhythmic gating and a
library of character presets. Renders a raw mono take into a loop-ready stereo clip.

Pitch work uses Rubber Band (via pedalboard.time_stretch) with per-sample pitch curves, so
autotune and harmonies follow the actual sung notes instead of being fixed intervals.
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pedalboard as pb

from backend.ai.music_theory import ChordTimeline, chord_tones, scale_degree_up, snap_to_scale
from backend.audio.hum_to_midi import HOP, TRACK_SR, track_pitch
from backend.config import SAMPLE_RATE, VOICE_CONVERSION_API_KEY, VOICE_CONVERSION_WEBHOOK
from backend.state.models import SongState, VocalConfig

log = logging.getLogger("helium.vocal")
F32 = np.float32
_STEP = 1024           # Rubber Band ignores pitch changes faster than this

# ------------------------------------------------------------------ the preset library
# id -> (name, category, what it does, default settings applied when the preset is chosen)
_LIB: dict[str, tuple[str, str, str, dict]] = {
    "dry_studio": ("Dry studio", "Clean", "Just you: gentle compression and a touch of room.", {}),
    "warm_tube": ("Warm tube", "Clean", "Thick and close, like a tube mic and preamp.", {}),
    "double_track": ("Double track", "Clean", "The same take twice, left and right: instant width.", {"doubler": 0.8}),
    "hard_tune": ("Hard tune", "Tuned", "Notes snap instantly: the robotic pop / trap effect.",
                  {"autotune_strength": 1.0, "retune_speed": 0.0}),
    "soft_tune": ("Soft tune", "Tuned", "Natural pitch correction nobody notices.",
                  {"autotune_strength": 0.7, "retune_speed": 0.5}),
    "bright_pop_female": ("Bright pop", "Tuned", "Airy, lifted, polished pop lead.",
                          {"autotune_strength": 0.5, "retune_speed": 0.3, "formant_shift": 2.0}),
    "lush_choir": ("Lush choir", "Stacks", "Your voice as a wide detuned choir in a hall.", {}),
    "gospel_stack": ("Gospel stack", "Stacks", "Big three-part harmony stack with a low octave.",
                     {"add_harmonies": ["third", "fifth", "octave_down"], "autotune_strength": 0.6, "doubler": 0.5}),
    "barbershop": ("Barbershop", "Stacks", "Tight four-part close harmony.",
                   {"add_harmonies": ["third", "fifth", "low_third"], "autotune_strength": 0.8, "retune_speed": 0.15}),
    "robot_vocoder": ("Robot vocoder", "Robots", "Your words played by a synth that follows the chords.",
                      {"autotune_strength": 1.0}),
    "talkbox": ("Talkbox", "Robots", "A funk synth lead that speaks your melody.",
                {"autotune_strength": 1.0, "retune_speed": 0.05}),
    "alien": ("Alien", "Robots", "Metallic ring-modulated voice from somewhere else.", {"formant_shift": 4.0}),
    "whisper": ("Whisper", "Character", "All breath, no pitch: an eerie whispered double.", {}),
    "deep_voice": ("Deep voice", "Character", "Lower and bigger.", {"semitone_shift": -4.0, "formant_shift": -3.0}),
    "helium": ("Helium", "Character", "High and tiny, the balloon voice.", {"semitone_shift": 5.0, "formant_shift": 5.0}),
    "monster": ("Monster", "Character", "Huge, growling, with a sub octave underneath.",
                {"semitone_shift": -7.0, "formant_shift": -5.0}),
    "telephone_lofi": ("Telephone", "Lo-fi", "Narrow, crunchy phone line.", {}),
    "megaphone": ("Megaphone", "Lo-fi", "Shouted through a horn: mid-range and overdriven.", {}),
    "radio_am": ("AM radio", "Lo-fi", "Old radio: thin, noisy, slightly unstable.", {}),
    "tape_wobble": ("Tape wobble", "Lo-fi", "Warped cassette with drifting pitch.", {}),
    "underwater": ("Underwater", "Lo-fi", "Muffled and swirling.", {}),
    "cathedral": ("Cathedral", "Space", "A very large, very long reverb.", {}),
    "dream_shimmer": ("Dream shimmer", "Space", "Reverb that blooms an octave above the voice.", {}),
    "slapback": ("Slapback", "Space", "One quick echo, rockabilly style.", {}),
    "stutter_gate": ("Stutter gate", "Rhythm", "Chopped in time with the beat.", {"stutter_beats": 0.25}),
    "reverse": ("Reverse", "Rhythm", "The take played backwards, washed in reverb.", {"reverse": True}),
}
PRESETS = tuple(_LIB)
LIBRARY = [{"id": k, "name": v[0], "cat": v[1], "about": v[2]} for k, v in _LIB.items()]
VOCAL_CATEGORIES = ["Clean", "Tuned", "Stacks", "Robots", "Character", "Lo-fi", "Space", "Rhythm"]
HARMONY_VOICES = ("third", "fifth", "low_third", "sixth", "octave_up", "octave_down")


def preset_defaults(preset: str) -> dict:
    """What choosing a preset sets (everything else goes back to neutral)."""
    base = {"semitone_shift": 0.0, "formant_shift": 0.0, "add_harmonies": [], "autotune_strength": 0.0,
            "retune_speed": 0.25, "tune_to": "scale", "doubler": 0.0, "stutter_beats": 0.0, "reverse": False}
    base.update(_LIB.get(preset, _LIB["dry_studio"])[3])
    return base


def match_preset(name: str) -> str:
    key = (name or "").strip().lower().replace(" ", "_").replace("-", "_")
    if key in _LIB:
        return key
    words = {"autotune": "hard_tune", "auto_tune": "hard_tune", "t_pain": "hard_tune", "vocoder": "robot_vocoder",
             "robot": "robot_vocoder", "choir": "lush_choir", "phone": "telephone_lofi", "lofi": "telephone_lofi",
             "chipmunk": "helium", "demon": "monster", "radio": "radio_am", "tape": "tape_wobble",
             "church": "cathedral", "shimmer": "dream_shimmer", "echo": "slapback", "stutter": "stutter_gate",
             "gate": "stutter_gate", "backwards": "reverse", "double": "double_track", "wide": "double_track",
             "deep": "deep_voice", "low": "deep_voice", "pop": "bright_pop_female", "gospel": "gospel_stack",
             "harmony": "gospel_stack", "natural": "dry_studio", "clean": "dry_studio", "dry": "dry_studio",
             "warm": "warm_tube", "talk_box": "talkbox", "tune": "soft_tune"}
    for w, target in words.items():
        if w in key:
            return target
    import difflib
    m = difflib.get_close_matches(key, list(_LIB), n=1, cutoff=0.5)
    return m[0] if m else "dry_studio"


_HARMONY_STEPS = {"third": 2, "fifth": 4, "low_third": -2, "sixth": 5}
_HARMONY_FIXED = {"octave_up": 12.0, "octave_down": -12.0}


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    if x.shape[-1] == n:
        return x
    if x.shape[-1] > n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - x.shape[-1])]
    return np.pad(x, pad)


def loop_from_two_passes(p: np.ndarray, n: int, sr: int = SAMPLE_RATE, ms: float = 20.0) -> np.ndarray:
    """p holds the same loop processed twice in a row (length >= 2n). The second pass has
    the settled tails; its last few ms are blended into the end of the first pass, because
    that is the audio the loop start (sample n) actually continues from. Result loops
    without a click whatever the processing was."""
    out = np.array(p[..., n:2 * n], dtype=F32)
    k = max(2, min(n // 4, int(ms * sr / 1000.0)))
    w = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, k))).astype(F32)
    out[..., n - k:] = p[..., 2 * n - k:2 * n] * (1.0 - w) + p[..., n - k:n] * w
    return out


def shift(x: np.ndarray, semitones, sr: int = SAMPLE_RATE, preserve_formants: bool = True) -> np.ndarray:
    """Pitch-shift a mono loop by a constant or a per-sample curve (semitones). The loop is
    wrapped at both ends while processing so its edges stay clean."""
    n = x.shape[0]
    curve = None if np.isscalar(semitones) else np.asarray(semitones, dtype=np.float64)
    if curve is None and abs(float(semitones)) < 1e-3:
        return x.astype(F32, copy=True)
    pad = min(n, int(0.25 * sr))
    xx = np.concatenate((x[-pad:], x, x[:pad])).astype(F32)
    if curve is not None:
        cc = np.concatenate((curve[-pad:], curve, curve[:pad]))
        cc = np.repeat(cc[::_STEP], _STEP)[:xx.shape[0]]          # piecewise-constant steps
        if cc.shape[0] < xx.shape[0]:
            cc = np.pad(cc, (0, xx.shape[0] - cc.shape[0]), mode="edge")
        arg = cc
    else:
        arg = float(semitones)
    y = pb.time_stretch(xx[None, :], float(sr), stretch_factor=1.0, pitch_shift_in_semitones=arg,
                        preserve_formants=preserve_formants)[0]
    y = _fit(y, xx.shape[0])
    return y[pad:pad + n].astype(F32)


def shift_formants(x: np.ndarray, pitch, formant: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pitch by `pitch` semitones and move the formants by `formant` semitones independently:
    first shift everything by `formant`, then bring the pitch back while preserving formants."""
    if abs(formant) < 1e-3:
        return shift(x, pitch, sr, True)
    y = shift(x, formant, sr, preserve_formants=False)
    rest = (np.asarray(pitch, dtype=np.float64) - formant) if not np.isscalar(pitch) else float(pitch) - formant
    return shift(y, rest, sr, True)


def _pitch_frames(x: np.ndarray, sr: int):
    midi, rms, _ = track_pitch(x, sr)
    return midi


def _per_sample(frames: np.ndarray, n: int, sr: int) -> np.ndarray:
    """Frame-rate values -> per-sample curve (nearest frame)."""
    idx = np.minimum(len(frames) - 1, (np.arange(n) * (TRACK_SR / sr) / HOP).astype(np.intp))
    return frames[idx]


def _chord_snap(m: float, chord, key: str, mode: str) -> float:
    """Nearest chord tone; a scale tone instead when the chord tone would be a leap."""
    tones = chord_tones(chord, int(m) - 12, int(m) + 12)
    if tones:
        t = min(tones, key=lambda p: abs(p - m))
        if abs(t - m) <= 2.2:
            return float(t)
    return float(snap_to_scale(m, key, mode))


def tuning_curves(midi: np.ndarray, key: str, mode: str, voices: list[str], tune_to: str = "scale",
                  retune_speed: float = 0.25, chords=None) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """From the tracked pitch: the per-frame correction towards the target note, and for each
    requested harmony voice the per-frame interval that keeps it inside the key.

    The target only changes when the voice really moves to another note (vibrato does not flip
    it). `retune_speed` 0 jumps straight onto the note; larger values glide there, so slides
    and vibrato survive. `chords(frame) -> Chord` is needed for tune_to == "chords".
    """
    n = len(midi)
    corr = np.zeros(n)
    harm = {v: np.zeros(n) for v in voices}
    last_h = {v: _HARMONY_FIXED.get(v, {"third": 4.0, "fifth": 7.0, "low_third": -3.0, "sixth": 9.0}.get(v, 0.0))
              for v in voices}
    frame_s = HOP / TRACK_SR
    tau = max(0.0, retune_speed) * 0.22                     # seconds to cover ~63 % of the way
    alpha = 1.0 if tau < 1e-3 else 1.0 - math.exp(-frame_s / tau)
    target = None
    c = 0.0
    gap = 99
    for i in range(n):
        m = midi[i]
        if np.isfinite(m):
            if tune_to == "chromatic":
                cand = float(round(m))
            elif tune_to == "chords" and chords is not None:
                cand = _chord_snap(m, chords(i), key, mode)
            else:
                cand = float(snap_to_scale(m, key, mode))
            # hysteresis: stay on the current note until the voice is clearly closer to another
            if target is None or gap > 6 or abs(m - target) > abs(m - cand) + 0.3 or abs(m - target) > 1.2:
                target = cand
            want = max(-3.0, min(3.0, target - m))
            c = want if gap > 6 and alpha >= 1.0 else c + (want - c) * alpha
            if gap > 6 and alpha < 1.0:
                c = want * 0.35                              # a new phrase starts partly corrected
            gap = 0
            for v in voices:
                if v in _HARMONY_STEPS:
                    last_h[v] = float(scale_degree_up(int(target), _HARMONY_STEPS[v], key, mode) - target)
        else:
            gap += 1
        corr[i] = c
        for v in voices:
            harm[v][i] = last_h[v]
    if n > 3 and alpha < 1.0:                               # tame single-frame tracker jitter
        pad = np.pad(corr, (1, 1), mode="edge")
        corr = np.median(np.lib.stride_tricks.sliding_window_view(pad, 3), axis=1)
    return corr, harm


def _stereo(mono: np.ndarray, pan: float = 0.0, delay_ms: float = 0.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    if delay_ms > 0:
        mono = np.roll(mono, int(delay_ms * sr / 1000.0))
    a = (pan + 1.0) * math.pi / 4.0
    return np.stack((mono * math.cos(a) * math.sqrt(2), mono * math.sin(a) * math.sqrt(2))).astype(F32)


def _envelope_transfer(voice2: np.ndarray, carrier: np.ndarray, sr: int, smooth: int = 9) -> np.ndarray:
    """Channel vocoder core: impose the voice's spectral envelope on the carrier."""
    from scipy import signal

    nper = 1024
    _, _, V = signal.stft(voice2, sr, nperseg=nper, noverlap=nper * 3 // 4)
    _, _, C = signal.stft(carrier, sr, nperseg=nper, noverlap=nper * 3 // 4)
    kern = np.hanning(smooth) / np.hanning(smooth).sum()
    env_v = np.apply_along_axis(lambda c: np.convolve(c, kern, mode="same"), 0, np.abs(V))
    env_c = np.apply_along_axis(lambda c: np.convolve(c, kern, mode="same"), 0, np.abs(C)) + 1e-6
    _, y = signal.istft(C * (env_v / env_c), sr, nperseg=nper, noverlap=nper * 3 // 4)
    return y


def _norm_loop(y: np.ndarray, n: int, sr: int, level: float = 0.7) -> np.ndarray:
    y = loop_from_two_passes(_fit(y, 2 * n), n, sr)
    m = np.max(np.abs(y))
    return (y / m * level if m > 1e-6 else y).astype(F32)


def _vocoder(voice: np.ndarray, song: SongState, loop_beats: float, sr: int) -> np.ndarray:
    """Classic channel vocoder: the voice's spectral envelope shapes a sawtooth chord that
    follows the session's chord progression. Rendered over two passes so it loops cleanly."""
    from scipy import signal

    n = voice.shape[0]
    voice2 = np.concatenate((voice, voice))
    tl = ChordTimeline.from_song(song)
    spb = sr * 60.0 / song.bpm
    carrier = np.zeros(2 * n)
    t = np.arange(2 * n) / sr
    for rep_ in (0, 1):
        for start, dur, ch in tl.spans(loop_beats):
            a = rep_ * n + int(start * spb)
            b = min((rep_ + 1) * n, rep_ * n + int((start + dur) * spb))
            if b <= a:
                continue
            seg = np.zeros(b - a)
            for p in chord_tones(ch, 43, 67)[:6]:
                f = 440.0 * 2 ** ((p - 69) / 12)
                seg += signal.sawtooth(2 * math.pi * f * t[a:b])
                seg += 0.5 * signal.sawtooth(2 * math.pi * f * 1.006 * t[a:b])
            carrier[a:b] = seg
    carrier += 0.02 * np.random.default_rng(1).standard_normal(2 * n)   # air for consonants
    return _norm_loop(_envelope_transfer(voice2, carrier, sr), n, sr)


def _talkbox(voice: np.ndarray, midi_frames: np.ndarray, sr: int) -> np.ndarray:
    """A single bright synth voice that follows the sung melody and is shaped by the mouth."""
    n = voice.shape[0]
    f = _per_sample(midi_frames, n, sr)
    ok = np.isfinite(f)
    if not ok.any():
        return voice
    idx = np.where(ok, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    f = np.where(ok | (idx > 0), f[idx], f[ok][0])            # hold the last sung note through gaps
    hz = 440.0 * 2.0 ** ((f - 69.0) / 12.0)
    hz2 = np.concatenate((hz, hz))
    ph = np.cumsum(hz2) / sr
    carrier = 2.0 * (ph % 1.0) - 1.0 + 0.6 * (2.0 * ((ph * 0.5) % 1.0) - 1.0)      # saw + sub octave
    carrier += 0.015 * np.random.default_rng(2).standard_normal(2 * n)
    return _norm_loop(_envelope_transfer(np.concatenate((voice, voice)), carrier, sr, smooth=5), n, sr)


def _whisper(voice: np.ndarray, sr: int) -> np.ndarray:
    """Noise shaped by the voice: every word, no pitch."""
    n = voice.shape[0]
    carrier = np.random.default_rng(3).standard_normal(2 * n)
    return _norm_loop(_envelope_transfer(np.concatenate((voice, voice)), carrier, sr, smooth=13), n, sr, 0.6)


def _stutter(x: np.ndarray, beats: float, bpm: float, sr: int) -> np.ndarray:
    """Rhythmic gate: each step is open for its first 55 %, with short ramps (no clicks)."""
    n = x.shape[-1]
    step = max(64.0, beats * 60.0 / bpm * sr)
    ph = (np.arange(n) % step) / step
    ramp = min(0.2, 0.004 * sr / step)
    g = np.clip(ph / ramp, 0.0, 1.0) * np.clip((0.55 - ph) / ramp, 0.0, 1.0)
    return (x * g.astype(F32)).astype(F32)


def _chain(preset: str, bpm: float) -> pb.Pedalboard:
    eighth = 30.0 / bpm
    R = lambda size, wet, damp=0.4, dry=0.5: pb.Reverb(room_size=size, damping=damp, wet_level=wet, dry_level=dry, width=1.0)
    C = lambda thr=-18, ratio=3: pb.Compressor(threshold_db=thr, ratio=ratio, attack_ms=5, release_ms=130)
    if preset == "bright_pop_female":
        return pb.Pedalboard([
            pb.HighpassFilter(120), C(-20, 4), pb.PeakFilter(cutoff_frequency_hz=3500, gain_db=3.0, q=0.9),
            pb.HighShelfFilter(cutoff_frequency_hz=9000, gain_db=5.0), pb.Gain(4.0),
            pb.Chorus(rate_hz=0.7, depth=0.15, mix=0.15), pb.Delay(delay_seconds=eighth, feedback=0.25, mix=0.08),
            R(0.45, 0.07, 0.35)])
    if preset == "hard_tune":
        return pb.Pedalboard([
            pb.HighpassFilter(110), C(-22, 5), pb.PeakFilter(cutoff_frequency_hz=2800, gain_db=2.5, q=0.8),
            pb.HighShelfFilter(cutoff_frequency_hz=8500, gain_db=4.0), pb.Gain(4.0),
            pb.Delay(delay_seconds=eighth * 2, feedback=0.3, mix=0.12), R(0.5, 0.08)])
    if preset == "soft_tune":
        return pb.Pedalboard([pb.HighpassFilter(95), C(-19, 3), pb.HighShelfFilter(cutoff_frequency_hz=9000, gain_db=2.5),
                              pb.Gain(3.0), R(0.4, 0.06, 0.45)])
    if preset == "warm_tube":
        return pb.Pedalboard([
            pb.HighpassFilter(70), pb.LowShelfFilter(cutoff_frequency_hz=220, gain_db=3.5), pb.Distortion(drive_db=7),
            pb.Gain(-4.0), C(-20, 4), pb.HighShelfFilter(cutoff_frequency_hz=7000, gain_db=-2.0), R(0.3, 0.04, 0.6)])
    if preset == "double_track":
        return pb.Pedalboard([pb.HighpassFilter(95), C(-20, 3.5), pb.HighShelfFilter(cutoff_frequency_hz=9000, gain_db=2.5),
                              pb.Gain(3.0), R(0.35, 0.05)])
    if preset == "telephone_lofi":
        return pb.Pedalboard([
            pb.HighpassFilter(420), pb.LowpassFilter(3200), C(-24, 6), pb.Distortion(drive_db=14),
            pb.Bitcrush(bit_depth=9), pb.HighpassFilter(380), pb.LowpassFilter(3400), pb.Gain(-6.0)])
    if preset == "megaphone":
        return pb.Pedalboard([
            pb.HighpassFilter(600), pb.LowpassFilter(4200), pb.PeakFilter(cutoff_frequency_hz=1800, gain_db=8.0, q=1.6),
            pb.Distortion(drive_db=24), pb.HighpassFilter(550), pb.LowpassFilter(4500), C(-20, 8), pb.Gain(-9.0),
            pb.Delay(delay_seconds=0.085, feedback=0.15, mix=0.12)])
    if preset == "radio_am":
        return pb.Pedalboard([
            pb.HighpassFilter(300), pb.LowpassFilter(2600), C(-26, 8), pb.Distortion(drive_db=9),
            pb.Bitcrush(bit_depth=10), pb.PeakFilter(cutoff_frequency_hz=1200, gain_db=5.0, q=1.2),
            pb.LowpassFilter(2800), pb.Gain(-4.0)])
    if preset == "tape_wobble":
        return pb.Pedalboard([
            pb.HighpassFilter(80), pb.Distortion(drive_db=6), pb.LowpassFilter(6500),
            pb.LowShelfFilter(cutoff_frequency_hz=200, gain_db=2.0), C(-18, 3), pb.Gain(-2.0), R(0.3, 0.05, 0.7)])
    if preset == "underwater":
        return pb.Pedalboard([
            pb.LowpassFilter(650), pb.LowpassFilter(900), pb.Chorus(rate_hz=0.35, depth=0.6, centre_delay_ms=14, mix=0.5),
            pb.Phaser(rate_hz=0.2, depth=0.7, mix=0.4), pb.Gain(8.0), R(0.8, 0.2, 0.8, 0.4)])
    if preset == "lush_choir":
        return pb.Pedalboard([
            pb.HighpassFilter(110), C(-22, 3), pb.LowpassFilter(9500),
            pb.Chorus(rate_hz=0.5, depth=0.35, centre_delay_ms=12, mix=0.4), pb.Gain(3.0), R(0.88, 0.2, 0.3, 0.4)])
    if preset in ("gospel_stack", "barbershop"):
        big = preset == "gospel_stack"
        return pb.Pedalboard([pb.HighpassFilter(100), C(-21, 3.5), pb.HighShelfFilter(cutoff_frequency_hz=8000, gain_db=2.0),
                              pb.Gain(3.0), R(0.7 if big else 0.3, 0.14 if big else 0.05, 0.4)])
    if preset in ("robot_vocoder", "talkbox"):
        return pb.Pedalboard([
            pb.HighpassFilter(100), C(-18, 4), pb.Chorus(rate_hz=0.3, depth=0.2, mix=0.25 if preset == "robot_vocoder" else 0.1),
            pb.Gain(3.0), R(0.4, 0.06, 0.5)])
    if preset == "alien":
        return pb.Pedalboard([
            pb.HighpassFilter(150), pb.Phaser(rate_hz=0.4, depth=0.8, feedback=0.6, mix=0.5),
            pb.Chorus(rate_hz=2.2, depth=0.4, centre_delay_ms=5, mix=0.4), C(-20, 4), pb.Gain(3.0),
            pb.Delay(delay_seconds=eighth * 1.5, feedback=0.4, mix=0.18), R(0.7, 0.14)])
    if preset == "whisper":
        return pb.Pedalboard([pb.HighpassFilter(250), pb.HighShelfFilter(cutoff_frequency_hz=6000, gain_db=4.0), C(-22, 4),
                              pb.Gain(3.0), pb.Delay(delay_seconds=eighth, feedback=0.3, mix=0.12), R(0.7, 0.16)])
    if preset == "deep_voice":
        return pb.Pedalboard([pb.HighpassFilter(55), pb.LowShelfFilter(cutoff_frequency_hz=180, gain_db=3.0), C(-20, 4),
                              pb.Gain(3.0), R(0.35, 0.05)])
    if preset == "helium":
        return pb.Pedalboard([pb.HighpassFilter(180), C(-20, 4), pb.HighShelfFilter(cutoff_frequency_hz=8000, gain_db=2.0),
                              pb.Gain(3.0), R(0.3, 0.04)])
    if preset == "monster":
        return pb.Pedalboard([
            pb.HighpassFilter(40), pb.LowShelfFilter(cutoff_frequency_hz=160, gain_db=5.0), pb.Distortion(drive_db=16),
            pb.LowpassFilter(5200), C(-22, 6), pb.Gain(-7.0), R(0.75, 0.14, 0.6)])
    if preset == "cathedral":
        return pb.Pedalboard([pb.HighpassFilter(110), C(-20, 3), pb.Gain(3.0), R(0.97, 0.34, 0.25, 0.35)])
    if preset == "dream_shimmer":
        return pb.Pedalboard([pb.HighpassFilter(110), C(-20, 3), pb.Chorus(rate_hz=0.4, depth=0.3, mix=0.3), pb.Gain(3.0),
                              pb.Delay(delay_seconds=eighth * 3, feedback=0.45, mix=0.2), R(0.93, 0.3, 0.2, 0.38)])
    if preset == "slapback":
        return pb.Pedalboard([pb.HighpassFilter(100), C(-19, 3.5), pb.Distortion(drive_db=4), pb.Gain(1.0),
                              pb.Delay(delay_seconds=0.115, feedback=0.08, mix=0.4), R(0.3, 0.04)])
    if preset == "stutter_gate":
        return pb.Pedalboard([pb.HighpassFilter(110), C(-22, 5), pb.HighShelfFilter(cutoff_frequency_hz=8000, gain_db=3.0),
                              pb.Gain(3.0), pb.Delay(delay_seconds=eighth * 1.5, feedback=0.35, mix=0.16), R(0.5, 0.08)])
    if preset == "reverse":
        return pb.Pedalboard([pb.HighpassFilter(110), C(-20, 3), pb.Gain(3.0), R(0.85, 0.24, 0.3, 0.4)])
    return pb.Pedalboard([           # dry_studio
        pb.HighpassFilter(90), pb.Compressor(threshold_db=-18, ratio=3, attack_ms=6, release_ms=140),
        pb.HighShelfFilter(cutoff_frequency_hz=9000, gain_db=2.0), pb.Gain(3.0),
        pb.Reverb(room_size=0.3, damping=0.5, wet_level=0.035, dry_level=0.5, width=1.0),
    ])


def _voice_conversion_hook(stereo: np.ndarray, sr: int, cfg: VocalConfig) -> np.ndarray:
    """Optional external voice-conversion service. POSTs the styled take as WAV and expects
    a WAV back; any failure silently keeps the local result."""
    if not VOICE_CONVERSION_WEBHOOK:
        return stereo
    try:
        import io
        import urllib.request

        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, stereo.T, sr, format="WAV", subtype="PCM_16")
        req = urllib.request.Request(VOICE_CONVERSION_WEBHOOK, data=buf.getvalue(), method="POST", headers={
            "Content-Type": "audio/wav", "X-Vocal-Preset": cfg.vocal_preset,
            **({"Authorization": f"Bearer {VOICE_CONVERSION_API_KEY}"} if VOICE_CONVERSION_API_KEY else {})})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data, rsr = sf.read(io.BytesIO(resp.read()), dtype="float32", always_2d=True)
        out = data.T if data.shape[1] == 2 else np.repeat(data.T, 2, axis=0)
        return _fit(out, stereo.shape[1]) if rsr == sr else stereo
    except Exception as e:
        log.warning("voice conversion webhook failed: %s", e)
        return stereo


def follows_harmony(cfg: VocalConfig) -> str:
    """What a rendered voice depends on besides its own settings: "" (nothing), "key" or "chords"."""
    preset = cfg.vocal_preset if cfg.vocal_preset in _LIB else match_preset(cfg.vocal_preset)
    tuned = cfg.autotune_strength > 0.01 or preset in ("robot_vocoder", "talkbox") or any(
        v in _HARMONY_STEPS for v in cfg.add_harmonies)
    if preset == "robot_vocoder" or (tuned and cfg.tune_to == "chords"):
        return "chords"
    return "key" if tuned else ""


def render_vocal(raw: np.ndarray, cfg: VocalConfig, song: SongState, loop_beats: float, sr: int = SAMPLE_RATE,
                 transpose: int = 0) -> np.ndarray:
    """raw: mono loop exactly one loop long, already rotated onto the bar grid. -> (2, n) stereo.
    `transpose` moves the voice with the song: tuning and harmonies aim at the key it lands in."""
    x = np.asarray(raw, dtype=F32)
    n = x.shape[0]
    pk = float(np.max(np.abs(x))) if n else 0.0
    if pk < 1e-5:
        return np.zeros((2, n), dtype=F32)
    x = x * (0.7 / pk)
    if cfg.reverse:
        x = np.ascontiguousarray(x[::-1])
    preset = cfg.vocal_preset if cfg.vocal_preset in _LIB else match_preset(cfg.vocal_preset)
    voices = [v for v in cfg.add_harmonies if v in HARMONY_VOICES]
    formant = cfg.formant_shift
    autotune = cfg.autotune_strength
    speed = cfg.retune_speed
    if preset == "robot_vocoder":
        autotune = max(autotune, 1.0)
    if preset == "talkbox":
        autotune, speed = max(autotune, 1.0), min(speed, 0.08)

    pitch = cfg.semitone_shift + transpose
    need_pitch = autotune > 0.01 or any(v in _HARMONY_STEPS for v in voices) or preset == "talkbox"
    corr = None
    harm: dict[str, np.ndarray] = {}
    midi = None
    if need_pitch:
        midi = _pitch_frames(x, sr) + transpose
        chords = None
        if cfg.tune_to == "chords":
            tl = ChordTimeline.from_song(song)
            beats_per_frame = HOP / TRACK_SR * song.bpm / 60.0
            chords = lambda i: tl.chord_at((i * beats_per_frame) % max(loop_beats, 1e-6))
        corr_f, harm_f = tuning_curves(midi, song.key, song.mode, voices, cfg.tune_to, speed, chords)
        corr = _per_sample(corr_f, n, sr)
        harm = {v: _per_sample(c, n, sr) for v, c in harm_f.items()}

    lead_curve = pitch + (corr * autotune if corr is not None and autotune > 0.01 else 0.0)
    if preset in ("tape_wobble", "underwater"):               # slow wow plus a faster flutter
        t = np.arange(n) / sr
        depth = 0.35 if preset == "tape_wobble" else 0.2
        lead_curve = lead_curve + depth * np.sin(2 * math.pi * 0.7 * t) + depth * 0.25 * np.sin(2 * math.pi * 5.3 * t)
    lead = shift_formants(x, lead_curve if not np.isscalar(lead_curve) else float(lead_curve), formant, sr)

    mix = _stereo(lead)
    if preset == "robot_vocoder":
        mix = _stereo(_vocoder(lead, song, loop_beats, sr)) * 0.85 + _stereo(lead) * 0.35
    elif preset == "talkbox":
        tuned = midi + (corr_f if corr is not None else 0.0) + cfg.semitone_shift
        mix = _stereo(_talkbox(lead, tuned, sr)) * 0.95 + _stereo(lead) * 0.12
    elif preset == "whisper":
        mix = _stereo(_whisper(lead, sr)) * 0.9 + _stereo(lead) * 0.1
    elif preset == "alien":
        t = np.arange(n) / sr
        mix = _stereo((lead * np.sin(2 * math.pi * 72.0 * t)).astype(F32)) * 0.8 + _stereo(lead) * 0.45
    elif preset == "radio_am":
        t = np.arange(n) / sr
        hiss = (np.random.default_rng(4).standard_normal(n) * 0.012).astype(F32)
        mix = _stereo((lead * (1.0 + 0.12 * np.sin(2 * math.pi * 0.6 * t)) + hiss).astype(F32))
    elif preset == "monster":
        mix = mix + _stereo(shift(lead, -12.0, sr, preserve_formants=False), 0.0, 9.0, sr) * 0.6
    elif preset == "dream_shimmer":
        mix = mix + _stereo(shift(lead, 12.0, sr), -0.5, 40.0, sr) * 0.28 + _stereo(shift(lead, 12.07, sr), 0.5, 65.0, sr) * 0.28

    pans = [-0.65, 0.65, -0.35, 0.35, -0.8, 0.8]
    harmony_formant = formant + (1.5 if preset == "bright_pop_female" else 0.0)
    for i, v in enumerate(voices):
        tune = corr * max(autotune, 0.85) if corr is not None else 0.0     # harmonies are always tuned
        if v in _HARMONY_FIXED:
            curve = pitch + _HARMONY_FIXED[v] + tune
        else:
            curve = pitch + harm[v] + tune
        hv = shift_formants(x, curve if not np.isscalar(curve) else float(curve), harmony_formant, sr)
        level = 0.42 if v in _HARMONY_FIXED else 0.55
        mix = mix + _stereo(hv, pans[i % len(pans)], 12.0 + 7.0 * i, sr) * level

    if cfg.doubler > 0.01:                                    # two more "takes": detuned, late, hard left / right
        d = float(cfg.doubler)
        mix = mix + (_stereo(shift(lead, 0.09, sr), -0.85, 14.0, sr) + _stereo(shift(lead, -0.11, sr), 0.85, 23.0, sr)) * (0.6 * d)
        mix = mix * (1.0 / (1.0 + 0.35 * d))

    if preset == "lush_choir":
        for i, cents in enumerate((-16.0, -8.0, 7.0, 15.0)):
            mix = mix + _stereo(shift(lead, cents / 100.0, sr), pans[i], 18.0 + 9.0 * i, sr) * 0.5
        mix = mix + _stereo(shift(lead, -12.0, sr), 0.0, 25.0, sr) * 0.3
        mix = mix * 0.6

    if cfg.stutter_beats > 0.01:
        mix = _stutter(mix, cfg.stutter_beats, song.bpm, sr)

    # run the character chain over two passes of the loop and keep the second, so reverb and
    # delay tails wrap around the loop point instead of being cut off
    board = _chain(preset, song.bpm)
    twice = np.concatenate((mix, mix), axis=1).astype(F32)
    out = loop_from_two_passes(_fit(board(twice, sr), 2 * n), n, sr)
    m = float(np.max(np.abs(out)))
    if m > 1e-6:
        out = out * (0.8 / m)
    out = _voice_conversion_hook(out.astype(F32), sr, cfg)
    return np.ascontiguousarray(out, dtype=F32)
