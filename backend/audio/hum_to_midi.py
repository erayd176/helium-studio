"""Monophonic pitch tracking (librosa pYIN) -> scale-quantized NoteEvents.

Hum or sing a line; it comes back as MIDI snapped to the session key and rhythmic grid,
ready to be played by any synth.
"""
from __future__ import annotations

import logging
import math

import numpy as np

from backend.ai.music_theory import chord_tones, snap_to_scale
from backend.state.models import NoteEvent

log = logging.getLogger("helium.hum")

TRACK_SR = 22050
HOP = 256            # 11.6 ms at 22.05 kHz


_decoder_patched = False


def _unblock_decoder() -> None:
    """librosa compiles pYIN's Viterbi decoder without `nogil`, so decoding a take holds Python's
    lock from start to end (measured: 1.5 s for a 4-bar hum, 2.8 s for 8 bars) and the render
    thread, which needs the lock every block, goes silent for that long. Recompile the very same
    function with the lock released: identical output, other threads wait about 12 ms at most."""
    global _decoder_patched
    if _decoder_patched:
        return
    _decoder_patched = True
    try:
        import numba
        import librosa.sequence as seq
        py = getattr(seq._viterbi, "py_func", None)
        if py is None:
            log.warning("pitch decoder is not a numba function; the music may pause while a take is analysed")
            return
        seq._viterbi = numba.njit(nogil=True)(py)
    except Exception as e:  # pragma: no cover
        log.warning("could not unblock the pitch decoder (%s); the music may pause while a take is analysed", e)


QUICK_FRAME = 512    # 23 ms: short enough to see the dip of a "d" between two notes


def _at_track_rate(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if sr != TRACK_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TRACK_SR, res_type="soxr_hq")
    if y.size < 4096:
        y = np.pad(y, (0, 4096 - y.size))
    return y


def track_pitch(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (midi per frame [nan = unvoiced], rms per frame, frame times in seconds)."""
    return _track(_at_track_rate(y, sr))


def _track(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """track_pitch() for audio that is already at TRACK_SR."""
    import librosa

    _unblock_decoder()
    f0, voiced, prob = librosa.pyin(y, fmin=65.0, fmax=1100.0, sr=TRACK_SR, frame_length=2048, hop_length=HOP,
                                    fill_na=np.nan)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    n = min(len(f0), len(rms))
    f0, voiced, prob, rms = f0[:n], voiced[:n], prob[:n], rms[:n]
    midi = np.full(n, np.nan)
    ok = voiced & np.isfinite(f0) & (prob > 0.35)
    midi[ok] = 69.0 + 12.0 * np.log2(f0[ok] / 440.0)
    times = np.arange(n) * HOP / TRACK_SR
    return midi, rms, times


def warm_up() -> None:
    """pYIN's first call JIT-compiles for several seconds; do it once at startup."""
    try:
        t = np.arange(TRACK_SR // 2) / TRACK_SR
        track_pitch(0.2 * np.sin(2 * math.pi * 220 * t).astype(np.float32), TRACK_SR)
    except Exception as e:  # pragma: no cover
        log.warning("pitch tracker warm-up failed: %s", e)


def segment_notes(midi: np.ndarray, rms: np.ndarray, times: np.ndarray, min_len_s: float = 0.07,
                  quick: np.ndarray | None = None):
    """Split the pitch track into (start_s, end_s, midi_pitch, loudness) notes.

    `quick` is a loudness curve with a short window (QUICK_FRAME). It decides where a note on
    the same pitch is sung again: the 93 ms window of `rms` smears the 40-60 ms dip of a "da"
    or "na", so repeated notes used to come back as one long note."""
    n = len(midi)
    dips = rms if quick is None or len(quick) < n else quick
    if n == 0:
        return []
    peak = float(np.nanmax(rms)) if np.isfinite(rms).any() else 0.0
    if peak <= 1e-5:
        return []
    voiced = np.isfinite(midi) & (rms > 0.06 * peak)
    # light median smoothing of the pitch track (ignoring unvoiced frames)
    sm = midi.copy()
    for i in range(n):
        if voiced[i]:
            w = midi[max(0, i - 2):i + 3]
            w = w[np.isfinite(w)]
            if w.size:
                sm[i] = np.median(w)
    notes = []
    frame = HOP / TRACK_SR
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        start = i
        vals = [sm[i]]
        level = [rms[i]]
        fast = [dips[i]]
        gap = 0
        drift = 0
        j = i + 1
        while j < n:
            if not voiced[j]:
                gap += 1
                if gap > 3:                       # ~35 ms of silence ends the note
                    break
                j += 1
                continue
            gap = 0
            centre = float(np.median(vals))
            if abs(sm[j] - centre) > 0.75:
                drift += 1
                if drift >= 3:                    # pitch really moved: new note starts 3 frames back
                    j -= 2
                    break
            else:
                drift = 0
                vals.append(sm[j])
                # re-articulation of the same pitch: loudness dips then recovers
                if len(fast) > 6 and dips[j] > 1.8 * min(fast[-4:]) and min(fast[-4:]) < 0.45 * float(np.mean(fast)):
                    break
            level.append(rms[j])
            fast.append(dips[j])
            j += 1
        end = max(start + 1, j - gap)
        if (end - start) * frame >= min_len_s and vals:
            notes.append((float(times[start]), float(times[min(end, n - 1)]), float(np.median(vals)),
                          float(np.mean(level)) / peak))
        i = max(end, start + 1)
    return notes


def analyse(y: np.ndarray, sr: int) -> list[tuple[float, float, float, float]]:
    """The slow half: pitch-track a take and cut it into notes (start s, end s, midi, loudness).
    The result can be read into notes again and again with different settings."""
    import librosa

    y = _at_track_rate(y, sr)
    midi, rms, times = _track(y)
    quick = librosa.feature.rms(y=y, frame_length=QUICK_FRAME, hop_length=HOP)[0]
    return segment_notes(midi, rms, times, quick=quick)


def hum_to_notes(y: np.ndarray, sr: int, bpm: float, key: str, mode: str, grid: float = 0.25,
                 total_beats: float = 16.0, start_beat: float = 0.0, center: int | None = None,
                 snap: str = "scale", strength: float = 1.0, chord_at=None) -> list[NoteEvent]:
    """Full pipeline: analyse() then segments_to_notes()."""
    return segments_to_notes(analyse(y, sr), bpm, key, mode, grid, total_beats, start_beat, center, snap, strength, chord_at)


def segments_to_notes(segs: list, bpm: float, key: str, mode: str, grid: float = 0.25,
                      total_beats: float = 16.0, start_beat: float = 0.0, center: int | None = None,
                      snap: str = "scale", strength: float = 1.0, chord_at=None) -> list[NoteEvent]:
    """`start_beat` is where in the global bar grid the take began, so notes land where they
    were sung relative to the music. `center` re-registers the line by whole octaves (72 for a
    lead, 40 for a bass ...).

    `snap`: "scale" keeps every note in the key, "chromatic" keeps exactly what was sung (to the
    nearest semitone), "chords" pulls long notes onto the chord playing underneath
    (`chord_at(beat) -> Chord`). `strength` 1 puts note starts on the grid, 0 leaves the timing
    as performed, in between moves them part of the way."""
    if not segs:
        return []
    if center is not None:
        med = float(np.median([s[2] for s in segs]))
        shift = 12 * round((center - med) / 12.0)
    else:
        shift = 0
    grid = max(0.0625, float(grid))
    strength = max(0.0, min(1.0, float(strength)))
    bps = bpm / 60.0
    out: list[NoteEvent] = []
    for start, end, pitch, loud in segs:
        raw0, raw1 = start_beat + start * bps, start_beat + end * bps     # positions on the song's grid
        q0 = round(raw0 / grid) * grid
        q1 = round(raw1 / grid) * grid
        b0 = raw0 + (q0 - raw0) * strength
        b1 = raw1 + (q1 - raw1) * strength
        dur = max(grid if strength > 0.5 else 0.08, b1 - b0)
        beat = round(b0 % total_beats, 4)
        if beat >= total_beats - 1e-4:
            beat = 0.0
        if snap == "chromatic":
            p = int(round(pitch + shift))
        elif snap == "chords" and chord_at is not None:
            p = snap_to_scale(pitch + shift, key, mode)
            if dur >= 0.5:                                   # passing notes may stay outside the chord
                tones = chord_tones(chord_at(beat), int(pitch + shift) - 7, int(pitch + shift) + 7)
                near = [t for t in tones if abs(t - (pitch + shift)) <= 2.2]
                if near:
                    p = min(near, key=lambda t: abs(t - (pitch + shift)))
        else:
            p = snap_to_scale(pitch + shift, key, mode)
        vel = int(max(50, min(122, 58 + 70 * math.sqrt(max(0.0, loud)))))
        if out and abs(out[-1].beat - beat) < 1e-6:          # two notes quantized onto the same slot
            if out[-1].pitch == p:
                continue
            beat = (beat + grid) % total_beats
        out.append(NoteEvent(beat=beat, duration=round(min(dur, total_beats), 4), pitch=int(max(0, min(127, p))), velocity=vel))
    # trim overlaps so a mono line stays mono
    out.sort(key=lambda n: n.beat)
    for a, b in zip(out, out[1:]):
        if a.beat + a.duration > b.beat + 1e-6:
            a.duration = max(min(grid * 0.5, 0.06), round(b.beat - a.beat, 4))
    return out
