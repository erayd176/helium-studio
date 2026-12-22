"""Turn recordings into playable material.

  * `build_voice_sample`  one sung / hummed / whistled note  ->  a looped, pitched sample for the
                           voice_sampler instrument
  * `beatbox_to_notes`    a beatboxed pattern  ->  kick / snare / hat notes on the General MIDI map
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np

from backend.audio.hum_to_midi import HOP, TRACK_SR, track_pitch
from backend.state.models import NoteEvent

log = logging.getLogger("helium.sampling")


# ------------------------------------------------------------------ one note -> instrument
def build_voice_sample(y: np.ndarray, sr: int) -> dict | None:
    """-> {"audio", "root", "loop_start", "loop_end"} or None when no steady note was found."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if y.size < sr // 4:
        return None
    midi, rms, times = track_pitch(y, sr)
    peak = float(np.nanmax(rms)) if rms.size else 0.0
    if peak < 1e-4:
        return None
    ok = np.isfinite(midi) & (rms > 0.12 * peak)
    if ok.sum() < 8:
        return None
    centre = float(np.median(midi[ok]))
    steady = ok & (np.abs(midi - centre) < 0.8)
    # longest run of steady frames (small gaps allowed)
    best, cur_start, gap, best_run = (0, 0), None, 0, 0
    for i, s in enumerate(steady):
        if s:
            if cur_start is None:
                cur_start = i
            gap = 0
            if i - cur_start + 1 > best_run:
                best_run, best = i - cur_start + 1, (cur_start, i + 1)
        elif cur_start is not None:
            gap += 1
            if gap > 4:
                cur_start = None
    f0_frame, f1_frame = best
    frame_s = HOP / TRACK_SR
    if (f1_frame - f0_frame) * frame_s < 0.18:
        return None
    root = float(np.median(midi[f0_frame:f1_frame][steady[f0_frame:f1_frame]]))
    period = sr / (440.0 * 2.0 ** ((root - 69.0) / 12.0))

    a = max(0, int(f0_frame * frame_s * sr) - int(0.03 * sr))        # keep the consonant / breath before it
    b = min(y.size, int(f1_frame * frame_s * sr))
    seg = y[a:b].astype(np.float64)
    seg -= seg.mean()
    n = seg.size
    fade_in = min(n // 8, int(0.004 * sr))
    seg[:fade_in] *= np.linspace(0.0, 1.0, fade_in)

    # sustain loop inside the steady part: a whole number of periods, end matched to the start
    ls = int(n * 0.35)
    want = max(period * 8, min(n * 0.55, 1.2 * sr))
    k = max(4, int(round(want / period)))
    le0 = ls + int(round(k * period))
    while le0 >= n - 8 and k > 4:
        k -= 1
        le0 = ls + int(round(k * period))
    if le0 >= n - 8:
        ls = max(8, n - 8 - int(round(k * period)))
        le0 = n - 8
    win = max(32, int(period * 2))
    ref = seg[ls:ls + win]
    best_le, best_err = le0, None
    search = int(period * 0.6) + 2
    for cand in range(max(ls + win, le0 - search), min(n - win - 1, le0 + search)):
        err = float(np.sum((seg[cand:cand + win] - ref) ** 2))
        if best_err is None or err < best_err:
            best_err, best_le = err, cand
    le = best_le
    xf = int(min(ls - 1, 0.03 * sr, (le - ls) * 0.4))                 # crossfade so the wrap is inaudible
    if xf > 8:
        w = np.linspace(0.0, 1.0, xf)
        seg[le - xf:le] = seg[le - xf:le] * (1.0 - w) + seg[ls - xf:ls] * w
    out = np.concatenate((seg[:le], seg[ls:ls + 4]))                   # guard samples for interpolation
    pk = float(np.abs(out).max())
    if pk < 1e-5:
        return None
    out *= 0.9 / pk
    return {"audio": out.astype(np.float32), "root": round(root, 3), "loop_start": int(ls), "loop_end": int(le)}


def save_voice_sample(sample: dict, path: Path, sr: int) -> None:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), sample["audio"], sr, subtype="FLOAT")
    path.with_suffix(".json").write_text(json.dumps(
        {"root": sample["root"], "loop_start": sample["loop_start"], "loop_end": sample["loop_end"]}), encoding="utf-8")


def load_voice_sample(path: str | Path, root: float | None = None) -> dict | None:
    try:
        import soundfile as sf
        path = Path(path)
        audio, _sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        meta = {}
        side = path.with_suffix(".json")
        if side.exists():
            meta = json.loads(side.read_text(encoding="utf-8"))
        n = len(audio)
        return {"audio": audio, "root": float(meta.get("root") or root or 60.0),
                "loop_start": int(meta.get("loop_start") or n // 2), "loop_end": int(meta.get("loop_end") or n - 2)}
    except Exception as e:
        log.warning("could not load voice sample %s: %s", path, e)
        return None


# ------------------------------------------------------------------ beatbox -> drums
KICK, SNARE, HAT, OPEN_HAT = 36, 38, 42, 46


def beatbox_to_notes(y: np.ndarray, sr: int, bpm: float, grid: float = 0.25, total_beats: float = 16.0,
                     start_beat: float = 0.0, strength: float = 1.0) -> list[NoteEvent]:
    """Onsets -> kick / snare / hat by how low, how noisy and how long each sound is.

    The classes are relative to the take itself (the darkest hits become kicks, the brightest
    short ones hats), so it adapts to any voice and any microphone.
    """
    import librosa

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if sr != TRACK_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TRACK_SR, res_type="soxr_hq")
        sr = TRACK_SR
    pk = float(np.abs(y).max()) if y.size else 0.0
    if pk < 1e-4:
        return []
    hop = 128
    lead = int(0.06 * sr)                      # silence in front, so a hit right on beat one is still an onset
    y = np.concatenate((np.zeros(lead, dtype=np.float32), y))
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median, fmax=8000)
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, backtrack=True, units="samples",
                                        delta=0.12, wait=max(1, int(0.07 * sr / hop)))
    if len(onsets) == 0:
        return []
    feats = []
    f = np.fft.rfftfreq(2048, 1.0 / sr)
    frames = np.sqrt(np.mean(y[: (y.size // 512) * 512].reshape(-1, 512) ** 2, axis=1)) if y.size >= 512 else np.zeros(1)
    floor = float(np.percentile(frames[frames > 0], 20)) if (frames > 0).any() else 0.0
    for i, o in enumerate(onsets):
        end = int(onsets[i + 1]) if i + 1 < len(onsets) else y.size
        seg = y[int(o):min(end, int(o) + int(0.14 * sr))]
        if seg.size < 256:
            continue
        level = float(np.sqrt(np.mean(seg[: int(0.05 * sr)] ** 2)))
        if level < max(0.012 * pk, 3.5 * floor):               # breath and room noise are not hits
            continue
        sp = np.abs(np.fft.rfft(seg * np.hanning(seg.size), 2048)) ** 2
        tot = sp.sum() + 1e-12
        centroid = float((sp * f).sum() / tot)
        low = float(sp[f < 250].sum() / tot)
        high = float(sp[f > 4500].sum() / tot)
        e = np.abs(seg)
        dur = float(np.argmax(np.cumsum(e) > 0.85 * e.sum())) / sr
        feats.append((max(0, int(o) - lead), level, centroid, low, high, dur))
    if not feats:
        return []
    # Group the hits by brightness (in octaves). Start from where kicks, snares and hats usually
    # sit, let the groups move to this voice and microphone, split a group that clearly holds
    # two kinds of sound, and merge groups that turned out to be the same sound.
    cents = np.log2(np.array([x[2] for x in feats]) + 1.0)
    centres = np.log2(np.array([150.0, 2000.0, 7000.0]))
    for _ in range(10):
        lab = np.argmin(np.abs(cents[:, None] - centres[None, :]), axis=1)
        centres = np.array([cents[lab == k].mean() if (lab == k).any() else centres[k] for k in range(3)])
    parts = [np.sort(cents[lab == k]) for k in range(3) if (lab == k).any()]
    while len(parts) < 3:
        best = max(((float(np.diff(g).max()), i) for i, g in enumerate(parts) if g.size >= 2), default=(0.0, -1))
        if best[0] < 0.75:
            break
        g = parts.pop(best[1])
        cut = int(np.argmax(np.diff(g))) + 1
        parts[best[1]:best[1]] = [g[:cut], g[cut:]]
    merged = [parts[0]]
    for g in parts[1:]:
        if float(g.mean() - merged[-1].mean()) < 0.6:
            merged[-1] = np.concatenate((merged[-1], g))
        else:
            merged.append(g)
    cuts = [float((a_[-1] + b_[0]) / 2) for a_, b_ in zip(merged, merged[1:])]
    mids = [2.0 ** float(g.mean()) for g in merged]            # Hz

    def drum_for(c: float, low: float, high: float) -> int:
        k = sum(1 for x in cuts if c > x)
        if len(mids) == 3:
            return (KICK, SNARE, HAT)[k]
        if len(mids) == 2:                                     # two kinds of sound: name them by where they sit
            if mids[0] < 1100:
                return KICK if k == 0 else (HAT if mids[1] > 4800 else SNARE)
            return SNARE if k == 0 else HAT
        hz = 2.0 ** c
        if low > 0.4 or hz < 800:
            return KICK
        return HAT if (high > 0.5 or hz > 4500) else SNARE

    top = max(x[1] for x in feats)
    bps = bpm / 60.0
    out: dict[tuple[float, int], NoteEvent] = {}
    for o, level, centroid, low, high, dur in feats:
        pitch = drum_for(math.log2(centroid + 1.0), low, high)
        if pitch == HAT and dur > 0.085:
            pitch = OPEN_HAT
        t_beats = start_beat + o / sr * bps                    # position on the song's grid
        snapped = round(t_beats / grid) * grid
        b = (t_beats + (snapped - t_beats) * strength) % total_beats
        b = round(b, 4)
        if b >= total_beats - 1e-4:
            b = 0.0
        vel = int(max(55, min(124, 60 + 64 * math.sqrt(level / top))))
        key = (round(b / max(grid, 0.0625)), pitch)
        if key not in out or out[key].velocity < vel:
            out[key] = NoteEvent(beat=b, duration=grid, pitch=pitch, velocity=vel)
    return sorted(out.values(), key=lambda n: (n.beat, n.pitch))
