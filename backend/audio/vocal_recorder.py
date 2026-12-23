"""Bar-locked capture: turn the mic audio of a RecordJob into a seamless, grid-aligned loop.

The engine decides *when* (count-in, start and end on exact bar lines, in timeline samples);
this module pulls the matching audio out of the MicHub with latency compensation, wraps the
tail of the take around the loop point and rotates it onto the global bar grid.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.audio.dsp import cosine_fade
from backend.config import RECORDINGS_DIR, SAMPLE_RATE

log = logging.getLogger("helium.rec")
F32 = np.float32
TAIL_S = 0.30          # audio after the last bar that is folded back onto the loop start


def wait_and_capture(mic, job, latency_ms: float, timeout_s: float = 4.0, pre_s: float = 0.0) -> np.ndarray | None:
    """After the job is captured: wait for the (late-arriving) mic audio, return the take as
    mono float32 of exactly loop length + tail. None if the mic delivered nothing.
    `pre_s` also returns that much audio from before the take started (in front), so a note
    or hit that anticipates beat one is not cut off."""
    sr = mic.sr
    n = int(job.t_end - job.t_start)
    tail = int(TAIL_S * sr)
    pre = int(max(0.0, pre_s) * sr)
    lat = latency_ms * sr / 1000.0
    deadline = time.monotonic() + timeout_s + TAIL_S
    while not mic.have_until(job.t_end + tail, lat) and time.monotonic() < deadline:
        time.sleep(0.02)
    if mic.offset is None:
        return None
    return mic.read_timeline(job.t_start - pre, n + tail + pre, lat)


def chirp_delay(take: np.ndarray, chirp: np.ndarray, beats: int, spb: float, sr: int) -> float | None:
    """Seconds between the chirps the studio played on every beat and their arrival in the microphone,
    to the sample. Normalised cross-correlation: how alike, not how loud. None when there is no clear
    match (clapping along, for one)."""
    from scipy import signal
    y = signal.sosfilt(signal.butter(2, 500.0, "highpass", fs=sr, output="sos"), np.asarray(take, dtype=np.float64))
    m = chirp.shape[0]
    if y.shape[0] < m + int(spb):
        return None
    c = np.asarray(chirp, dtype=np.float64)
    c = c / np.sqrt(np.sum(c ** 2))
    acc = np.concatenate(([0.0], np.cumsum(y ** 2)))
    alike = np.abs(signal.fftconvolve(y, c[::-1], "valid")) / np.sqrt(acc[m:] - acc[:-m] + 1e-7)
    reach = int(min(0.45 * sr, spb - m))
    starts = np.round(np.arange(beats) * spb).astype(int)
    rows = [alike[a:a + reach] for a in starts if a + reach <= alike.shape[0]]
    if len(rows) < 3:
        return None
    score = np.median(rows, axis=0)                          # a cough hits one beat, the chirp hits them all
    k = int(np.argmax(score))
    return k / sr if score[k] > 0.35 and score[k] > 5.0 * float(np.median(score)) else None


def make_loop(take: np.ndarray, n: int, sr: int = SAMPLE_RATE, pre: int = 0) -> np.ndarray:
    """Seamless loop of n samples from a take laid out as [pre | n | tail].

    The audio that followed the last bar (the tail of the final word) fades out on top of the
    loop start. The `pre` samples sung just before the first bar (a consonant or a breath
    ahead of the beat) are folded onto the loop end, where they lead into the loop start
    exactly as they were sung; without them the head fades in over 10 ms instead. Either way
    the loop point is continuous on both sides."""
    take = np.asarray(take, dtype=F32)
    pre = int(pre) if 1 < pre < n else 0
    lead, take = take[:pre], take[pre:]
    out = take[:n].copy()
    if pre:
        out[n - pre:] += lead * cosine_fade(pre)
    else:
        fade = min(n, int(0.010 * sr))
        if fade > 1:
            out[:fade] *= cosine_fade(fade)
    tail = take[n:]
    m = min(tail.shape[0], n)
    if m > 1:
        out[:m] += tail[:m] * cosine_fade(m)[::-1]
    return out


def rotate_to_grid(loop: np.ndarray, start_beat: float, loop_beats: float, spb: float) -> np.ndarray:
    """A take that started on global beat `start_beat` belongs at (start_beat mod loop) in a
    loop that is locked to the global bar grid."""
    shift = int(round((start_beat % loop_beats) * spb)) % max(1, loop.shape[-1])
    return np.roll(loop, shift, axis=-1) if shift else loop


def remove_dc_and_rumble(x: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    from scipy import signal
    sos = signal.butter(2, 70.0, "highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x).astype(F32)


def save_wav(name: str, data: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """data: mono (n,) or stereo (2, n)."""
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = RECORDINGS_DIR / name
    tmp = path.with_name(f".{name}.tmp")               # a file that is there is a whole file
    sf.write(str(tmp), data.T if data.ndim == 2 else data, sr, subtype="FLOAT", format="WAV")
    tmp.replace(path)
    return path


def load_mono(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.mean(axis=1), dtype=F32), sr


def wav_bytes_16k(x: np.ndarray, sr: int, target_sr: int = 16000) -> bytes:
    """Voice command -> compact 16 kHz mono 16-bit WAV for the model."""
    import io

    from scipy.signal import resample_poly
    import math
    x = np.asarray(x, dtype=F32)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        x = resample_poly(x, target_sr // g, sr // g).astype(F32)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk > 1e-4:
        x = x * min(8.0, 0.89 / pk)            # normalise quiet laptop mics
    buf = io.BytesIO()
    sf.write(buf, x, target_sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
