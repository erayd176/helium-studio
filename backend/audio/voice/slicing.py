"""Cutting a sung phrase out of a recording, and laying it into a loop.

The model says roughly where the singing is. The exact cut is made here, between words, and the
phrase goes back to where on the loop it was sung."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.audio.voice.analysis import db, frame_rms

F32 = np.float32
HOP_S = 0.010
PRE_S, TAIL_S = 0.022, 0.035       # air kept before the first and after the last sound
REACH_S = 0.24                     # how far a cut may move outward to get out of a syllable


def _curve(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """(loudness per 10 ms in dB, the level under which it is quiet)"""
    e = db(frame_rms(y, int(0.020 * sr), int(HOP_S * sr)))
    lo, hi = np.percentile(e, (10, 95))
    return e, float(min(max(lo + 8.0, hi - 34.0), hi - 12.0))


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    edge = np.flatnonzero(np.diff(np.concatenate(([0], on.astype(np.int8), [0]))))
    return list(zip(edge[::2], edge[1::2]))


def refine(y: np.ndarray, sr: int, start_s: float, end_s: float) -> tuple[float, float] | None:
    """Move both cuts to the nearest good place. In the middle of a syllable a cut goes outward, but
    only to the next quiet frame or dip, never across a pause into the word before. In silence it
    goes inward to the first sound. None when nothing is sung in between."""
    total = y.shape[0] / sr
    a_s, b_s = max(0.0, min(start_s, end_s)), min(total, max(start_s, end_s))
    e, quiet = _curve(y, sr)
    n = len(e)
    on = e > quiet
    a, b = min(n - 1, int(round(a_s / HOP_S))), min(n - 1, int(round(b_s / HOP_S)))
    if b - a < 5 or not on[a:b + 1].any():
        return None

    def out_of_syllable(i: int, step: int) -> int:
        """From inside a sound, walk outward to a quiet frame or a real dip."""
        low, at = e[i], i
        for k in range(1, int(REACH_S / HOP_S) + 1):
            j = i + step * k
            if j < 0 or j >= n:
                return max(0, min(n - 1, j - step))
            if not on[j]:
                return j
            if e[j] < low:
                low, at = e[j], j
            elif e[j] > low + 5.0 and at != i:                # past a valley: another syllable begins
                return at
        return at if low < e[i] - 3.0 else i

    if on[a]:
        a = out_of_syllable(a, -1)
    if on[b]:
        b = out_of_syllable(b, +1)
    # isolated clicks at either end: a lip or a key, not a syllable
    runs = [(p, q) for p, q in _runs(on[a:b + 1])]
    while len(runs) > 1 and runs[0][1] - runs[0][0] < 5 and runs[1][0] - runs[0][1] >= 12:
        runs.pop(0)
    while len(runs) > 1 and runs[-1][1] - runs[-1][0] < 5 and runs[-1][0] - runs[-2][1] >= 12:
        runs.pop()
    if not runs:
        return None
    first, last = a + runs[0][0], a + runs[-1][1]             # last: first quiet frame after the sound
    # a little air, only where it is quiet
    p = first
    while p > 0 and first - p < round(PRE_S / HOP_S) and not on[p - 1]:
        p -= 1
    q = last
    while q < n - 1 and q - last < round(TAIL_S / HOP_S) and not on[min(n - 1, q + 1)]:
        q += 1
    return _zero(y, sr, p * HOP_S), _zero(y, sr, min(total, q * HOP_S))


def _zero(y: np.ndarray, sr: int, s: float) -> float:
    """The nearest zero crossing within 5 ms."""
    i, r = int(round(s * sr)), int(0.005 * sr)
    a, b = max(1, i - r), min(y.shape[0] - 1, i + r)
    if b <= a:
        return max(0.0, min(s, y.shape[0] / sr))
    z = np.flatnonzero(np.signbit(y[a:b]) != np.signbit(y[a - 1:b - 1]))
    return (a + int(z[np.argmin(np.abs(z + a - i))])) / sr if z.size else i / sr


@dataclass
class Slice:
    audio: np.ndarray
    start_s: float           # where in the recording it was cut
    end_s: float
    gate_db: float           # everything under this is the room


def cut(y: np.ndarray, sr: int, start_s: float, end_s: float, exact: bool = False) -> Slice | None:
    """The phrase between the two times: cut cleanly, without DC, at a healthy level."""
    span = (start_s, end_s) if exact else refine(y, sr, start_s, end_s)
    if span is None:
        return None
    x = np.array(y[int(round(span[0] * sr)):int(round(span[1] * sr))], dtype=F32)
    if x.size < int(0.04 * sr):
        return None
    x -= x.mean()
    peak = float(np.abs(x).max())
    if peak < 1e-3:
        return None
    gain = min(10 ** (24.0 / 20.0), 10 ** (-3.0 / 20.0) / peak)       # a whisper is not blown up into hiss
    x *= F32(gain)
    k = min(x.size // 2, max(2, int(0.002 * sr)))
    ramp = np.linspace(0.0, 1.0, k, dtype=F32)
    x[:k] *= ramp
    x[-k:] *= ramp[::-1]
    e = db(frame_rms(y, int(0.020 * sr), int(HOP_S * sr)))
    floor = float(np.percentile(e, 8)) + 20.0 * np.log10(gain)
    return Slice(x, span[0], span[1], float(np.clip(floor + 7.0, -56.0, -32.0)))


def lead_in(x: np.ndarray, sr: int) -> float:
    """Seconds from the start of a slice to the moment that is felt as its beat: where the first
    vowel has come up, not where the "s" before it starts. At most 120 ms."""
    from scipy import signal
    head = x[: int(0.4 * sr)]
    if head.size < 256:
        return 0.0
    sos = signal.butter(2, [120.0, 2500.0], "bandpass", fs=sr, output="sos")
    hop = int(0.002 * sr)
    e = frame_rms(signal.sosfiltfilt(sos, head), int(0.012 * sr), hop)
    top = float(e[: int(0.25 / 0.002)].max())
    i = int(np.argmax(e > 0.5 * top))
    return min(0.120, i * hop / sr)


def lay(pieces: list[tuple[np.ndarray, int]], n: int, sr: int) -> np.ndarray:
    """Pieces (audio, first sample) onto a loop of n samples.

    The loop is a circle: what runs past its end goes on at the start, and since the player reads it
    as a circle too, there is no seam to repair. Nothing is ever longer than the loop, and a piece
    that is reached by the next one makes room for it."""
    out = np.zeros(n, dtype=F32)
    order = sorted(((int(at) % n, x) for x, at in pieces if x.size), key=lambda p: p[0])
    fade = max(2, int(0.005 * sr))
    for i, (at, x) in enumerate(order):
        room = n if len(order) == 1 else (order[(i + 1) % len(order)][0] - at - 1) % n + 1
        limit = min(n, room + (fade if len(order) > 1 else 0))
        if x.size > limit:
            x = x[:limit].copy()
            x[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=F32)
        end = at + x.size
        if end <= n:
            out[at:end] += x
        else:
            k = n - at
            out[at:] += x[:k]
            out[:end - n] += x[k:]
    return out
