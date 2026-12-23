"""The studio's own sound, taken out of a recording.

Without headphones the microphone hears the loop as well as the voice, on a laptop as loud as the
voice. A level threshold cannot tell the two apart, but the studio knows to the sample what it
played. So: find that sound in the recording, learn how the speakers and the room change it, and
subtract it. This runs once, after the recording; the voice itself passes unprocessed wherever the
loop is not heard, and on headphones nothing is touched at all."""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

F32 = np.float32
SIZE, HOP = 2048, 512        # 46 ms and 12 ms at 44.1 kHz
TAPS = 9                     # the room is followed for 105 ms
ROUNDS = 4
PART_S = 20.0                # learnt anew this often: people move
QUIET = 1e-7 * SIZE          # below this a frequency is silent
EARLY_S = 0.012              # taps begin this long before the direct sound
REACH_S = 0.16               # how wrong the delay setting may be
SURE = 2.0                   # how far the match has to stand out from the best one at delays that cannot be
                             # (real takes: 8 with the loop in the room, at most 1.5 on headphones)


def find(y: np.ndarray, ref: np.ndarray, sr: int, reach_s: float = REACH_S) -> int | None:
    """Samples by which `ref` is late in `y` (negative: early). None: it cannot be heard in there."""
    n = min(y.shape[0], ref.shape[0])
    if n < int(0.5 * sr) or float(np.abs(ref[:n]).max(initial=0.0)) < 1e-3:
        return None
    size = sfft.next_fast_len(2 * n, real=True)
    a, b = sfft.rfft(y[:n].astype(np.float64), size), sfft.rfft(ref[:n].astype(np.float64), size)
    f = np.arange(a.shape[0]) * sr / size
    x = a * np.conj(b)
    x = np.where((f > 100.0) & (f < 7000.0), x / (np.abs(x) + 1e-12), 0.0)       # by phase only: loud notes do not decide alone
    c = sfft.irfft(x, size)
    k = min(int(reach_s * sr), n // 5)
    near = np.abs(np.concatenate((c[-k:], c[:k + 1])))
    far = np.abs(np.concatenate((c[2 * k:4 * k], c[-4 * k:-2 * k])))
    i = int(np.argmax(near))
    return i - k if near[i] > SURE * float(far.max()) else None


def _stft(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    pad = np.concatenate((np.zeros(SIZE, F32), x, np.zeros(2 * SIZE, F32)))
    v = np.lib.stride_tricks.sliding_window_view(pad, SIZE)[::HOP]
    return sfft.rfft(v * w, axis=1).astype(np.complex64)


def _istft(s: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    x = sfft.irfft(s, SIZE, axis=1) * w
    out = np.zeros(SIZE + HOP * (s.shape[0] - 1))
    norm = np.zeros_like(out)
    for i in range(s.shape[0]):
        out[i * HOP:i * HOP + SIZE] += x[i]
        norm[i * HOP:i * HOP + SIZE] += w ** 2
    return (out / np.maximum(norm, 1e-6))[SIZE:SIZE + n].astype(F32)


def _smooth(p: np.ndarray) -> np.ndarray:
    """Mean over 3 frames and 3 bins."""
    q = p.copy()
    q[1:] += p[:-1]
    q[:-1] += p[1:]
    r = q.copy()
    r[:, 1:] += q[:, :-1]
    r[:, :-1] += q[:, 1:]
    return r / 9.0


def _level(s: np.ndarray, sr: int) -> np.ndarray:
    """dB per frame, where voices are."""
    f = np.arange(s.shape[1]) * sr / SIZE
    band = s[:, (f > 90.0) & (f < 4000.0)]
    return 10.0 * np.log10(np.sum(band.real ** 2 + band.imag ** 2, axis=1) + 1e-9)


def _learn(ys: np.ndarray, xs: np.ndarray, a: int, b: int) -> np.ndarray:
    """The loop as the microphone hears it in frames a..b: weighted least squares for each frequency,
    over the last TAPS frames of what was played.

    Frames in which somebody sings say little about the room, so they count as little as they are
    louder than what the loop explains."""
    ys = ys[a:b]
    frames, bins = ys.shape
    echo = np.zeros_like(ys)
    rest = ys
    i = np.arange(TAPS)
    for _ in range(ROUNDS):
        weight = (1.0 / (_smooth(rest.real ** 2 + rest.imag ** 2) + QUIET)).astype(F32)
        for lo in range(0, bins, 64):                          # a few frequencies at a time: 20 s would be 130 MB
            hi = min(bins, lo + 64)
            past = np.zeros((hi - lo, TAPS, frames), dtype=np.complex64)       # frequency, how long ago, moment
            for k in range(TAPS):
                skip = max(0, k - a)
                past[:, k, skip:] = xs[a + skip - k:b - k, lo:hi].T
            pw = np.conj(past) * weight[:, lo:hi].T[:, None, :]
            gram = np.matmul(pw, past.transpose(0, 2, 1)).astype(np.complex128)
            side = np.einsum("fkt,tf->fk", pw, ys[:, lo:hi])[:, :, None].astype(np.complex128)
            gram[:, i, i] += (1e-3 * np.trace(gram, axis1=1, axis2=2).real / TAPS + 1e-6)[:, None]
            path = np.linalg.solve(gram, side).astype(np.complex64)
            echo[:, lo:hi] = np.einsum("fk,fkt->tf", path[:, :, 0], past)
        rest = ys - echo
    return echo


def remove(y: np.ndarray, ref: np.ndarray, sr: int) -> tuple[np.ndarray, bool]:
    """`y` without `ref` (both from the same moment on), and whether it was in there at all. If not,
    `y` comes back as it is."""
    y = np.asarray(y, dtype=F32)
    n = y.shape[0]
    ref = np.asarray(ref, dtype=F32)[:n]
    if ref.shape[0] < n:
        ref = np.pad(ref, (0, n - ref.shape[0]))
    late = find(y, ref, sr)
    if late is None:
        return y, False
    late -= int(EARLY_S * sr)
    x = np.zeros(n, dtype=F32)
    if late >= 0:
        x[late:] = ref[:n - late]
    else:
        x[:n + late] = ref[-late:]
    w = np.sqrt(np.hanning(SIZE + 1)[:-1]).astype(F32)
    ys, xs = _stft(y, w), _stft(x, w)
    parts = max(1, round(ys.shape[0] * HOP / sr / PART_S))
    edges = np.linspace(0, ys.shape[0], parts + 1).astype(int)
    echo = np.concatenate([_learn(ys, xs, a, b) for a, b in zip(edges, edges[1:])])
    rest = ys - echo
    # what a small speaker adds by itself (it distorts, and the room rings on) is in proportion to
    # the echo: take that share off as well
    pe, pr = _smooth(echo.real ** 2 + echo.imag ** 2) + 1e-12, _smooth(rest.real ** 2 + rest.imag ** 2) + 1e-12
    share = np.percentile(np.where(pe > 4.0 * QUIET, pr / pe, 0.0), 25, axis=0)
    rest *= np.sqrt(np.clip(1.0 - 3.0 * np.minimum(share, 1.0) * pe / pr, 0.0025, 1.0))
    # and where next to nothing is left of a moment, it was the loop alone
    over = _level(rest, sr) - _level(echo, sr)
    over = np.lib.stride_tricks.sliding_window_view(np.pad(over, 3, mode="edge"), 7).max(axis=1)
    shut = np.interp(over, (-14.0, -8.0), (0.05, 1.0))
    rest *= np.convolve(np.pad(shut, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")[:, None]
    return _istft(rest, w, n), True


__all__ = ["find", "remove"]
