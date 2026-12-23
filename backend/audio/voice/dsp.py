"""Turning one recorded voice into others: another pitch, another vocal tract, another breath.

`Source` holds what is known about a loop (its vocal cycles and its spectral envelope). `voice()`
renders one singer from it. Pitch is moved cycle by cycle in the time domain, which leaves the
vowels alone; the vocal tract is changed in a single pass over the spectrum afterwards. The loop is
treated as a circle throughout, so every voice loops without a seam."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft

from backend.audio.voice import kernels
from backend.audio.voice.analysis import FRAME_S, HOP as TRACK_HOP, RATE, Pitch, db, frame_rms, track

F32 = np.float32
FRAME = 1024                 # 23 ms, 75 % overlap
SIZE = 2048                  # room for the filter to ring
PAD_FRAMES = 44              # 0.26 s of the other end of the loop on both sides


# ------------------------------------------------------------------ cleaning a recording
def denoise(y: np.ndarray, sr: int) -> np.ndarray:
    """Take mains hum and steady room noise out of a whole recording. The pauses say what the
    noise is. A clean recording comes back untouched: every noise reducer costs a little air."""
    from scipy import signal
    y = np.asarray(y, dtype=F32)
    n = y.shape[0]
    if n < 4 * SIZE:
        return y
    hop = SIZE // 4
    e = db(frame_rms(y, SIZE, hop))
    lo, hi = np.percentile(e, (10, 95))
    quiet = e < lo + 3.0
    if hi - lo > 42.0 or lo < -66.0 or hi - lo < 9.0 or quiet.sum() < 12:      # clean, or no pause to learn from
        return y
    win = np.hanning(SIZE + 1)[:-1].astype(F32)
    pad = np.concatenate((np.zeros(SIZE, F32), y, np.zeros(2 * SIZE, F32)))
    view = np.lib.stride_tricks.sliding_window_view(pad, SIZE)[::hop]
    spec = sfft.rfft(view * win, axis=1)
    at = np.minimum(len(quiet) - 1, np.maximum(0, np.arange(spec.shape[0]) - 2))      # frame -> loudness frame
    still = quiet[at]
    still[:4] = still[-6:] = False
    if still.sum() < 8:
        return y
    noise = np.median(np.abs(spec[still]) ** 2, axis=0) / math.log(2.0)
    # hum: lines at multiples of 50 or 60 Hz that stand out of the noise around them
    hz = sr / SIZE
    lines = []
    for base in (50.0, 60.0):
        found = []
        for k in range(1, 9):
            b = int(round(base * k / hz))
            near = noise[max(0, b - 1):b + 2].max()
            around = np.median(noise[max(1, b - 9):b + 10])
            if near > 16.0 * around and near > 1e-9:
                found.append(base * k)
        if len(found) > len(lines):
            lines = found
    power = np.abs(spec) ** 2
    snr = np.maximum(power / np.maximum(noise, 1e-12) - 1.0, 0.0)
    g = snr / (snr + 1.0)
    g = np.maximum(g, np.pad(g, ((1, 0), (0, 0)))[:-1] * 0.6)                  # let sounds die away
    k = np.array([0.25, 0.5, 0.25])
    g = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, g)
    g = np.maximum(g, 10 ** (-15.0 / 20.0)).astype(F32)
    out = np.zeros(pad.shape[0] + SIZE, dtype=np.float64)
    seg = (sfft.irfft(spec * g, SIZE, axis=1) * win).astype(F32)
    kernels.overlap_add(np.ascontiguousarray(seg), np.arange(seg.shape[0]), hop, out)
    y = (out[SIZE:SIZE + n] / 1.5).astype(F32)                                 # hann^2 at 75 % overlap
    if lines:
        sos = np.concatenate([signal.tf2sos(*signal.iirnotch(f, 32.0, fs=sr)) for f in lines])
        y = signal.sosfiltfilt(sos, y).astype(F32)
    return y


def gate(x: np.ndarray, sr: int, threshold_db: float) -> np.ndarray:
    """Quiet between the words: everything under the threshold fades out within 60 ms, and is back
    5 ms before the next sound."""
    hop = max(1, int(0.002 * sr))
    e = db(frame_rms(x, 5 * hop, hop))
    on = e > threshold_db
    if on.all() or not on.any():
        return x
    ahead, hold = 3, 20
    wide = np.convolve(on.astype(float), np.ones(ahead + hold + 1), "full")
    on = wide[ahead:ahead + len(on)] > 0.5                                     # opens early, closes late
    g = np.empty(len(on))
    kernels.glide(on.astype(np.float64), float(on[0]), 1.0 - math.exp(-1.0 / 1.2), 1.0 - math.exp(-1.0 / 12.0), g)
    return (x * np.interp(np.arange(x.shape[0]), np.arange(len(g)) * hop, g)).astype(F32)


# ------------------------------------------------------------------ one loop, analysed
class Source:
    """A mono loop and what its voices are made from."""

    def __init__(self, loop: np.ndarray, sr: int):
        self.sr, self.n = sr, loop.shape[0]
        self.hop = int(round(TRACK_HOP * sr / RATE))
        self.pad = PAD_FRAMES * self.hop
        idx = np.arange(-self.pad, self.n + self.pad) % self.n
        self.x = np.ascontiguousarray(np.asarray(loop, dtype=F32)[idx])
        self.pitch: Pitch = track(self.x, sr)
        self.frames = len(self.pitch)
        self.seconds = np.arange(self.frames) * FRAME_S - self.pad / sr       # from the start of the loop
        v = self.pitch.voiced
        self.period = np.zeros(self.frames)
        self.period[v] = sr / (440.0 * 2.0 ** ((self.pitch.midi[v] - 69.0) / 12.0))
        marks = np.empty(self.x.shape[0] // 24 + 64)
        k = kernels.pitch_marks(self.x, self.period, self.hop, marks)
        self.marks = marks[:k].copy()
        self._cep: np.ndarray | None = None

    @property
    def voiced_share(self) -> float:
        """How much of what can be heard has a pitch."""
        loud = self.pitch.rms > 0.05 * max(1e-9, float(np.percentile(self.pitch.rms, 98)))
        return float((self.pitch.voiced & loud).sum() / max(1, loud.sum()))

    @property
    def median_hz(self) -> float | None:
        return self.pitch.median_hz()

    @property
    def envelope(self) -> np.ndarray:
        """The spectral envelope per frame, as the first few cepstral coefficients of its natural log.

        "True envelope": smooth the spectrum, lift everything under the smooth curve up to it, and
        again. The curve ends up lying on the harmonics instead of running halfway between them."""
        if self._cep is None:
            f0 = self.median_hz or 200.0
            order = int(np.clip(0.5 * self.sr / f0, 22, 60))
            win = np.hanning(FRAME + 1)[:-1].astype(F32)
            pad = np.concatenate((np.zeros(FRAME // 2, F32), self.x, np.zeros(FRAME, F32)))
            view = np.lib.stride_tricks.sliding_window_view(pad, FRAME)[::self.hop][:self.frames]
            a = np.log(np.abs(sfft.rfft(view * win, axis=1)) + 1e-6).astype(F32)
            lift = np.zeros(FRAME // 2 + 1, F32)
            lift[:order] = 1.0
            lift[order - 6:order] = (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, 7)[1:])).astype(F32)
            out = np.empty((a.shape[0], order), F32)
            for k in range(0, a.shape[0], 256):                                # in pieces that fit into the cache
                part = cur = a[k:k + 256]
                for _ in range(10):
                    c = sfft.irfft(cur, FRAME, axis=1)[:, :FRAME // 2 + 1] * lift
                    full = np.concatenate((c, c[:, -2:0:-1]), axis=1)
                    cur = np.maximum(part, sfft.rfft(full, axis=1).real)
                out[k:k + 256] = c[:, :order]
            self._cep = out
        return self._cep


# ------------------------------------------------------------------ the vocal tract
_WARP_HZ = (0.0, 500.0, 1500.0, 2500.0, 3500.0, 6600.0)
_WARP = (0.65, 0.65, 0.95, 0.80, 0.38, 0.0)


def warp(formant: float, hz: np.ndarray) -> np.ndarray:
    """Where in the original spectrum each output frequency comes from.

    A smaller head does not scale the spectrum evenly: the second formant moves most, the first much
    less, and from 6.6 kHz up, where the "s" lives, nothing moves at all."""
    f = np.linspace(0.0, max(float(hz[-1]), 7000.0), 4096)
    to = f * 2.0 ** (formant * np.interp(f, _WARP_HZ, _WARP) / 12.0)
    return np.interp(hz, np.maximum.accumulate(to), f)


@dataclass(frozen=True)
class Character:
    """Everything about a singer that is not the melody."""
    formant: float = 0.0         # semitones
    gender: float = 0.0          # +1 the glottis of a woman, -1 of a man, 0 as recorded
    breath: float = 0.0          # 0..1
    low_cut: float = 0.0         # Hz
    air_db: float = 0.0          # over 7 kHz, only while a vowel sounds
    seed: int = 1

    @property
    def neutral(self) -> bool:
        return abs(self.formant) < 1e-3 and abs(self.gender) < 1e-3 and self.breath <= 0.0 and self.low_cut <= 0.0 \
            and abs(self.air_db) < 1e-3


def _basis(order: int, hz: np.ndarray, sr: int) -> np.ndarray:
    q = np.arange(order)[:, None]
    b = 2.0 * np.cos(2.0 * math.pi * q * hz[None, :] / sr)
    b[0] = 1.0
    return b.astype(F32)


def reshape(y: np.ndarray, src: Source, who: Character, voiced: np.ndarray, hz: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Give the voice in `y` another vocal tract.

    voiced  how much of a vowel each frame is, 0..1: consonants and breath go through untouched
    hz      the pitch `y` has in each frame
    at      which frame of the source each frame was made from"""
    sr, hop, frames = src.sr, src.hop, len(voiced)
    freq = np.arange(SIZE // 2 + 1) * sr / SIZE
    cep = src.envelope
    order = cep.shape[1]
    step = (_basis(order, warp(who.formant, freq), sr) - _basis(order, freq, sr)) if abs(who.formant) > 1e-3 else None
    fixed = np.zeros(freq.shape[0])
    if who.low_cut > 0:
        fixed -= 0.5 * np.log(1.0 + (who.low_cut / np.maximum(freq, 8.0)) ** 4)
    if who.air_db:
        fixed += who.air_db / 8.686 / (1.0 + (7000.0 / np.maximum(freq, 1.0)) ** 4)
    fixed += who.gender * 1.2 / 8.686 / (1.0 + (3800.0 / np.maximum(freq, 1.0)) ** 6)

    win = np.hanning(FRAME + 1)[:-1].astype(F32)
    pad = np.concatenate((np.zeros(FRAME // 2, F32), y, np.zeros(FRAME, F32)))
    view = np.lib.stride_tricks.sliding_window_view(pad, FRAME)[::hop][:frames]
    out = np.zeros(pad.shape[0] + SIZE, dtype=np.float64)
    live = np.flatnonzero(voiced > 1e-3)
    plain = np.ones(frames, dtype=bool)
    plain[live] = False
    fold = np.zeros(SIZE, F32)
    fold[0] = fold[SIZE // 2] = 1.0
    fold[1:SIZE // 2] = 2.0
    for a in range(0, len(live), 128):
        f = live[a:a + 128]
        g = np.repeat(fixed[None, :], len(f), axis=0)
        if step is not None:
            g += np.clip(cep[np.clip(np.round(at[f]).astype(int), 0, src.frames - 1)] @ step, -2.3, 2.3)      # 20 dB
        if abs(who.gender) > 1e-3:                                             # the first harmonic of a softer glottis
            h = np.maximum(hz[f], 60.0)[:, None]
            g += who.gender / 8.686 * (2.4 * np.exp(-0.5 * ((freq - h) / (0.30 * h)) ** 2)
                                       - 1.4 * np.exp(-0.5 * ((freq - 2.35 * h) / (0.45 * h)) ** 2))
        g *= voiced[f][:, None]
        # minimum phase: the filter answers after the glottis closes, never before
        c = sfft.irfft(g.astype(F32), SIZE, axis=1) * fold
        spec = sfft.rfft(view[f] * win, SIZE, axis=1) * np.exp(sfft.rfft(c, axis=1))
        kernels.overlap_add(np.ascontiguousarray(sfft.irfft(spec, SIZE, axis=1), dtype=F32), f, hop, out)
    rest = np.flatnonzero(plain)
    kernels.overlap_add(np.ascontiguousarray(view[rest] * win, dtype=F32), rest, hop, out)
    return (out[FRAME // 2:FRAME // 2 + y.shape[0]] * 0.5).astype(F32)          # hann at 75 % overlap sums to 2


def breath(like: np.ndarray, sr: int, hop: int, voiced: np.ndarray, amount: float, seed: int) -> np.ndarray:
    """Air that comes with the vowels, 1.9 to 7.6 kHz, 23.7 dB under them at amount 1. Where nobody
    sings there is none."""
    from scipy import signal
    sos = signal.butter(2, [1900.0, 7600.0], "bandpass", fs=sr, output="sos")
    w = signal.sosfilt(sos, np.random.default_rng(seed).standard_normal(like.shape[0]))
    w /= max(1e-9, float(np.sqrt(np.mean(w ** 2))))
    e = frame_rms(like, 2 * FRAME, hop)[:len(voiced)] * voiced[:len(frame_rms(like, 2 * FRAME, hop))]
    env = np.interp(np.arange(like.shape[0]), np.arange(len(e)) * hop, e)
    return (w * env * 10 ** (-23.7 / 20.0) * amount).astype(F32)


# ------------------------------------------------------------------ one singer
def _soft(mask: np.ndarray, frames: int = 2) -> np.ndarray:
    """0/1 per frame -> a ramp that starts at the edge and stays inside."""
    k = 2 * frames + 1
    return np.clip(np.convolve(np.pad(mask.astype(float), frames, mode="edge"), np.ones(k) / k, "valid"), 0.0, 1.0) * mask


def voice(src: Source, semitones: np.ndarray | float, who: Character = Character(), at: np.ndarray | None = None) -> np.ndarray:
    """One singer made from the loop -> mono, as long as the loop.

    semitones   how far the pitch moves, per frame of the OUTPUT
    at          which frame of the recording is heard in each frame (timing), None = as performed"""
    frames, hop, sr = src.frames, src.hop, src.sr
    st = np.broadcast_to(np.asarray(semitones, dtype=np.float64), (frames,))
    when = np.arange(frames, dtype=np.float64) if at is None else np.asarray(at, dtype=np.float64)
    m = src.x.shape[0]
    untouched = at is None and float(np.abs(st).max()) < 1e-3
    if untouched:
        y = src.x.copy()
    else:
        y = np.zeros(m, dtype=F32)
        kernels.psola(src.x, src.marks, src.period, np.ascontiguousarray(2.0 ** (st / 12.0)), np.ascontiguousarray(when * hop), hop, y)
        # cycles packed closer together get louder, spread out they get quieter
        ref = np.interp(when, np.arange(frames), frame_rms(src.x, FRAME, hop)[:frames])
        got = frame_rms(y, FRAME, hop)[:frames]
        g = np.clip((ref + 1e-5) / (got + 1e-5), 0.65, 2.60)
        g = np.convolve(np.pad(g, 2, mode="edge"), np.ones(5) / 5.0, "valid")
        y *= np.interp(np.arange(m), np.arange(frames) * hop, g).astype(F32)
    near = np.clip(np.round(when).astype(int), 0, frames - 1)
    sung = src.pitch.voiced[near]
    if not who.neutral:
        mask = _soft(sung)
        hz = np.where(sung, 440.0 * 2.0 ** ((np.nan_to_num(src.pitch.midi[near], nan=57.0) + st - 69.0) / 12.0), 0.0)
        before = float(np.sqrt(np.mean(y ** 2)))
        z = reshape(y, src, who, mask, hz, when)
        # as loud as before, but consonants keep their level against the vowels
        vow = np.interp(np.arange(m), np.arange(frames) * hop, mask)
        a, b = float(np.sqrt(np.sum(vow * y ** 2) + 1e-12)), float(np.sqrt(np.sum(vow * z ** 2) + 1e-12))
        if before > 1e-6 and b > 1e-6:
            z = z * (1.0 + (np.clip(a / b, 0.5, 2.0) - 1.0) * vow).astype(F32)
        if who.breath > 0:
            z = z + breath(z, sr, hop, mask, who.breath, who.seed)
        y = z
    return close(y, src.n, src.pad, sr)


def close(y: np.ndarray, n: int, pad: int, sr: int, ms: float = 12.0) -> np.ndarray:
    """Cut the loop out of its padding. The end is blended into what leads up to the first sample."""
    out = np.array(y[pad:pad + n], dtype=F32)
    k = max(2, min(pad, n // 4, int(ms * sr / 1000.0)))
    w = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, k))).astype(F32)
    out[n - k:] = out[n - k:] * (1.0 - w) + y[pad - k:pad] * w
    return out
