"""What is in a recording: silence, talking or singing, which notes, in which key.

Runs on a worker thread. The pitch tracker is the McLeod method (normalised square difference
function) with a Viterbi pass against octave slips; notes are cut where the spectrum, the
loudness or the pitch says a new one starts, in a way that vibrato does not trigger."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.fft as sfft

from backend.audio.voice import kernels

F32 = np.float32
RATE = 22050                 # pitch is tracked at half the studio's rate: same result, a quarter of the work
HOP = 128                    # 5.8 ms
WINDOW = 1024                # 46 ms, two cycles of the lowest note
FRAME_S = HOP / RATE
FMIN, FMAX = 62.0, 1150.0
CLEAR = 0.62                 # how periodic a frame has to be to count as a pitch
_CHUNK = 512


def db(x) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.asarray(x, dtype=np.float64), 1e-7))


def at_rate(y: np.ndarray, sr: int, rate: int = RATE) -> np.ndarray:
    y = np.asarray(y, dtype=F32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    if sr == rate:
        return y
    import soxr
    return np.asarray(soxr.resample(y, sr, rate, quality="HQ"), dtype=F32)


def frame_rms(y: np.ndarray, size: int, hop: int) -> np.ndarray:
    """RMS of windows centred on 0, hop, 2 hop ..."""
    n = y.shape[0] // hop + 1
    acc = np.concatenate(([0.0], np.cumsum(np.asarray(y, dtype=np.float64) ** 2)))
    c = np.arange(n) * hop
    a, b = np.clip(c - size // 2, 0, y.shape[0]), np.clip(c + size // 2, 0, y.shape[0])
    return np.sqrt(np.maximum(0.0, acc[b] - acc[a]) / size)


# ------------------------------------------------------------------ is there anything at all
@dataclass
class Level:
    floor_db: float          # p10 of 25 ms frames: the room
    loud_db: float           # p95: the voice
    peak_db: float
    active_s: float
    silent: bool

    @property
    def snr_db(self) -> float:
        return self.loud_db - self.floor_db


def clean(y: np.ndarray, sr: int) -> np.ndarray:
    """No DC offset, no rumble."""
    from scipy import signal
    y = np.asarray(y, dtype=F32)
    if y.size < 64:
        return y
    sos = signal.butter(2, 45.0, "highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y - y.mean()).astype(F32)


def level_of(y: np.ndarray, sr: int) -> Level:
    """The silence gate. The average of a whole clip says nothing: a quiet voice with pauses is
    lower than a humming fridge. What counts is how far the loud frames stand out, and for how long."""
    if y.size < int(0.05 * sr):
        return Level(-120.0, -120.0, -120.0, 0.0, True)
    hop = int(0.010 * sr)
    e = db(frame_rms(y, int(0.025 * sr), hop))
    lo, hi = (float(v) for v in np.percentile(e, (10, 95)))
    peak = float(db(np.abs(y).max()))
    thr = max(lo + 6.0, hi - 24.0) if hi - lo >= 6.0 else hi - 6.0
    active = float((e > thr).sum()) * 0.010
    flat = hi - lo < 6.0 and hi < -36.0                    # the same all through, and not close to the microphone
    silent = peak < -46.0 or hi < -52.0 or flat or active < 0.12
    return Level(lo, hi, peak, active, silent)


def active_segments(y: np.ndarray, sr: int, level: Level | None = None) -> list[tuple[float, float]]:
    """Where there is a voice, [start, end] in seconds. Pauses between words stay visible (150 ms
    and up), clicks do not count."""
    level = level or level_of(y, sr)
    if level.silent:
        return []
    hop = int(round(0.010 * sr))
    e = db(frame_rms(y, 2 * hop, hop))
    thr = min(max(level.floor_db + 8.0, level.loud_db - 34.0), level.loud_db - 12.0)
    on = np.concatenate(([False], e > thr, [False]))
    edge = np.flatnonzero(on[1:] != on[:-1])
    runs = [[int(a), int(b)] for a, b in zip(edge[::2], edge[1::2])]
    joined: list[list[int]] = []
    for a, b in runs:
        if joined and (a - joined[-1][1]) < 14:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    total = y.shape[0] / sr
    out = [[max(0.0, a * 0.010 - 0.020), min(total, b * 0.010 + 0.020)] for a, b in joined if b - a >= 5]
    for p, q in zip(out, out[1:]):
        if p[1] > q[0]:
            p[1] = q[0] = (p[1] + q[0]) / 2.0
    return [(round(a, 3), round(b, 3)) for a, b in out]


# ------------------------------------------------------------------ pitch
@dataclass
class Pitch:
    midi: np.ndarray         # per frame, nan = no pitch
    clarity: np.ndarray      # 0..1, how periodic
    rms: np.ndarray          # 23 ms window
    quick: np.ndarray        # 9 ms window: sees the dip of a "d" between two notes

    def __len__(self) -> int:
        return len(self.midi)

    @property
    def voiced(self) -> np.ndarray:
        return np.isfinite(self.midi)

    def median_hz(self) -> float | None:
        v = self.voiced
        if v.sum() < 8:
            return None
        return float(440.0 * 2.0 ** ((np.median(self.midi[v]) - 69.0) / 12.0))


def _nsdf(y: np.ndarray) -> np.ndarray:
    """n(tau) = 2 r(tau) / m(tau) for every frame: 1 where a frame repeats itself after tau samples."""
    pad = np.concatenate((np.zeros(WINDOW // 2, F32), y, np.zeros(WINDOW, F32)))
    n = y.shape[0] // HOP + 1
    tau = int(RATE / FMIN) + 4
    view = np.lib.stride_tricks.sliding_window_view(pad, WINDOW)[::HOP][:n]
    out = np.zeros((n, tau), dtype=F32)
    size = sfft.next_fast_len(WINDOW + tau, real=True)
    for a in range(0, n, _CHUNK):
        x = view[a:a + _CHUNK].astype(F32)
        x -= x.mean(axis=1, keepdims=True)
        sp = sfft.rfft(x, size, axis=1)
        r = sfft.irfft(sp.real ** 2 + sp.imag ** 2, size, axis=1)[:, :tau]
        sq = np.concatenate((np.zeros((x.shape[0], 1)), np.cumsum(x.astype(np.float64) ** 2, axis=1)), axis=1)
        e = sq[:, -1:]
        t = np.arange(tau)
        m = sq[:, WINDOW - t] + (e - sq[:, t])                # energy of both halves that overlap at lag tau
        out[a:a + _CHUNK] = 2.0 * r / np.maximum(m, 1e-9 * WINDOW)
    return out


def _median5(x: np.ndarray) -> np.ndarray:
    """Median over 5 frames that ignores missing ones and invents none."""
    if x.size < 3:
        return x
    w = np.lib.stride_tricks.sliding_window_view(np.pad(x, 2, constant_values=np.nan), 5)
    some = np.isfinite(x)
    out = x.copy()
    if some.any():
        out[some] = np.nanmedian(w[some], axis=1)
    return out


def track(y: np.ndarray, sr: int, clear: float = CLEAR, fmin: float = FMIN, fmax: float = FMAX) -> Pitch:
    """Pitch, clarity and loudness every 5.8 ms."""
    y = at_rate(y, sr)
    if y.size < WINDOW:
        y = np.pad(y, (0, WINDOW - y.size))
    nsdf = _nsdf(y)
    n = nsdf.shape[0]
    lag, val = np.zeros((n, kernels.CANDS)), np.zeros((n, kernels.CANDS))
    kernels.key_maxima(nsdf, max(2, int(RATE / fmax)), int(RATE / fmin) + 1, 0.80, lag, val)
    path = np.empty(n, dtype=np.int64)
    kernels.follow_pitch(lag, val, 0.10, 0.25, path)
    rows = np.arange(n)
    ok = path >= 0
    tau = np.where(ok, lag[rows, np.maximum(path, 0)], 0.0)
    clarity = np.where(ok, np.clip(val[rows, np.maximum(path, 0)], 0.0, 1.0), 0.0)
    rms = frame_rms(y, 512, HOP)[:n]
    quick = frame_rms(y, 192, HOP)[:n]
    loud = float(np.percentile(rms, 98)) if n else 0.0
    good = ok & (clarity >= clear) & (rms > max(2e-4, 0.03 * loud))
    midi = np.full(n, np.nan)
    midi[good] = 69.0 + 12.0 * np.log2(RATE / tau[good] / 440.0)
    # single stray frames are not a pitch, single missing ones are not a pause
    run = np.convolve(good.astype(float), np.ones(5), "same")
    midi[good & (run < 3)] = np.nan
    midi = _median5(midi)
    hole = ~np.isfinite(midi)
    hole[0] = hole[-1] = False
    for i in np.flatnonzero(hole):
        a, b = midi[i - 1], midi[i + 1]
        if np.isfinite(a) and np.isfinite(b) and abs(a - b) < 1.0:
            midi[i] = 0.5 * (a + b)
    # a cycle of a low voice is longer than the quick window, which then sees every cycle as a dip
    low = np.isfinite(midi) & (midi < 50.0)
    if low.any():
        low = np.convolve(low.astype(float), np.ones(9), "same") > 0.5
        w = np.hanning(442)[1:-1]
        soft = np.sqrt(np.maximum(0.0, np.convolve(y.astype(np.float64) ** 2, w / w.sum(), "same")[::HOP][:n]))
        quick[:len(soft)] = np.where(low[:len(soft)], soft, quick[:len(soft)])
    return Pitch(midi, clarity, rms, quick)


def glance(y: np.ndarray, sr: int) -> tuple[float | None, float, float]:
    """(midi or None, clarity, rms) of the last 46 ms: what the voice does right now, for the display."""
    k = max(1, int(round(sr / RATE)))
    y = np.asarray(y, dtype=F32)[-(WINDOW * k):]
    y = y[: y.size // k * k].reshape(-1, k).mean(axis=1)
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    if y.size < WINDOW or rms < 0.003:
        return None, 0.0, rms
    rate = sr / k
    nsdf = _nsdf(np.concatenate((np.zeros(0, F32), y)))[WINDOW // 2 // HOP:WINDOW // 2 // HOP + 1]
    lag, val = np.zeros((1, kernels.CANDS)), np.zeros((1, kernels.CANDS))
    kernels.key_maxima(np.ascontiguousarray(nsdf), int(rate / FMAX), int(rate / FMIN) + 1, 0.85, lag, val)
    if lag[0, 0] <= 0.0 or val[0, 0] < CLEAR:
        return None, round(max(0.0, float(val[0, 0])), 2), rms
    return round(69.0 + 12.0 * math.log2(rate / lag[0, 0] / 440.0), 2), round(min(1.0, float(val[0, 0])), 2), rms


# ------------------------------------------------------------------ notes
@dataclass
class Note:
    start: float             # seconds from the start of the recording
    end: float
    midi: float
    level: float             # dBFS
    clarity: float = 1.0

    @property
    def dur(self) -> float:
        return self.end - self.start

    @property
    def velocity(self) -> int:
        return int(round(np.interp(self.level, (-36.0, 0.0), (45.0, 124.0))))


def novelty(y: np.ndarray, sr: int) -> np.ndarray:
    """How much a new sound starts in each frame. SuperFlux: every band is compared with the
    loudest of itself and its neighbours a moment ago, so a partial that wobbles into the next band
    (vibrato) is nothing new. Loudness that jumps up counts as well."""
    y = at_rate(y, sr)
    size = 512
    pad = np.concatenate((np.zeros(size // 2, F32), y, np.zeros(size, F32)))
    n = y.shape[0] // HOP + 1
    view = np.lib.stride_tricks.sliding_window_view(pad, size)[::HOP][:n]
    mag = np.abs(sfft.rfft(view * np.hanning(size).astype(F32), 1024, axis=1))
    bands = _bands(mag.shape[1])
    s = np.log10(1.0 + 60.0 * mag @ bands)
    wide = np.maximum(s, np.maximum(np.pad(s[:, 1:], ((0, 0), (0, 1))), np.pad(s[:, :-1], ((0, 0), (1, 0)))))
    lag = 3
    flux = np.zeros(n)
    flux[lag:] = np.maximum(0.0, s[lag:] - wide[:-lag]).sum(axis=1) / bands.shape[1]
    e = db(np.maximum(frame_rms(y, 192, HOP)[:n], 1e-4))
    rise = np.zeros(n)
    rise[lag:] = np.maximum(0.0, e[lag:] - e[:-lag]) / 24.0
    return flux * 4.0 + rise


_BANDS: dict[int, np.ndarray] = {}


def _bands(bins: int) -> np.ndarray:
    """Triangular bands, 12 to the octave, 80 Hz to 9 kHz."""
    hit = _BANDS.get(bins)
    if hit is None:
        f = np.arange(bins) * RATE / 2.0 / (bins - 1)
        edges = 80.0 * 2.0 ** (np.arange(0, 12 * 6.9 + 1) / 12.0)
        rows = []
        for a, b, c in zip(edges, edges[1:], edges[2:]):
            w = np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0.0, None)
            if w.max() > 0:
                rows.append(w / w.sum())
        hit = _BANDS[bins] = np.array(rows, dtype=F32).T
    return hit


def onsets(y: np.ndarray, sr: int, nov: np.ndarray | None = None, delta: float = 0.16) -> np.ndarray:
    """Frames where a sound starts: local peaks that stand out from the last and next 100 ms, at
    least 75 ms apart."""
    nov = novelty(y, sr) if nov is None else nov
    n = len(nov)
    if n < 8:
        return np.zeros(0, dtype=int)
    w = 17
    around = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(nov, w, mode="edge"), 2 * w + 1), axis=1)
    peak = np.lib.stride_tricks.sliding_window_view(np.pad(nov, 3), 7).max(axis=1)
    cand = np.flatnonzero((nov >= peak) & (nov > around + delta))
    keep: list[int] = []
    gap = int(0.075 / FRAME_S)
    for i in cand[np.argsort(-nov[cand])]:
        if all(abs(i - k) >= gap for k in keep):
            keep.append(int(i))
    return np.array(sorted(keep), dtype=int)


def _attack(quick: np.ndarray, i: int, lo: int, hi: int) -> int:
    """The frame where the loudness rises most, near i."""
    a, b = max(1, lo, i - 7), min(len(quick) - 1, hi, i + 8)
    if b <= a:
        return i
    e = db(np.maximum(quick[a - 1:b + 1], 1e-5))
    return a + int(np.argmax(np.diff(e)))


def notes_of(p: Pitch, y: np.ndarray, sr: int, min_s: float = 0.065) -> list[Note]:
    """Cut the pitch curve into notes.

    A note ends where the pitch stops, where it settles on another one (0.85 semitones away for
    three frames), or where the same pitch is sung again (an onset together with a dip in
    loudness, so neither vibrato nor a swell splits a held note)."""
    n = len(p)
    v = p.voiced
    if not v.any():
        return []
    nov = novelty(y, sr)[:n]
    hits = set(int(i) for i in onsets(y, sr, nov))
    loud = float(np.percentile(p.rms[v], 95))
    out: list[Note] = []
    vals = np.empty(n + 1)
    i = 0
    while i < n:
        if not v[i] or p.rms[i] < 0.05 * loud:
            i += 1
            continue
        start, j, gap, drift = i, i + 1, 0, 0
        vals[0], count = p.midi[i], 1
        cut = None
        while j < n:
            if not v[j]:
                gap += 1
                if gap > 5:
                    break
                j += 1
                continue
            gap = 0
            centre = kernels.median_of_last(vals, count, 24)
            if abs(p.midi[j] - centre) >= 0.85:
                drift += 1
                if drift >= 3:
                    here = p.midi[j - 2:j + 1]
                    if np.nanmax(here) - np.nanmin(here) < 0.9 or drift >= 7:       # it has arrived somewhere
                        cut = j - drift + 1
                        break
            else:
                drift = 0
                vals[count] = p.midi[j]
                count += 1
            if j - start > 9 and j in hits:
                a = max(start + 2, j - 9)
                dip = float(p.quick[a:j + 1].min())
                before = float(np.median(p.quick[max(start, a - 12):a + 1]))
                after = float(p.quick[j:min(n, j + 9)].max())
                if dip < 0.62 * before and after > 1.5 * dip:
                    cut = a + int(np.argmin(p.quick[a:j + 1]))
                    break
            j += 1
        end = cut if cut is not None else j - gap
        end = max(start + 1, end)
        nxt = max(end, start + 1)
        idx = np.arange(start, end)
        idx = idx[v[idx]]
        if idx.size and (end - start) * FRAME_S >= min_s:
            core = idx[int(0.15 * idx.size):max(int(0.15 * idx.size) + 1, int(0.92 * idx.size))]
            m = _weighted_median(p.midi[core], p.clarity[core] * p.rms[core])
            fresh = not out or start * FRAME_S - out[-1].end > 0.03
            s = _attack(p.quick, start, 0 if not out else int(out[-1].end / FRAME_S), end - 3) if fresh else start
            level = float(db(np.percentile(p.rms[idx], 80)))
            out.append(Note(s * FRAME_S, end * FRAME_S, m, level, float(np.median(p.clarity[idx]))))
        i = nxt
    return _tidy(_arrive(p, out))


def _arrive(p: Pitch, notes: list[Note]) -> list[Note]:
    """People slide into a note. The slide belongs to the note it leads to: it never rests on a pitch
    of its own, and there is no new attack where it arrives."""
    out: list[Note] = []
    for a in notes:
        prev = out[-1] if out else None
        if prev is not None and a.start - prev.end < 0.012 and prev.dur < min(0.30, 0.6 * a.dur) and 0.3 < abs(prev.midi - a.midi) < 3.2 \
                and (len(out) < 2 or prev.start - out[-2].end > 0.03):
            m = p.midi[int(round(prev.start / FRAME_S)):int(round(prev.end / FRAME_S))]
            m = m[np.isfinite(m)]
            if m.size >= 6:
                third = max(2, m.size // 3)
                way = (np.median(m[-third:]) - np.median(m[:third])) * np.sign(a.midi - prev.midi)
                if way > 0.35:
                    a.start, a.level = prev.start, max(a.level, prev.level)
                    out[-1] = a
                    continue
        out.append(a)
    return out


def _tidy(notes: list[Note]) -> list[Note]:
    """A short slide between two notes belongs to the second one."""
    out: list[Note] = []
    for k, a in enumerate(notes):
        nxt = notes[k + 1] if k + 1 < len(notes) else None
        prev = out[-1] if out else None
        joined = nxt is not None and nxt.start - a.end < 0.03
        after = prev is not None and a.start - prev.end < 0.03
        if a.dur < 0.10 and joined and after and min(prev.midi, nxt.midi) - 0.3 < a.midi < max(prev.midi, nxt.midi) + 0.3 \
                and abs(prev.midi - nxt.midi) > 0.8:
            nxt.start = a.start
            continue
        if after and abs(prev.midi - a.midi) < 0.35 and a.dur < 0.09:
            prev.end = a.end
            continue
        out.append(a)
    return out


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(len(x) - 1, int(np.searchsorted(c, c[-1] / 2.0)))])


# ------------------------------------------------------------------ singing or talking
def _is_sung(p: Pitch, note: Note) -> bool:
    """Does the voice hold a pitch here, or only pass through? Looked at between 25 % and 80 % of
    the note: singers scoop in and fall off, speakers do nothing else."""
    a, b = int(note.start / FRAME_S), int(note.end / FRAME_S)
    n = b - a
    if n < 8:
        return False
    a, b = a + int(0.25 * n), max(a + int(0.25 * n) + 5, a + int(0.80 * n))
    m = p.midi[a:b]
    ok = np.isfinite(m)
    if ok.sum() < 5 or ok.mean() < 0.8:
        return False
    t = np.arange(len(m))[ok] * FRAME_S
    m = m[ok]
    slope, base = np.polyfit(t, m, 1)
    rest = m - (slope * t + base)
    mad = float(np.median(np.abs(rest - np.median(rest))))
    drift = abs(slope) * (t[-1] - t[0])
    clear = float(np.median(p.clarity[a:b]))
    if clear < 0.72:
        return False
    if note.dur >= 0.28 and abs(slope) < 3.0:                 # vibrato: swings around a level line
        side = np.sign(rest[np.abs(rest) > 0.08])
        if (np.diff(side) != 0).sum() >= 3 and np.abs(rest).max() < 1.6:
            return True
    if note.dur < 0.16:                                        # staccato: short, but locked
        return abs(slope) < 4.0 and mad < 0.07 and drift < 0.20
    if note.dur < 0.30:                                        # as long as a stressed syllable: has to be level
        return abs(slope) < 2.4 and mad < 0.12 and drift < 0.30
    return abs(slope) < 3.0 and mad < 0.22 and drift < 0.80


@dataclass
class Voice:
    """Everything known about one recording."""
    level: Level
    segments: list = field(default_factory=list)
    pitch: Pitch | None = None
    notes: list = field(default_factory=list)
    sung: list = field(default_factory=list)          # [start, end] seconds in which a pitch is held on purpose
    kind: str = "silence"                             # silence | sung | spoken | mixed | percussive
    median_hz: float | None = None
    key: tuple | None = None                          # (tonic, mode, how sure 0..1)
    bleed: int = 0                                    # notes dropped because the speakers played them


def classify(p: Pitch, notes: list[Note], segments: list, hits: np.ndarray) -> tuple[str, list]:
    """-> (kind, the windows that are sung)."""
    spoken_s = sum(b - a for a, b in segments)
    held = [x for x in notes if _is_sung(p, x)]
    pitched_s = sum(x.dur for x in notes)
    windows: list[list[float]] = []
    for x in held:
        if windows and x.start - windows[-1][1] < 0.45:
            windows[-1][1] = x.end
        else:
            windows.append([x.start, x.end])
    # a single steady syllable inside a sentence is not a melody
    def melodic(w: list[float]) -> bool:
        here = [x for x in held if w[0] - 1e-6 <= x.start and x.end <= w[1] + 1e-6]
        busy = sum(x.dur for x in notes if w[0] - 1e-6 <= x.start and x.end <= w[1] + 1e-6)
        s = sum(x.dur for x in here)
        longest = max(x.dur for x in here)
        if s < 0.55 * busy:
            return False
        return longest >= 0.55 or (longest >= 0.32 and s >= 0.60) or (len(here) >= 3 and s >= 0.80 * busy and s >= 0.25)

    windows = [w for w in windows if melodic(w)]
    sung_s = sum(min(x.dur, w[1] - w[0]) for w in windows for x in held if w[0] - 1e-6 <= x.start and x.end <= w[1] + 1e-6)
    if spoken_s <= 0:
        return "silence", []
    if p.voiced.sum() * FRAME_S < 0.25 * spoken_s and len(hits) >= 3:
        return "percussive", []
    if not windows:
        return "spoken", []
    inside = sum(max(0.0, min(b, w[1] + 0.12) - max(a, w[0] - 0.12)) for a, b in segments for w in windows)
    if inside >= 0.80 * spoken_s or sung_s >= 0.72 * max(pitched_s, 0.01):
        return "sung", [tuple(w) for w in windows]
    return "mixed", [tuple(w) for w in windows]


# ------------------------------------------------------------------ the speakers in the microphone
QUIET_ROOM_DB = -48.0


def drop_bleed(p: Pitch, notes: list[Note], sounding, on_speakers: bool = False) -> tuple[list[Note], np.ndarray, int]:
    """Without headphones the microphone hears the loop as well. `sounding(seconds)` -> the pitch
    classes the loop plays at that moment. Quiet notes that match one of them are the loop's, not
    the singer's.

    Nothing is touched when the background is quieter than QUIET_ROOM_DB (headphones), or when the
    voice never pauses, so there is no background to compare with. `on_speakers`: the loop is known to
    have been in the recording and was taken out, so what is left of it is quiet and still has to go.
    -> (notes kept, mask of pitch frames to keep, how many notes went)."""
    n = len(p)
    keep = np.ones(n, dtype=bool)
    if not notes or sounding is None:
        return notes, keep, 0

    def matches(sec: float, midi: float) -> bool:
        pcs = sounding(sec)
        return bool(pcs) and any(abs((midi - pc + 6.0) % 12.0 - 6.0) < 0.45 for pc in pcs)

    level = db(p.rms)
    # the voice is the loudest thing in there. Not "louder than most notes": of a short hum over a busy
    # bass line, most notes are the bass's
    loud = max((x.level for x in notes if x.dur >= 0.12), default=max(x.level for x in notes))
    hers = np.zeros(n, dtype=bool)
    suspects = []
    for x in notes:
        a, b = int(x.start / FRAME_S), min(n, int(x.end / FRAME_S) + 1)
        same = np.mean([matches(s, x.midi) for s in np.linspace(x.start + 0.02, max(x.start + 0.03, x.end - 0.02), 5)])
        if same >= 0.6 and x.level < loud - 9.0:
            suspects.append(x)
        else:
            hers[max(0, a - 4):b + 12] = True                  # her attack and release are hers too
    back = level[~hers]
    if back.size * FRAME_S < 0.15 and not on_speakers:
        return notes, keep, 0
    floor = float(np.percentile(back, 60)) if back.size else -120.0
    if floor < QUIET_ROOM_DB and not on_speakers:
        return notes, keep, 0
    limit = min(max(floor, float(np.max([x.level for x in suspects], initial=-120.0)) - 3.0) + 7.0, loud - 9.0)
    gone = [x for x in suspects if x.level <= limit]
    left = [x for x in notes if not any(x is g for g in gone)]
    for i in np.flatnonzero(p.voiced & ~hers):
        if level[i] <= limit and matches(i * FRAME_S, p.midi[i]):
            keep[i] = False
    return left, keep, len(gone)


# ------------------------------------------------------------------ key
_PROFILES = {        # Temperley's revision of the Krumhansl-Kessler key profiles; the modes share their pillars
    "major": (5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0),
    "minor": (5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 4.0, 1.5),
    "dorian": (5.0, 1.5, 3.5, 4.5, 1.5, 4.0, 1.5, 4.5, 1.5, 3.8, 4.0, 1.5),
    "mixolydian": (5.0, 1.5, 3.5, 1.5, 4.5, 4.0, 1.5, 4.5, 1.5, 3.5, 4.0, 1.5),
    "major_pentatonic": (5.0, 1.0, 4.0, 1.0, 4.5, 1.2, 1.0, 4.5, 1.0, 4.0, 1.0, 1.0),
    "minor_pentatonic": (5.0, 1.0, 1.2, 4.5, 1.0, 4.2, 1.0, 4.5, 1.0, 1.0, 4.2, 1.0),
}
_PRIOR = {"major": 0.0, "minor": 0.0, "dorian": -0.03, "mixolydian": -0.03, "major_pentatonic": -0.05, "minor_pentatonic": -0.05}


def key_of(weights: np.ndarray) -> tuple[str, str, float] | None:
    """(tonic, mode, how sure 0..1) from twelve pitch-class weights (seconds sung on each)."""
    from backend.ai.music_theory import NOTE_NAMES
    w = np.asarray(weights, dtype=float)
    if (w > 0).sum() < 3:
        return None
    w = np.sqrt(w)                                             # one very long note should not decide alone
    best = []
    for mode, prof in _PROFILES.items():
        prof = np.array(prof)
        for tonic in range(12):
            r = np.corrcoef(w, np.roll(prof, tonic))[0, 1]
            best.append((float(r) + _PRIOR[mode], tonic, mode))
    best.sort(reverse=True)
    r, tonic, mode = best[0]
    rival = next(b[0] for b in best[1:] if b[1] != tonic)
    return NOTE_NAMES[tonic], mode, round(max(0.0, min(1.0, r * (0.5 + 4.0 * (r - rival)))), 2)


def key_of_notes(notes: list[Note]) -> tuple[str, str, float] | None:
    w = np.zeros(12)
    for x in notes:
        w[int(round(x.midi)) % 12] += x.dur
    return key_of(w)


# ------------------------------------------------------------------ all of it
def analyse(y: np.ndarray, sr: int, sounding=None, on_speakers: bool = False) -> Voice:
    """`sounding(seconds)` -> pitch classes the loop was playing then, None when it was stopped.
    `on_speakers`: see drop_bleed."""
    y = clean(y, sr)
    level = level_of(y, sr)
    if level.silent:
        return Voice(level)
    segments = active_segments(y, sr, level)
    y2 = at_rate(y, sr)
    p = track(y2, RATE)
    notes = notes_of(p, y2, RATE)
    gone = 0
    if sounding is not None:
        notes, keep, gone = drop_bleed(p, notes, sounding, on_speakers)
        p.midi[~keep] = np.nan
    kind, sung = classify(p, notes, segments, onsets(y2, RATE))
    if not segments:
        kind = "silence"
    return Voice(level, segments, p, notes, sung, kind, p.median_hz(), key_of_notes([x for x in notes if x.dur > 0.08]), gone)


def warm_up() -> None:
    t = np.arange(RATE) / RATE
    analyse((0.2 * np.sin(2 * math.pi * 220 * t) * (t % 0.5 < 0.4)).astype(F32), RATE)
