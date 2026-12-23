"""Compiled inner loops of the voice code (see backend.audio.kernels for the conventions).

All of them run with Python's lock released: a take is analysed and rendered while the render
thread keeps the music going."""
from __future__ import annotations

import math

import numpy as np
from numba import float32, float64, int64, njit, void

_JIT = dict(cache=True, fastmath=True, nogil=True)
_f4 = float32[::1]
_f8 = float64[::1]
_f8_2 = float64[:, ::1]
_i8 = int64[::1]

CANDS = 6            # pitch candidates kept per frame


@njit(void(float32[:, ::1], int64, int64, float64, _f8_2, _f8_2), **_JIT)
def key_maxima(nsdf, tau_min, tau_max, keep, lag, val):
    """McLeod's key maxima: the highest point of every positive hump of the normalised square
    difference function, refined between samples with a parabola. The first CANDS that reach
    `keep` of the frame's best one go to lag / val (0 = none)."""
    F, T = nsdf.shape
    top = min(tau_max, T - 2)
    pos = np.empty(256, dtype=np.int64)
    for f in range(F):
        for c in range(CANDS):
            lag[f, c] = 0.0
            val[f, c] = 0.0
        row = nsdf[f]
        t = 1
        while t < top and row[t] > 0.0:              # the hump around lag 0 is not a period
            t += 1
        n, best, cur = 0, 0.0, 0
        inside = False
        while t <= top:
            v = row[t]
            if v > 0.0:
                if not inside:
                    inside, cur = True, t
                elif v > row[cur]:
                    cur = t
            if inside and (v <= 0.0 or t == top):
                inside = False
                if cur >= tau_min and row[cur] >= row[cur - 1] and row[cur] >= row[cur + 1] and n < 256:
                    pos[n] = cur
                    n += 1
                    if row[cur] > best:
                        best = row[cur]
            t += 1
        k = 0
        for i in range(n):
            p = pos[i]
            if row[p] < keep * best or k >= CANDS:
                continue
            a, b, c_ = float(row[p - 1]), float(row[p]), float(row[p + 1])
            d = a - 2.0 * b + c_
            off = 0.5 * (a - c_) / d if d < -1e-12 else 0.0
            off = max(-0.5, min(0.5, off))
            lag[f, k] = p + off
            val[f, k] = min(1.0, b - 0.25 * (a - c_) * off)
            k += 1


@njit(void(_f8_2, _f8_2, float64, float64, _i8), **_JIT)
def follow_pitch(lag, val, short_bias, jump_cost, path):
    """Viterbi over the candidates: a frame may only sound an octave away from its neighbours
    when it clearly is. path[f] = candidate index, -1 where there is none."""
    F, C = lag.shape
    cost = np.full(C, 0.0)
    new = np.empty(C)
    back = np.full((F, C), -1, dtype=np.int64)
    last = -1
    for f in range(F):
        if lag[f, 0] <= 0.0:
            continue
        for c in range(C):
            if lag[f, c] <= 0.0:
                new[c] = 1e9
                continue
            e = (1.0 - val[f, c]) + short_bias * math.log2(lag[f, c] / lag[f, 0])
            if last < 0:
                new[c] = e
                continue
            best, arg = 1e18, 0
            for p in range(C):
                if lag[last, p] <= 0.0:
                    continue
                j = abs(math.log2(lag[f, c] / lag[last, p]))
                fade = 1.0 / (1.0 + 0.15 * (f - last - 1))      # a pause loosens the tie
                w = cost[p] + jump_cost * min(1.0, j) * fade
                if w < best:
                    best, arg = w, p
            new[c] = best + e
            back[f, c] = arg
        for c in range(C):
            cost[c] = new[c]
        last = f
    for f in range(F):
        path[f] = -1
    if last < 0:
        return
    c = 0
    for k in range(C):
        if lag[last, k] > 0.0 and cost[k] < cost[c]:
            c = k
    f = last
    while f >= 0:
        path[f] = c
        p = back[f, c]
        f -= 1
        while f >= 0 and lag[f, 0] <= 0.0:
            f -= 1
        if p < 0:
            break
        c = p


@njit(int64(_f4, _f8, int64, _f8), **_JIT)
def pitch_marks(x, period, hop, marks):
    """One mark per vocal cycle where `period` (samples, per hop; 0 = unvoiced) says there is a
    pitch, about every 5 ms elsewhere. Inside a voiced stretch each mark sits where the cycle
    looks most like the one before, to a fraction of a sample. Returns how many."""
    n = x.shape[0]
    frames = period.shape[0]
    k = 0
    t = 0.0
    prev = -1.0                                             # last mark, if it was a voiced one
    idle = 220.0
    while t < n and k < marks.shape[0]:
        f = min(frames - 1, int(t / hop + 0.5))
        p = period[f]
        if p <= 0.0:
            marks[k] = t
            k += 1
            prev = -1.0
            step = idle
            for g in range(f + 1, min(frames, f + 3)):      # do not step over the start of a note
                if period[g] > 0.0 and g * hop - t > 1.0:
                    step = min(step, g * hop - t)
                    break
            t += step
            continue
        if prev < 0.0:                                      # first cycle: its highest peak
            a, b = int(t), min(n - 1, int(t + p))
            best = a
            for i in range(a, b):
                if x[i] > x[best]:
                    best = i
            t = float(best)
        else:
            w = int(min(p, 600.0))
            r = max(2, int(0.18 * p))
            c0 = int(round(t))
            base = int(round(prev))
            top, arg = -1e18, 0
            y0 = y2 = 0.0
            last = -1e18
            after = False
            if c0 - r - w // 2 >= 0 and c0 + r + w // 2 < n and base - w // 2 >= 0:
                for d in range(-r, r + 1):
                    s = e = 0.0
                    for i in range(-(w // 2), w // 2):
                        a_ = x[base + i]
                        b_ = x[c0 + d + i]
                        s += a_ * b_
                        e += b_ * b_
                    s = s / math.sqrt(e + 1e-9) - abs(d) * 1e-4 * abs(s)
                    if after:
                        y2, after = s, False
                    if s > top:
                        top, arg, y0, after = s, d, last, True
                        y2 = s
                    last = s
                den = y0 - 2.0 * top + y2
                off = 0.5 * (y0 - y2) / den if den < -1e-12 and y0 > -1e17 else 0.0
                t = c0 + arg + max(-0.5, min(0.5, off)) + (prev - base)
            if t <= prev + 0.4 * p:
                t = prev + p
        marks[k] = t
        k += 1
        prev = t
        t += p
    return k


@njit(void(_f4, _f8, _f8, _f8, _f8, int64, _f4), **_JIT)
def psola(x, marks, period, ratio, source, hop, out):
    """Pitch-synchronous overlap-add.

    marks   (K,)  the cycles of x (pitch_marks)
    period  (F,)  samples per cycle of x per hop, 0 = unvoiced
    ratio   (G,)  new pitch / old pitch, per hop of the OUTPUT
    source  (G,)  which sample of x is heard at each hop of the output (the time map)
    out     (m,)  accumulated into (caller zeroes it)

    Two-cycle Hann grains at their own length, so the vocal tract (the formants) stays as it is
    whatever the pitch does. Grains are read and placed between samples: rounding them to whole
    samples would roughen high notes."""
    n, m, K = x.shape[0], out.shape[0], marks.shape[0]
    F, G = period.shape[0], ratio.shape[0]
    if K < 2:
        return
    t = 0.0
    k = 0
    while t < m:
        gp = t / hop
        g = min(G - 1, int(gp))
        g1 = min(G - 1, g + 1)
        fr = gp - g
        src = source[g] + (source[g1] - source[g]) * fr
        while k + 1 < K and abs(marks[k + 1] - src) <= abs(marks[k] - src):
            k += 1
        while k > 0 and abs(marks[k - 1] - src) < abs(marks[k] - src):
            k -= 1
        c = marks[k]
        per = period[min(F - 1, int(c / hop + 0.5))]
        voiced = per > 0.0
        if voiced:
            half = per
            step = per / max(0.25, min(4.0, ratio[g] + (ratio[g1] - ratio[g]) * fr))
        else:                                               # breath and consonants pass at their own pace
            half = 0.5 * ((marks[k + 1] - c if k + 1 < K else 220.0) + (c - marks[k - 1] if k > 0 else 220.0))
            half = max(40.0, min(260.0, half))
            step = half
            c = src                                         # read on where the time map is: a plain copy
        i0 = max(0, int(math.ceil(t - half)))
        i1 = min(m - 1, int(math.floor(t + half)))
        for i in range(i0, i1 + 1):
            d = i - t
            p = c + d
            j = int(math.floor(p))
            if j < 1 or j + 2 >= n:
                continue
            u = p - j
            a, b, c1, e = x[j - 1], x[j], x[j + 1], x[j + 2]
            # 4-point, 3rd-order Lagrange
            v = (b * (1.0 - u) * (1.0 + u) * (2.0 - u) * 0.5 + c1 * u * (1.0 + u) * (2.0 - u) * 0.5
                 - a * u * (1.0 - u) * (2.0 - u) / 6.0 - e * u * (1.0 + u) * (1.0 - u) / 6.0)
            out[i] += v * (0.5 + 0.5 * math.cos(math.pi * d / half))
        t += step


@njit(int64(_f8_2, float64, _i8), **_JIT)
def cheapest_path(cost, move, path):
    """Viterbi over (frames, states): sum of cost plus `move` for every change of state."""
    F, S = cost.shape
    if F == 0:
        return 0
    acc = cost[0].copy()
    back = np.empty((F, S), dtype=np.int64)
    for f in range(1, F):
        b = 0
        for s in range(S):
            if acc[s] < acc[b]:
                b = s
        go = acc[b] + move
        for s in range(S):
            if acc[s] <= go:
                back[f, s] = s
                acc[s] = acc[s] + cost[f, s]
            else:
                back[f, s] = b
                acc[s] = go + cost[f, s]
    b = 0
    for s in range(S):
        if acc[s] < acc[b]:
            b = s
    for f in range(F - 1, -1, -1):
        path[f] = b
        if f:
            b = back[f, b]
    return F


# ---- small loops that would keep Python's lock busy, and with it the render thread waiting
@njit(void(float32[:, ::1], _i8, int64, _f8), **_JIT)
def overlap_add(seg, frame, hop, out):
    """Row i of `seg` starts at sample frame[i] * hop."""
    n = seg.shape[1]
    for i in range(seg.shape[0]):
        a = frame[i] * hop
        for k in range(min(n, out.shape[0] - a)):
            out[a + k] += seg[i, k]


@njit(void(_f8, float64, float64, float64, _f8), **_JIT)
def glide(x, y, up, down, out):
    """One-pole smoothing from `y` on, with its own speed for rising and falling."""
    for i in range(x.shape[0]):
        y += (x[i] - y) * (up if x[i] > y else down)
        out[i] = y


@njit(float64(_f8, int64, int64), **_JIT)
def median_of_last(x, n, k):
    """Median of the last k of the first n values."""
    m = min(n, k)
    w = np.sort(x[n - m:n])
    return w[m // 2] if m % 2 else 0.5 * (w[m // 2 - 1] + w[m // 2])

