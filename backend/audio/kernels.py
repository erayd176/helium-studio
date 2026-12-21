"""Per-sample DSP kernels, compiled with Numba.

NumPy is great for whole-block maths but cannot express recursion (filters with their own
state per voice, feedback delay lines, resonator banks). These kernels do exactly that part
and nothing else; voice bookkeeping stays in the instrument classes.

Every kernel has an explicit type signature, so it is compiled when this module is imported
(a few seconds the very first time, then loaded from the on-disk cache) and can never start
compiling on the audio thread: an array of the wrong dtype is a TypeError, not a silent stall.
"""
from __future__ import annotations

import math
import threading

import numpy as np
from numba import boolean, float32, float64, int64, njit, void

_JIT = dict(cache=True, fastmath=True, nogil=True)
_f4_2 = float32[:, :]
_f8_1 = float64[:]
_f8_2 = float64[:, :]
_i8_1 = int64[:]
_b_1 = boolean[:]

LP24, LP12, BP, HP, NOTCH = 0, 1, 2, 3, 4
FILTER_MODES = {"lp24": LP24, "lp12": LP12, "bp": BP, "hp": HP, "notch": NOTCH}
_CTRL = 16          # filter coefficients are refreshed every 16 samples and glided in between


@njit(void(_f4_2, _f4_2, _f4_2, _f8_1, float64, float64, float64, _f8_1, _f8_1, float64, float64, float64, int64,
           float64, float64[:, :, :], _f8_1, _f8_2), **_JIT)
def voice_filter_mix(L, R, amp, t_on, f_att, f_dec, f_sus, env_oct, base_oct, lfo0, lfo1, q, mode, sr, state, g_prev, out):
    """Per-voice resonant filter + amplitude envelope, summed to stereo.

    L, R      (A, n)  oscillator sum of each voice, already panned
    amp       (A, n)  amplitude envelope * velocity
    t_on      (A,)    samples since the voice's note-on at the start of this segment
    f_att/f_dec       filter envelope attack / decay time constant, in samples
    f_sus             filter envelope sustain level 0..1
    env_oct   (A,)    envelope depth in octaves (velocity already applied)
    base_oct  (A,)    log2(Hz) of the resting cutoff, key tracking included
    lfo0/lfo1         cutoff LFO offset in octaves at segment start / end
    state     (A, 2, 4) integrator states; g_prev (A,) last coefficient (for click-free glides)
    out       (2, n)  accumulated into (caller zeroes it)
    """
    A = L.shape[0]
    n = L.shape[1]
    k1 = 1.0 / 0.7071 if mode == 0 else 1.0 / q
    k2 = 1.0 / q
    top = 0.45 * sr
    inv_n = 1.0 / n
    for a in range(A):
        g = g_prev[a]
        s00, s01, s02, s03 = state[a, 0, 0], state[a, 0, 1], state[a, 0, 2], state[a, 0, 3]
        s10, s11, s12, s13 = state[a, 1, 0], state[a, 1, 1], state[a, 1, 2], state[a, 1, 3]
        i = 0
        while i < n:
            m = _CTRL if n - i > _CTRL else n - i
            t = t_on[a] + i + m
            if t < f_att:
                e = t / f_att
            else:
                e = f_sus + (1.0 - f_sus) * math.exp(-(t - f_att) / f_dec)
            oct_ = base_oct[a] + env_oct[a] * e + lfo0 + (lfo1 - lfo0) * (i + m) * inv_n
            fc = 2.0 ** oct_
            if fc < 20.0:
                fc = 20.0
            elif fc > top:
                fc = top
            g1 = math.tan(math.pi * fc / sr)
            if g <= 0.0:
                g = g1
            dg = (g1 - g) / m
            for j in range(i, i + m):
                g += dg
                a1 = 1.0 / (1.0 + g * (g + k1))
                a2 = g * a1
                a3 = g * a2
                b1 = 1.0 / (1.0 + g * (g + k2))
                b2 = g * b1
                b3 = g * b2
                # ---- left
                x = L[a, j]
                v3 = x - s01
                v1 = a1 * s00 + a2 * v3
                v2 = s01 + a2 * s00 + a3 * v3
                s00 = 2.0 * v1 - s00
                s01 = 2.0 * v2 - s01
                if mode == 0:
                    v3 = v2 - s03
                    w1 = b1 * s02 + b2 * v3
                    w2 = s03 + b2 * s02 + b3 * v3
                    s02 = 2.0 * w1 - s02
                    s03 = 2.0 * w2 - s03
                    yl = w2
                elif mode == 1:
                    yl = v2
                elif mode == 2:
                    yl = v1
                elif mode == 3:
                    yl = x - k1 * v1 - v2
                else:
                    yl = x - k1 * v1
                # ---- right
                x = R[a, j]
                v3 = x - s11
                v1 = a1 * s10 + a2 * v3
                v2 = s11 + a2 * s10 + a3 * v3
                s10 = 2.0 * v1 - s10
                s11 = 2.0 * v2 - s11
                if mode == 0:
                    v3 = v2 - s13
                    w1 = b1 * s12 + b2 * v3
                    w2 = s13 + b2 * s12 + b3 * v3
                    s12 = 2.0 * w1 - s12
                    s13 = 2.0 * w2 - s13
                    yr = w2
                elif mode == 1:
                    yr = v2
                elif mode == 2:
                    yr = v1
                elif mode == 3:
                    yr = x - k1 * v1 - v2
                else:
                    yr = x - k1 * v1
                e_amp = amp[a, j]
                out[0, j] += yl * e_amp
                out[1, j] += yr * e_amp
            i += m
        g_prev[a] = g
        state[a, 0, 0], state[a, 0, 1], state[a, 0, 2], state[a, 0, 3] = s00, s01, s02, s03
        state[a, 1, 0], state[a, 1, 1], state[a, 1, 2], state[a, 1, 3] = s10, s11, s12, s13


@njit(void(float32[:, :, :], _i8_1, _f8_2, _f8_2, _f8_1, _f8_1, _f8_1, _f8_1, _f8_2, boolean, _f4_2, _f4_2), **_JIT)
def wt_osc(table, mip, phase, inc, pos0, pos1, gl, gr, pm, use_pm, outL, outR):
    """Morphing wavetable oscillator bank.

    table  (F, M, T+1) float32: F frames x M band-limited octaves x one cycle (+ guard sample)
    mip    (A,)        octave to read per voice (picked from its pitch -> no aliasing)
    phase  (A, U)      oscillator phases in cycles, advanced in place
    inc    (A, U)      cycles per sample
    pos0/pos1 (A,)     frame position 0..1 at segment start / end
    gl, gr (U,)        unison pan gains
    pm     (A, n)      pitch multiplier (glide, vibrato) when use_pm
    """
    A = phase.shape[0]
    U = phase.shape[1]
    n = outL.shape[1]
    F = table.shape[0]
    T = table.shape[2] - 1
    inv_n = 1.0 / n
    for a in range(A):
        m = mip[a]
        p0 = pos0[a]
        dp = (pos1[a] - p0) * inv_n
        for i in range(n):
            fpos = (p0 + dp * i) * (F - 1)
            if fpos < 0.0:
                fpos = 0.0
            elif fpos > F - 1.0:
                fpos = F - 1.0
            f0 = int(fpos)
            f1 = f0 + 1 if f0 < F - 1 else f0
            ff = fpos - f0
            mult = pm[a, i] if use_pm else 1.0
            accl = 0.0
            accr = 0.0
            for u in range(U):
                ph = phase[a, u]
                x = ph * T
                i0 = int(x)
                fr = x - i0
                s0 = table[f0, m, i0]
                s0 += fr * (table[f0, m, i0 + 1] - s0)
                s1 = table[f1, m, i0]
                s1 += fr * (table[f1, m, i0 + 1] - s1)
                s = s0 + ff * (s1 - s0)
                accl += gl[u] * s
                accr += gr[u] * s
                ph += inc[a, u] * mult
                ph -= math.floor(ph)
                if ph >= 1.0 or ph < 0.0:
                    ph = 0.0
                phase[a, u] = ph
            outL[a, i] = accl
            outR[a, i] = accr


@njit(void(_f8_2, _i8_1, _i8_1, _f8_1, _f8_1, _f8_1, _f8_1, _f8_1, _f8_1, _b_1, _f8_1, _f8_1, _i8_1, float64, _f8_2,
           _f8_1), **_JIT)
def ks_render(buf, widx, dlen, ap_c, ap_x, ap_y, lp_s, lp_x, rho, active, gl, gr, tap, tap_mix, out, energy):
    """Plucked strings: one feedback delay line per string (extended Karplus-Strong).

    buf    (S, BL)  circular delay lines, pre-loaded with the pluck at note-on
    widx   (S,)     write positions
    dlen   (S,)     integer loop delay; ap_c: all-pass coefficient for the fractional part (tuning)
    lp_s   (S,)     loss filter y = (1-s) x + s x[-1]  (how fast the highs die)
    rho    (S,)     loop gain (how fast everything dies; lowered at note-off)
    tap    (S,)     second read point for an electric pickup comb; tap_mix its amount
    out    (2, n)   accumulated into; energy (S,) mean square of each string over this segment
    """
    S = buf.shape[0]
    BL = buf.shape[1]
    n = out.shape[1]
    for s in range(S):
        if not active[s]:
            energy[s] = 0.0
            continue
        w = widx[s]
        d = dlen[s]
        c = ap_c[s]
        x1 = ap_x[s]
        y1 = ap_y[s]
        ls = lp_s[s]
        lx = lp_x[s]
        r = rho[s]
        l = gl[s]
        rr = gr[s]
        tp = tap[s]
        acc = 0.0
        for i in range(n):
            ri = w - d
            if ri < 0:
                ri += BL
            x = buf[s, ri]
            y = c * x + x1 - c * y1          # fractional delay
            x1 = x
            y1 = y
            v = ((1.0 - ls) * y + ls * lx) * r
            lx = y
            buf[s, w] = v
            o = v
            if tap_mix > 0.0:
                ti = w - tp
                if ti < 0:
                    ti += BL
                o = v - tap_mix * buf[s, ti]
            out[0, i] += o * l
            out[1, i] += o * rr
            acc += v * v
            w += 1
            if w >= BL:
                w = 0
        widx[s] = w
        ap_x[s] = x1
        ap_y[s] = y1
        lp_x[s] = lx
        energy[s] = acc / n


@njit(void(_f8_2, _f8_2, _f8_2, _f8_2, _f8_2, _f8_2, _f8_2, _i8_1, _b_1, _f8_1, _f8_1, _f8_1, _f8_1, _f8_2, _f8_1),
      **_JIT)
def modal_render(c1, r2, s1, s2, gl, gr, imp, count, active, vgain, vtarget, vstep, vdecay, out, energy):
    """Struck objects: a bank of decaying resonators per voice (strings of a piano, the bars of a
    vibraphone, the partials of a bell).

    c1, r2 (V, P)   resonator coefficients: y = c1*y[-1] - r2*y[-2]
    s1, s2 (V, P)   states;  imp (V, P) impulse injected at the first sample (the strike), then cleared
    gl, gr (V, P)   output gain of each partial (level * pan)
    count  (V,)     partials in use
    vgain  (V,)     voice gain now; it rises by vstep per sample up to vtarget (soft attack) and is
                    multiplied by vdecay per sample (1.0 while the key is down, < 1 after release)
    """
    V = c1.shape[0]
    n = out.shape[1]
    tl = np.zeros(n)
    tr = np.zeros(n)
    for v in range(V):
        if not active[v]:
            energy[v] = 0.0
            continue
        tl[:] = 0.0
        tr[:] = 0.0
        e = 0.0
        for p in range(count[v]):
            a = c1[v, p]
            b = r2[v, p]
            y1 = s1[v, p]
            y2 = s2[v, p]
            l = gl[v, p]
            r = gr[v, p]
            y = a * y1 - b * y2 + imp[v, p]
            imp[v, p] = 0.0
            y2 = y1
            y1 = y
            tl[0] += l * y
            tr[0] += r * y
            for i in range(1, n):
                y = a * y1 - b * y2
                y2 = y1
                y1 = y
                tl[i] += l * y
                tr[i] += r * y
            s1[v, p] = y1
            s2[v, p] = y2
            e += y1 * y1 + y2 * y2
        g = vgain[v]
        tgt = vtarget[v]
        st = vstep[v]
        dec = vdecay[v]
        for i in range(n):
            if g < tgt:
                g += st
                if g > tgt:
                    g = tgt
            g *= dec
            out[0, i] += tl[i] * g
            out[1, i] += tr[i] * g
        vgain[v] = g
        energy[v] = e * g * g


@njit(void(float32[:], float64, float64, _f8_1, _f8_1, _f4_2, _f8_1, _f8_1, _f8_2), **_JIT)
def sampler_render(sample, loop_start, loop_end, pos, inc, amp, gl, gr, out):
    """Pitched playback of a mono sample with a sustain loop.

    sample (N,) float32; loop_start/loop_end sample indices (loop_end <= N-1)
    pos (A,) read positions (advanced in place), inc (A,) playback rate, amp (A, n) envelope
    """
    A = pos.shape[0]
    n = out.shape[1]
    span = loop_end - loop_start
    for a in range(A):
        p = pos[a]
        step = inc[a]
        l = gl[a]
        r = gr[a]
        for i in range(n):
            i0 = int(p)
            fr = p - i0
            s = sample[i0] + fr * (sample[i0 + 1] - sample[i0])
            e = amp[a, i]
            out[0, i] += s * e * l
            out[1, i] += s * e * r
            p += step
            if p >= loop_end:
                p -= span
        pos[a] = p


_ready = False
_lock = threading.Lock()


def ensure_compiled() -> None:
    """Touch every kernel once (off the audio thread) so its machine code is paged in."""
    global _ready
    if _ready:
        return
    with _lock:
        if _ready:
            return
        n = 32
        f4 = np.zeros((1, n), dtype=np.float32)
        out = np.zeros((2, n))
        one = np.ones(1)
        for mode in range(5):
            voice_filter_mix(f4, f4, np.ones((1, n), dtype=np.float32), np.zeros(1), 100.0, 1000.0, 0.5, one,
                             one * 10.0, 0.0, 0.0, 1.0, mode, 44100.0, np.zeros((1, 2, 4)), np.zeros(1), out)
        tab = np.zeros((2, 2, 9), dtype=np.float32)
        wt_osc(tab, np.zeros(1, dtype=np.int64), np.zeros((1, 2)), np.full((1, 2), 0.01), np.zeros(1), one,
               np.ones(2), np.ones(2), np.ones((1, n)), True, f4.copy(), f4.copy())
        ks_render(np.zeros((1, 64)), np.zeros(1, dtype=np.int64), np.full(1, 20, dtype=np.int64), np.zeros(1),
                  np.zeros(1), np.zeros(1), np.full(1, 0.3), np.zeros(1), np.full(1, 0.99), np.ones(1, dtype=np.bool_),
                  one, one, np.full(1, 5, dtype=np.int64), 0.5, out, np.zeros(1))
        modal_render(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)), np.ones((1, 2)),
                     np.ones((1, 2)), np.zeros((1, 2)), np.full(1, 2, dtype=np.int64), np.ones(1, dtype=np.bool_),
                     np.zeros(1), one, one * 0.1, one, out, np.zeros(1))
        sampler_render(np.zeros(64, dtype=np.float32), 8.0, 48.0, np.zeros(1), one, np.ones((1, n), dtype=np.float32),
                       one, one, out)
        _ready = True
