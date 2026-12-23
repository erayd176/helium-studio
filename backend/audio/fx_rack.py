"""Per-track FX chains and the master bus.

Studio effects are Pedalboard (JUCE) plugins processed block-by-block with reset=False,
so reverb/delay/phaser tails are seamless. Parameter changes glide over a few blocks and
plugins are hot-swapped in and out of the chain only when their mix has faded to zero,
which keeps edits click-free. The Leslie and the sidechain pump are custom NumPy DSP.
"""
from __future__ import annotations

import math

import numpy as np
import pedalboard as pb

from backend.audio.dsp import F32, RotarySpeaker, db_to_gain
from backend.config import BLOCK_SIZE, PTT_DUCK_DB, SAMPLE_RATE
from backend.state.models import FXConfig

_SMOOTH = ("lowpass_hz", "highpass_hz", "phaser_mix", "phaser_rate_hz", "rotary_leslie", "chorus_mix",
           "drive_db", "delay_mix", "reverb_mix", "reverb_room", "compressor_amount", "sidechain_duck",
           "eq_low_db", "eq_high_db", "bitcrush", "tremolo_depth", "autopan_depth", "filter_lfo_depth",
           "stereo_width", "delay_feedback")
_LOG = {"lowpass_hz", "highpass_hz"}       # glide these in octaves, not Hz
FADE_CLOSED_HZ = 220.0                      # low-pass of a closed filter in a fade
BUILD_TOP_HZ = 900.0                        # high-pass at the top of a build-up


class TrackFX:
    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.hp = pb.HighpassFilter(cutoff_frequency_hz=30.0)
        self.lp = pb.LadderFilter(mode=pb.LadderFilter.Mode.LPF24, cutoff_hz=18000.0, resonance=0.22, drive=1.0)
        self.drive = pb.Distortion(drive_db=0.0)
        self.drive_trim = pb.Gain(gain_db=0.0)
        self.phaser = pb.Phaser(rate_hz=0.6, depth=0.6, centre_frequency_hz=900.0, feedback=0.45, mix=0.0)
        self.chorus = pb.Chorus(rate_hz=0.9, depth=0.28, centre_delay_ms=8.0, feedback=0.08, mix=0.0)
        self.comp = pb.Compressor(threshold_db=-12.0, ratio=2.0, attack_ms=8.0, release_ms=120.0)
        self.comp_gain = pb.Gain(gain_db=0.0)
        self.delay = pb.Delay(delay_seconds=0.37, feedback=0.4, mix=0.0)
        self.reverb = pb.Reverb(room_size=0.5, damping=0.45, wet_level=0.0, dry_level=0.5, width=1.0)
        self.rotary = RotarySpeaker(sr)
        self.eq_lo = pb.LowShelfFilter(cutoff_frequency_hz=180.0, gain_db=0.0, q=0.7)
        self.eq_hi = pb.HighShelfFilter(cutoff_frequency_hz=5000.0, gain_db=0.0, q=0.7)
        self.tremolo_beats = 0.5
        self.filter_lfo_beats = 1.0
        self.bpm = 120.0
        self._free_beat = 0.0                 # LFO clock while the transport is stopped
        self._cr_phase = 0
        self._cr_hold = np.zeros(2, dtype=F32)
        d = FXConfig()
        self.cur = {k: float(getattr(d, k)) for k in _SMOOTH}
        self.cur["reverb_mix"] = 0.0
        self.tgt = dict(self.cur)
        self.delay_seconds = 0.37
        self._active: tuple = ()
        self._pre: pb.Pedalboard | None = None
        self._post: pb.Pedalboard | None = None
        self._first = True
        # a running fade over bars (engine.Fade): where the filter stands between closed (0) and its
        # setting (1), and how far a build-up has lifted the lows out (0..1). None = no fade.
        self.auto_lp: float | None = None
        self.auto_hp: float | None = None

    # called on the render thread (via the engine's command queue)
    def configure(self, fx: FXConfig, bpm: float) -> None:
        for k in _SMOOTH:
            self.tgt[k] = float(getattr(fx, k))
        self.rotary.set_fast(fx.rotary_speed == "fast")
        self.tremolo_beats = float(fx.tremolo_beats)
        self.filter_lfo_beats = float(fx.filter_lfo_beats)
        self.bpm = float(bpm)
        secs = min(1.9, max(0.02, fx.delay_beats * 60.0 / max(40.0, bpm)))
        if abs(secs - self.delay_seconds) > 1e-4:
            self.delay_seconds = secs
            self.delay.delay_seconds = secs
        if self._first:                      # a brand-new track starts at its settings, no glide
            self.cur = dict(self.tgt)
            self._first = False
        elif self.auto_lp is not None and self.auto_lp < 0.02:
            self.cur["lowpass_hz"] = self.tgt["lowpass_hz"]      # a fade holds the filter shut: nobody hears this

    def _glide(self) -> None:
        cur, tgt = self.cur, self.tgt
        for k in _SMOOTH:
            c, t = cur[k], tgt[k]
            if c == t:
                continue
            if k in _LOG:
                lc, lt = math.log2(c), math.log2(t)
                lc += (lt - lc) * 0.22
                c = t if abs(lt - lc) < 0.01 else 2.0 ** lc
            else:
                c += (t - c) * 0.3
                if abs(t - c) < 1e-3:
                    c = t
            cur[k] = c

    def _apply(self) -> None:
        c = self.cur
        low, high = c["lowpass_hz"], c["highpass_hz"]
        if self.auto_lp is not None and low > FADE_CLOSED_HZ:
            low = FADE_CLOSED_HZ * (low / FADE_CLOSED_HZ) ** self.auto_lp
        if self.auto_hp is not None and high < BUILD_TOP_HZ:
            high = high * (BUILD_TOP_HZ / high) ** self.auto_hp
        active = (
            high > 34.0,
            low < 17500.0 or c["filter_lfo_depth"] > 0.002,
            c["drive_db"] > 0.05,
            c["phaser_mix"] > 0.002,
            c["chorus_mix"] > 0.002,
            c["compressor_amount"] > 0.02,
            c["delay_mix"] > 0.002,
            c["reverb_mix"] > 0.002,
            abs(c["eq_low_db"]) > 0.1,
            abs(c["eq_high_db"]) > 0.1,
        )
        hp, lp, drv, pha, cho, cmp_, dly, rev, eql, eqh = active
        if hp:
            self.hp.cutoff_frequency_hz = high
        if lp:
            self.lp.cutoff_hz = max(60.0, low * self._lfo_cut)
        if eql:
            self.eq_lo.gain_db = c["eq_low_db"]
        if eqh:
            self.eq_hi.gain_db = c["eq_high_db"]
        if drv:
            self.drive.drive_db = c["drive_db"]
            self.drive_trim.gain_db = -0.55 * c["drive_db"]
        if pha:
            self.phaser.mix = c["phaser_mix"]
            self.phaser.rate_hz = c["phaser_rate_hz"]
        if cho:
            self.chorus.mix = c["chorus_mix"]
        if cmp_:
            a = c["compressor_amount"]
            self.comp.threshold_db = -8.0 - 22.0 * a
            self.comp.ratio = 1.5 + 4.5 * a
            self.comp_gain.gain_db = 7.0 * a
        if dly:
            self.delay.mix = c["delay_mix"]
            self.delay.feedback = min(0.9, max(0.0, c["delay_feedback"]))
        if rev:
            m = c["reverb_mix"]
            # JUCE scales dry x2 and wet x3 internally, so 0.5 is unity dry
            self.reverb.wet_level = 0.42 * m
            self.reverb.dry_level = 0.5 * (1.0 - 0.4 * m)
            self.reverb.room_size = c["reverb_room"]
        if active != self._active:
            prev = self._active or (False,) * 10
            plugs = (self.hp, self.lp, self.drive, self.phaser, self.chorus, self.comp, self.delay, self.reverb,
                     self.eq_lo, self.eq_hi)
            for was, now, plug in zip(prev, active, plugs):
                if now and not was:
                    plug.reset()             # clear stale tails before a plugin re-enters the chain
            pre = []
            if hp:
                pre.append(self.hp)
            if lp:
                pre.append(self.lp)
            if eql:
                pre.append(self.eq_lo)
            if eqh:
                pre.append(self.eq_hi)
            if drv:
                pre += [self.drive, self.drive_trim]
            if pha:
                pre.append(self.phaser)
            if cho:
                pre.append(self.chorus)
            post = []
            if cmp_:
                post += [self.comp, self.comp_gain]
            if dly:
                post.append(self.delay)
            if rev:
                post.append(self.reverb)
            self._pre = pb.Pedalboard(pre) if pre else None
            self._post = pb.Pedalboard(post) if post else None
            self._active = active

    _lfo_cut = 1.0

    def process(self, x: np.ndarray, beat0: float, beats_per_sample: float, playing: bool) -> np.ndarray:
        self._glide()
        n = x.shape[1]
        c = self.cur
        moving = c["tremolo_depth"] > 0.002 or c["autopan_depth"] > 0.002 or c["filter_lfo_depth"] > 0.002
        beats = None
        if moving:                             # tempo clock for the synced movers (free-running when stopped)
            if playing:
                self._free_beat = beat0 + n * beats_per_sample
                beats = beat0 + np.arange(n) * beats_per_sample
            else:
                step = self.bpm / 60.0 / self.sr
                beats = self._free_beat + np.arange(n) * step
                self._free_beat += n * step
            fd = c["filter_lfo_depth"]
            if fd > 0.002:                     # auto-filter: the low-pass dips and reopens once per cycle
                ph = (beats[n // 2] / self.filter_lfo_beats) % 1.0
                self._lfo_cut = 2.0 ** (-fd * 5.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * ph)))
            else:
                self._lfo_cut = 1.0
        else:
            self._lfo_cut = 1.0
        self._apply()
        crush = c["bitcrush"]
        if crush > 0.002:                      # lo-fi: hold samples (lower rate) and round them (fewer bits)
            hold = 1 + int(crush * crush * 22.0)
            if hold > 1:
                pos = np.arange(n) + self._cr_phase
                src = np.arange(n) - (pos % hold)
                held = np.where(src >= 0, x[:, np.maximum(src, 0)], self._cr_hold[:, None])
                self._cr_phase = int((self._cr_phase + n) % hold)
                self._cr_hold = held[:, -1].copy()
                x = held
            levels = 2.0 ** (15.0 - 11.0 * crush)
            x = (np.round(x * levels) / levels).astype(F32)
        if self._pre is not None:
            x = self._pre.process(x, self.sr, buffer_size=n, reset=False)
        rot = self.cur["rotary_leslie"]
        if rot > 0.002:
            wet = self.rotary.process(x)
            x = wet if rot >= 0.999 else x * F32(1.0 - rot) + wet * F32(rot)
        if self._post is not None:
            x = self._post.process(x, self.sr, buffer_size=n, reset=False)
        duck = self.cur["sidechain_duck"]
        if duck > 0.002 and playing:
            frac = (beat0 + np.arange(n) * beats_per_sample) % 1.0
            d = np.where(frac < 0.5, (1.0 - frac * 2.0) ** 2, 0.0)
            d = np.where(frac > 0.965, (frac - 0.965) / 0.035, d)     # ~15 ms pre-ramp: no click on the beat
            x = x * (1.0 - duck * 0.92 * d).astype(F32)
        if beats is not None:
            td, pd = c["tremolo_depth"], c["autopan_depth"]
            if td > 0.002 or pd > 0.002:
                ph = 2.0 * math.pi * beats / self.tremolo_beats
                g = 1.0 - td * (0.5 - 0.5 * np.cos(ph)) if td > 0.002 else 1.0
                if pd > 0.002:
                    sway = np.sin(ph)
                    x = np.stack((x[0] * (g * (1.0 - pd * (0.5 + 0.5 * sway))),
                                  x[1] * (g * (1.0 - pd * (0.5 - 0.5 * sway))))).astype(F32)
                else:
                    x = x * g.astype(F32)
        width = c["stereo_width"]
        if abs(width - 1.0) > 0.01:
            mid = (x[0] + x[1]) * F32(0.5)
            side = (x[0] - x[1]) * F32(0.5 * width)
            x = np.stack((mid + side, mid - side))
        return x


def soft_clip(x: np.ndarray, knee: float = 0.72, ceiling: float = 0.985) -> np.ndarray:
    """Memoryless safety limiter: transparent below the knee, then a tanh shoulder that
    can never exceed the ceiling. Zero latency, no state, so it cannot pump or click."""
    a = np.abs(x)
    if float(a.max()) <= knee:
        return x
    span = 1.0 - knee
    over = knee + span * np.tanh((a - knee) / span)
    return (np.where(a > knee, np.sign(x) * over, x) * ceiling).astype(F32)


class MasterBus:
    """Glue compressor + soft-clip limiter, master volume and the push-to-talk duck: the loop
    steps back but keeps its hats and snares, so it can be sung over while talking."""

    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        # (JUCE's Limiter adds ~+4.7 dB of make-up and hard-clips, so the ceiling is
        # handled by soft_clip instead.)
        self.board = pb.Pedalboard([
            pb.Compressor(threshold_db=-13.0, ratio=2.5, attack_ms=10.0, release_ms=160.0),
            pb.Gain(gain_db=4.5),
        ])
        self.duck = 0.0
        self.duck_target = 0.0
        self.gain = 0.9
        self.gain_target = 0.9
        self._duck_step = BLOCK_SIZE / (0.07 * sr)       # full duck in ~70 ms

    def process(self, x: np.ndarray) -> np.ndarray:
        return self.talk(self.bus(x))

    def bus(self, x: np.ndarray) -> np.ndarray:
        """Volume, compressor and limiter: the finished mix."""
        n = x.shape[1]
        if self.gain != self.gain_target:
            g = np.linspace(self.gain, self.gain_target, n, dtype=F32)
            self.gain = self.gain_target
            x = x * g
        elif self.gain != 1.0:
            x = x * F32(self.gain)
        return soft_clip(self.board.process(x, self.sr, buffer_size=n, reset=False))

    def talk(self, x: np.ndarray) -> np.ndarray:
        """The push-to-talk duck, on the way to the speakers only."""
        n = x.shape[1]
        d0 = self.duck
        if d0 != self.duck_target:
            step = self._duck_step * (n / BLOCK_SIZE)
            d1 = min(self.duck_target, d0 + step) if self.duck_target > d0 else max(self.duck_target, d0 - step)
        else:
            d1 = d0
        if d0 > 0.0 or d1 > 0.0:
            d = np.linspace(d0, d1, n, dtype=F32)
            x = x * np.power(F32(10.0), d * F32(PTT_DUCK_DB / 20.0))
        self.duck = d1
        return np.clip(x, -1.0, 1.0)


def click_sound(accent: bool, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Count-in metronome blip (stereo)."""
    n = int(sr * 0.05)
    t = np.arange(n) / sr
    f = 1760.0 if accent else 1175.0
    x = np.sin(2 * math.pi * f * t) * np.exp(-t / 0.012) * (0.55 if accent else 0.4)
    x[:32] *= np.linspace(0.0, 1.0, 32)
    return np.stack((x, x)).astype(F32)


def chirp_sound(sr: int = SAMPLE_RATE) -> np.ndarray:
    """What the latency check plays on every beat (stereo): 2 ms rising from 800 Hz to 9 kHz. Unlike
    a beep it matches itself at one single delay, so the round trip can be read to the sample."""
    n = int(sr * 0.002)
    t = np.arange(n) / sr
    x = np.sin(2 * math.pi * (800.0 * t + 0.5 * (9000.0 - 800.0) / 0.002 * t * t)) * np.hanning(n) ** 0.25 * 0.8
    return np.stack((x, x)).astype(F32)


__all__ = ["TrackFX", "MasterBus", "click_sound", "chirp_sound", "db_to_gain"]
