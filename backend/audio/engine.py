"""Audio engine: master clock, double-buffered render worker and the sound-card callback.

Threading model (the part that keeps Python audio glitch-free):

  * `_render_loop` (dedicated thread) renders 512-frame stereo blocks and pushes them into
    a bounded queue of QUEUE_BLOCKS. All synthesis / FX / sequencing happens here.
  * The PortAudio callback only pops a pre-rendered block and copies it out. No Python
    work that can stall on the GC or the GIL for long ever runs inside it.
  * Other threads never touch audio objects directly. Immediate edits (mute, gain, FX)
    are closures on `_commands`, run at the next block start. Structural edits (notes,
    instruments, tempo, track add/remove) are built off-thread into a `Plan` and swapped
    in sample-accurately when the sequencer crosses the next bar line. A plan also carries the
    mix (gain, pan, mute, solo), so mutes that belong to a scene land together with its notes.
"""
from __future__ import annotations

import collections
import logging
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from backend.audio import devices
from backend.audio.dsp import F32, pan_gains
from backend.audio.fx_rack import FADE_CLOSED_HZ, MasterBus, TrackFX, chirp_sound, click_sound
from backend.audio.instruments import NOTE_OFF, NOTE_ON, Instrument, build_instrument, structural_sig
from backend.audio.instruments.midi_out import MidiSender
from backend.audio.sequencer import Clip, NoteScheduler, Transport, clip_signature, compile_clip
from backend.config import BEATS_PER_BAR, BLOCK_SIZE, QUEUE_BLOCKS, QUEUE_BLOCKS_LOW, SAMPLE_RATE, settings
from backend.state.models import FXConfig, SongState, Track

log = logging.getLogger("helium.engine")

N_BANDS = 16
SENT_BLOCKS = 120 * SAMPLE_RATE // BLOCK_SIZE      # two minutes, as long as the microphone's memory
CUT_IN, CUT_OUT = 48, 256      # samples a track takes to come in / go out when that happens on a bar line
FADE_KINDS = ("in", "out", "open", "close", "sweep", "build")
HELD_FADES = ("out", "close")  # these keep their end value until the studio made it permanent


@dataclass
class Fade:
    """A move over several bars that starts on the next bar line.

    in / out: the level. open / close / sweep: the low-pass. build: the high-pass climbs and snaps
    back on the bar it ends on. `track_id` "" is the whole mix (in / out only)."""
    track_id: str
    kind: str
    bars: int
    b0: float = -1.0           # beat it started on (< 0: waiting for the bar line)

    def progress(self, beat: float) -> float:
        return 0.0 if self.b0 < 0 else min(1.0, max(0.0, (beat - self.b0) / (self.bars * BEATS_PER_BAR)))


class BeatLedger:
    """Which beat was at which sample. The render thread writes a line whenever the clock starts,
    stops, changes tempo or crosses a bar line, so what a microphone heard can be placed on the
    loop to the sample afterwards, however late anybody asks. The beat in the telemetry is what the
    listener hears at that moment, 15 to 40 ms behind and polled: good enough to look at, not to
    record against."""

    def __init__(self, sr: int, lines: int = 1024):
        self.sr = sr
        self._lines: collections.deque = collections.deque(maxlen=lines)    # (sample, beat, samples per beat, playing)

    def write(self, t: int, beat: float, spb: float, playing: bool) -> None:
        self._lines.append((int(t), float(beat), float(spb), bool(playing)))

    def beat_at(self, t: float) -> float | None:
        """The beat at timeline sample `t`, None when the loop stood still then."""
        for at, beat, spb, playing in reversed(tuple(self._lines)):
            if at <= t:
                return beat + (t - at) / spb if playing else None
        return None


class TrackRuntime:
    """Everything the render thread needs for one track."""

    def __init__(self, tid: str, role: str, sr: int):
        self.id = tid
        self.role = role
        self.sr = sr
        self.instrument: Instrument | None = None
        self.dying: list[list] = []              # [instrument, frames_left] ringing out after a swap
        self.clip: Clip | None = None
        self.sched = NoteScheduler()
        self.fx = TrackFX(sr)
        self.buf = np.zeros((2, BLOCK_SIZE), dtype=F32)
        self.gain = 0.8
        self.pan = 0.0
        self.muted = False
        self.solo = False
        self.gl = 0.0                            # gains currently applied (ramped per block)
        self.gr = 0.0
        self.level = 0.0
        self.midi: MidiSender | None = None
        self.fade_left = -1                      # >=0 while a removed track rings out
        self.preview: collections.deque = collections.deque()   # (timeline sample, kind, pitch, vel)
        self.audition = 0             # frames for which an audition is heard even if the track is muted
        self.live: collections.deque = collections.deque()      # (kind, pitch, vel) from a keyboard
        self.fade = 1.0                          # level factor of a running fade in / out
        self.late = False                        # a mute, solo or level waits for the bar line
        self.late_fx = False                     # effects do

    def preview_events(self, t0: int, m: int) -> list:
        """Audition notes that fall into the next m frames (only used while stopped)."""
        q = self.preview
        out = []
        while q and q[0][0] < t0 + m:
            t, kind, pitch, vel = q.popleft()
            out.append((min(m - 1, max(0, t - t0)), kind, pitch, vel))
        return out

    def set_mix(self, gain: float, pan: float, muted: bool, solo: bool) -> None:
        self.gain, self.pan, self.muted, self.solo = gain, pan, muted, solo

    def target_gains(self, any_solo: bool) -> tuple[float, float]:
        if ((self.muted or (any_solo and not self.solo)) and self.audition <= 0) or self.fade_left == 0:
            return 0.0, 0.0
        a = self.gain ** 1.6 * self.fade
        l, r = pan_gains(self.pan)
        return a * l, a * r

    def notes_off(self, hard: bool = False) -> None:
        pitches = self.sched.flush()
        inst = self.instrument
        if inst is not None:
            if hard:
                inst.all_notes_off()
            else:
                for p in pitches:
                    inst.note_off(p)
        if self.midi is not None:
            self.midi.all_notes_off()

    def render(self, start: int, m: int, events: list, loop_pos: float, playing: bool, triggers,
               beat: float = 0.0, bps: float = 0.0) -> None:
        inst = self.instrument
        if inst is None:
            self.buf[:, start:start + m] = 0.0
            return
        inst.sync(loop_pos, playing)
        inst.clock(beat, bps, playing)
        if events:
            midi = self.midi
            for _off, kind, pitch, vel in events:
                if kind == NOTE_ON:
                    triggers.append((self.id, self.role, pitch, vel))
                    if midi is not None:
                        midi.note_on(pitch, vel)
                elif midi is not None:
                    midi.note_off(pitch)
        out = inst.process_block(m, events)
        if inst.trim != 1.0:
            out *= F32(inst.trim)
        if self.dying:
            keep = []
            for d in self.dying:
                out += d[0].render(m) * F32(d[0].trim)
                d[1] -= m
                if d[1] > 0 and not d[0].is_silent():
                    keep.append(d)
                else:
                    _close_later(d[0])
            self.dying = keep
        self.buf[:, start:start + m] = out


_graveyard: collections.deque = collections.deque()


def _close_later(inst: Instrument) -> None:
    """Instrument teardown (FluidSynth free) can be slow: never do it on the audio thread."""
    _graveyard.append(inst)


def reap_instruments() -> None:
    while _graveyard:
        try:
            _graveyard.popleft().close()
        except Exception:  # pragma: no cover
            pass


@dataclass
class _Reg:
    rt: TrackRuntime
    inst: Instrument | None = None
    inst_sig: tuple | None = None
    params_sig: tuple | None = None
    clip: Clip | None = None
    clips: dict = field(default_factory=dict)      # (id(notes), length, swing) -> (notes, compiled clip)
    fx_sig: str | None = None
    mix: tuple | None = None                       # (gain, pan, muted, solo) as last asked for
    midi_ch: int | None = None

    def compiled(self, notes: list, length_bars: int, swing: float) -> Clip:
        """The compiled clip of a note list. Lists are never edited in place, so the same list is
        the same clip: going back to a scene, or moving a fader, reads no notes at all."""
        key = (id(notes), length_bars, round(swing, 4))
        hit = self.clips.pop(key, None)
        if hit is None:
            now = self.clip
            same = now is not None and now.sig == clip_signature(notes, length_bars, swing)
            hit = (notes, now if same else compile_clip(notes, length_bars, swing))
            for old in list(self.clips)[:-11]:
                del self.clips[old]
        self.clips[key] = hit
        return hit[1]


@dataclass
class _PlanEntry:
    rt: TrackRuntime
    inst: Instrument
    clip: Clip
    role: str
    fx: FXConfig | None       # applied at the bar line together with a structural change
    mix: tuple                # (gain, pan, muted, solo)


@dataclass
class Plan:
    bpm: float
    entries: list[_PlanEntry]
    real: bool = True         # something will be heard to change when it lands
    fades: list[Fade] = field(default_factory=list)


@dataclass
class RecordJob:
    """Bar-locked capture window, driven sample-accurately by the render thread."""
    bars: int
    mode: str = "vocal_record"
    track_id: str = ""
    count_in_bars: int = 1
    click_during: bool = False
    align_bars: int = 1           # recording starts on a bar that is a multiple of this: the top of the loop
    phase: str = "armed"          # armed -> count_in -> recording -> captured | cancelled
    count_bar: int = -1           # bar the count-in starts on (known from the first bar line after arming)
    start_bar: int = -1
    start_beat: float = 0.0
    bpm: float = 0.0
    t_start: int = 0              # engine timeline sample where recording starts
    t_end: int = 0
    on_speakers: bool = False     # the microphone heard the loop as well
    done: threading.Event = field(default_factory=threading.Event)


class AudioEngine:
    def __init__(self, offline: bool = False):
        self.sr = SAMPLE_RATE
        self.n = BLOCK_SIZE
        self.offline = offline
        self.transport = Transport(self.sr)
        self.master = MasterBus(self.sr)
        self.master.gain = self.master.gain_target = float(settings.get("master_gain") or 0.9)
        self._active: list[TrackRuntime] = []
        self._dying_tracks: list[TrackRuntime] = []
        self._reg: dict[str, _Reg] = {}
        self._pending: Plan | None = None
        self._plan_lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._commands: collections.deque = collections.deque()
        self._want_playing = False
        self._clip_cache: dict[tuple, np.ndarray] = {}

        self.timeline = 0                                    # samples rendered since start
        self.ledger = BeatLedger(self.sr)
        self._sent = np.zeros(SENT_BLOCKS * self.n, dtype=F32)   # what went to the speakers, for the microphone to ignore
        self.clock = (0, 0.0)                                # timeline and beat that belong together, for other threads
        self.triggers: collections.deque = collections.deque(maxlen=512)
        self.bands = np.zeros(N_BANDS)
        self.master_level = 0.0
        self.cpu = 0.0
        self.cpu_peak = 0.0
        self.underruns = 0
        self.audio_error: str | None = None
        self.output_name: str | None = None
        self.stems: dict[str, list] | None = None            # offline bounce capture

        self.rec: RecordJob | None = None
        self._clicks: list[list] = []
        self._play_from = 0.0                                 # beat the next play starts on
        self._click_hi = click_sound(True, self.sr)
        self._click_lo = click_sound(False, self.sr)
        self._chirp = chirp_sound(self.sr)

        self.metronome = False
        self.tap = None                                       # fn(block, bar line frame or None, playing): what the room hears
        self._fades: list[Fade] = []                          # render thread only
        self._master_fade = 1.0
        self._fades_until = -1                                # timeline sample at which fades let go after a stop
        self._swap_at: int | None = None                      # frame of the bar line inside this block

        self._q: queue.Queue = queue.Queue(maxsize=QUEUE_BLOCKS_LOW if settings.get("low_delay") else QUEUE_BLOCKS)
        self._thread: threading.Thread | None = None
        self._sink: threading.Thread | None = None
        self._stream = None
        self._running = False
        self._primed = False
        self._cb_left: np.ndarray | None = None
        self._cb_timeline = 0
        self._cb_time = time.perf_counter()

        edges = np.geomspace(40.0, 16000.0, N_BANDS + 1)
        bins = np.clip((edges / (self.sr / self.n)).astype(int), 1, self.n // 2)
        self._band_lo = bins[:-1]
        self._band_hi = np.maximum(bins[1:], bins[:-1] + 1)
        self._window = np.hanning(self.n).astype(F32)
        self._block_i = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        try:
            sys.setswitchinterval(0.002)        # let the render thread grab the GIL quickly
        except Exception:  # pragma: no cover
            pass
        self._thread = threading.Thread(target=self._render_loop, name="helium-render", daemon=True)
        self._thread.start()
        if not self.offline:
            self.open_stream()

    def stop(self) -> None:
        self._running = False
        self._close_stream()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        reap_instruments()

    def open_stream(self) -> bool:
        """(Re)open the output device. Falls back to a silent real-time sink so the app
        still runs (visuals, export) on machines without a usable audio device."""
        self._close_stream()
        self.audio_error = None
        try:
            import sounddevice as sd
            dev = settings.get("output_device")
            if isinstance(dev, str) and dev.strip().lower() == "none":
                raise RuntimeError("audio output switched off (AUDIO_OUTPUT_DEVICE=none)")
            if isinstance(dev, str) and dev.strip().lstrip("-").isdigit():
                dev = int(dev)
            self._stream = devices.open_stream(
                sd, "output", dev if dev not in ("", None) else None,
                samplerate=self.sr, blocksize=self.n, channels=2, dtype="float32",
                latency=settings.get("output_latency") or "low", callback=self._callback,
            )
            self._stream.start()
            info = sd.query_devices(self._stream.device, "output")
            self.output_name = str(info.get("name"))
            log.info("audio out: %s (latency %.1f ms)", self.output_name, self._stream.latency * 1000)
            return True
        except Exception as e:
            self.audio_error = str(e)
            self._stream = None
            self.output_name = None
            log.warning("no audio output (%s) - running with a silent sink", e)
            self._sink = threading.Thread(target=self._null_sink, name="helium-null-sink", daemon=True)
            self._sink.start()
            return False

    def _close_stream(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:  # pragma: no cover
                pass

    @property
    def audio_ok(self) -> bool:
        return self._stream is not None

    def output_latency(self) -> float:
        s = self._stream
        try:
            return float(s.latency) if s is not None else 0.0
        except Exception:
            return 0.0

    # ------------------------------------------------------------------ sound card side
    def _callback(self, outdata, frames, time_info, status) -> None:
        filled = 0
        while filled < frames:
            left = self._cb_left
            if left is None:
                try:
                    left, t = self._q.get_nowait()
                except queue.Empty:
                    outdata[filled:] = 0.0
                    if self._primed:
                        self.underruns += 1
                    return
                self._cb_timeline = t
                self._cb_time = time.perf_counter()
                self._primed = True
            k = min(frames - filled, left.shape[0])
            outdata[filled:filled + k] = left[:k]
            filled += k
            self._cb_left = left[k:] if k < left.shape[0] else None

    def _null_sink(self) -> None:
        period = self.n / self.sr
        nxt = time.perf_counter()
        while self._running and self._stream is None:
            try:
                _, t = self._q.get(timeout=0.2)
                self._cb_timeline = t
                # when a sound card would have taken it, however late this thread woke up: a clock
                # that lags and then catches up would misplace the microphone audio of the next seconds
                self._cb_time = nxt
            except queue.Empty:
                continue
            nxt += period
            delay = nxt - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.5:
                nxt = time.perf_counter()

    def device_timeline_now(self) -> float:
        """Timeline sample currently being handed to the sound card (for mic alignment).
        perf_counter, not monotonic: before Python 3.13 the latter ticks in 15 ms steps on Windows."""
        if self.offline:
            return float(self.timeline)
        return self._cb_timeline + (time.perf_counter() - self._cb_time) * self.sr

    def _render_loop(self) -> None:
        while self._running:
            try:
                item = (self._render_block(), self.timeline - self.n)
            except Exception:  # never let the audio thread die
                log.exception("render block failed")
                item = (np.zeros((self.n, 2), dtype=F32), self.timeline)
                self._keep_sent(0.0)
                self.timeline += self.n
                self.clock = (self.timeline, self.transport.beat)
            while self._running:
                try:
                    self._q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def _keep_sent(self, x) -> None:
        a = self.timeline % self._sent.shape[0]
        self._sent[a:a + self.n] = x

    def sent(self, start: float, n: int) -> np.ndarray:
        """The mix that went to the speakers from timeline sample `start` on, in mono. Zeros where that
        is too long ago, or not yet."""
        out, size = np.zeros(max(0, n), dtype=F32), self._sent.shape[0]
        now, start = self.timeline, int(round(start))
        lo, hi = max(start, now - size + self.n, 0), min(start + n, now)
        if hi > lo:
            out[lo - start:hi - start] = self._sent[np.arange(lo, hi) % size]
        return out

    # ------------------------------------------------------------------ control (any thread)
    def command(self, fn) -> None:
        self._commands.append(fn)

    def set_duck(self, on: bool) -> None:
        self.command(lambda: setattr(self.master, "duck_target", 1.0 if on else 0.0))

    def set_master_gain(self, gain: float) -> None:
        g = max(0.0, min(1.5, float(gain)))
        self.command(lambda: setattr(self.master, "gain_target", g))

    def set_low_delay(self, on: bool) -> None:
        """How many finished blocks wait for the sound card: fewer is a shorter delay between a key
        and its note, more is safer on a busy computer."""
        with self._q.mutex:
            self._q.maxsize = QUEUE_BLOCKS_LOW if on else QUEUE_BLOCKS
            self._q.not_full.notify_all()

    def live_note(self, track_id: str, on: bool, pitch: int, vel: int = 100) -> bool:
        """A note played by hand on a track's sound, heard as soon as possible."""
        reg = self._reg.get(track_id)
        if reg is None:
            return False
        rt = reg.rt
        self.command(lambda: rt.live.append((NOTE_ON if on else NOTE_OFF, int(pitch), int(vel))))
        return True

    # ---- fades (they arrive with a plan, see sync)
    def clear_fades(self, track_ids=None) -> None:
        """End fades at once and go back to the plain mix (None = all of them)."""
        ids = None if track_ids is None else set(track_ids)
        with self._plan_lock:
            if self._pending is not None:
                self._pending.fades = [f for f in self._pending.fades if ids is not None and f.track_id not in ids]
        self.command(lambda: self._drop_fades(lambda f: ids is None or f.track_id in ids))

    def _drop_fades(self, which) -> None:
        gone = [f for f in self._fades if which(f)]
        self._fades = [f for f in self._fades if f not in gone]
        ids = {f.track_id for f in gone}
        for rt in self._active:
            if rt.id in ids:
                rt.fade = 1.0
                rt.fx.auto_lp = rt.fx.auto_hp = None

    def _add_fades(self, fades: list[Fade]) -> None:
        """A new fade replaces one of the same sort (level or filter) on the same track."""
        for f in fades:
            level = f.kind in ("in", "out")
            self._fades = [g for g in self._fades if g.track_id != f.track_id or (g.kind in ("in", "out")) != level]
            self._fades.append(f)

    def fades(self) -> list[dict]:
        """Running and waiting fades, for the display."""
        beat = self.transport.beat
        plan = self._pending
        return [{"track": f.track_id, "kind": f.kind, "bars": f.bars, "progress": round(f.progress(beat), 3)}
                for f in list(self._fades) + (list(plan.fades) if plan is not None else [])]

    def _run_fades(self, beat: float) -> float:
        """Move every fade on to `beat` (the end of the block). Returns the level of the whole mix."""
        by_id = {rt.id: rt for rt in self._active}
        master = 1.0
        keep = []
        for f in self._fades:
            if f.b0 < 0:                           # starts on the next bar line
                keep.append(f)
                continue
            rt = by_id.get(f.track_id)
            if rt is None and f.track_id:
                continue                           # the track is gone
            p = f.progress(beat)
            done = p >= 1.0
            if f.kind in ("in", "out"):
                level = (1.0 if done else p * p) if f.kind == "in" else (1.0 - p) ** 2
                if rt is None:
                    master = level
                else:
                    rt.fade = level
            elif rt is not None and f.kind == "build":
                rt.fx.auto_hp = None if done else p
            elif rt is not None:
                pos = {"open": p, "close": 1.0 - p, "sweep": abs(2.0 * p - 1.0)}[f.kind]
                rt.fx.auto_lp = None if done and f.kind != "close" else pos
            if done and f.kind == "out" and rt is not None and rt.muted:
                rt.fade = 1.0                      # the mute has taken over
            elif done and f.kind == "close" and rt is not None and rt.fx.cur["lowpass_hz"] <= FADE_CLOSED_HZ * 1.01:
                rt.fx.auto_lp = None               # so has the track's own filter
            elif not done or f.kind in HELD_FADES:
                keep.append(f)
        self._fades = keep
        return master

    def play_from_bar(self, bar: int) -> None:
        """The next play starts on this bar instead of bar 0 (used to start a take on the count-in bar)."""
        self.command(lambda: setattr(self, "_play_from", max(0.0, float(bar) * BEATS_PER_BAR)))

    def arm_recording(self, job: RecordJob) -> None:
        def _arm():
            old = self.rec
            if old is not None and old.phase in ("armed", "count_in", "recording"):
                old.phase = "cancelled"
                old.done.set()
            self.rec = job                             # picked up on the next bar line
        self.command(_arm)

    def cancel_recording(self) -> None:
        def _cancel():
            job = self.rec
            if job is not None and job.phase in ("armed", "count_in", "recording"):
                job.phase = "cancelled"
                job.done.set()
        self.command(_cancel)

    @property
    def pending(self) -> bool:
        plan = self._pending
        return plan is not None and plan.real and self.transport.playing

    # ------------------------------------------------------------------ state sync (any thread)
    def _load_clip(self, tr: Track, bpm: float) -> np.ndarray | None:
        """Load a track's loop clip, time-stretched to the current tempo and cut to exactly
        one loop length."""
        path = tr.audio_clip_path
        if not path:
            return None
        loop_len = int(round(tr.length_bars * BEATS_PER_BAR * self.sr * 60.0 / bpm))
        key = (path, round(bpm, 3), tr.length_bars)
        hit = self._clip_cache.get(key)
        if hit is not None:
            return hit
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception as e:
            log.warning("could not read clip %s: %s", path, e)
            return None
        clip = np.ascontiguousarray(data.T)
        if clip.shape[0] == 1:
            clip = np.concatenate((clip, clip))
        if sr != self.sr or (tr.clip_bpm and abs(tr.clip_bpm - bpm) > 0.01):
            import pedalboard as pb
            if sr != self.sr:
                clip = _resample(clip, sr, self.sr)
            if tr.clip_bpm and abs(tr.clip_bpm - bpm) > 0.01:
                clip = pb.time_stretch(clip, float(self.sr), stretch_factor=bpm / tr.clip_bpm)
        if clip.shape[1] < loop_len:
            clip = np.concatenate((clip, np.zeros((2, loop_len - clip.shape[1]), dtype=F32)), axis=1)
        clip = np.ascontiguousarray(clip[:, :loop_len], dtype=F32)
        if len(self._clip_cache) > 24:
            self._clip_cache.clear()
        self._clip_cache[key] = clip
        return clip

    def sync(self, song: SongState, immediate: bool = False, mix_on_bar: bool = False,
             fades: list[Fade] | None = None) -> None:
        """Reconcile the engine with a new SongState. Heavy lifting (instrument builds,
        clip loading) happens here on the caller's thread; the audio thread only swaps.
        `immediate` swaps on the next block instead of the next bar (auditioning sounds).
        `mix_on_bar` holds mutes, solos and levels back to the bar line too (scenes, drops);
        otherwise they are heard at once (faders, the M and S buttons). `fades` start on that bar."""
        with self._sync_lock:
            entries: list[_PlanEntry] = []
            commands: list = []                       # run only once the new plan is in place
            real = abs(song.bpm - self.transport.bpm) > 1e-6
            channel = 0
            for tid, tr in song.tracks.items():
                channel += 1
                reg = self._reg.get(tid)
                if reg is None:
                    reg = _Reg(rt=TrackRuntime(tid, tr.role, self.sr))
                    self._reg[tid] = reg
                rt = reg.rt
                p = tr.patch
                is_loop = p.engine == "audio_loop"
                midi_ch = p.midi_channel or (10 if tr.role in ("drums", "percussion") else min(16, channel))
                inst_sig = (p.engine, p.preset, p.sf2_program, p.sf2_bank, p.sf2_file,
                            midi_ch if p.engine == "midi_out" else None,
                            tr.audio_clip_path if is_loop else None,
                            (round(song.bpm, 3), tr.length_bars) if is_loop else None,
                            tr.sample_path if p.engine == "voice_sampler" else None, structural_sig(p))
                if inst_sig != reg.inst_sig or reg.inst is None:
                    clip_audio = self._load_clip(tr, song.bpm) if is_loop else None
                    reg.inst = build_instrument(tr, clip_audio, midi_channel=midi_ch)
                    reg.inst_sig = inst_sig
                    reg.params_sig = None
                params_sig = (p.attack, p.decay, p.sustain, p.release, p.cutoff, p.resonance, p.detune,
                              tuple(sorted(p.params.items())) if p.params else ())
                if params_sig != reg.params_sig:
                    if reg.params_sig is not None:
                        commands.append(lambda inst=reg.inst, patch=p.model_copy(): inst.set_params(patch))
                    reg.params_sig = params_sig
                reg.clip = reg.compiled(tr.notes, tr.length_bars, song.swing)

                structural = rt.instrument is not reg.inst or rt.clip is not reg.clip
                fx_sig = tr.fx.model_dump_json() + f"|{song.bpm}"
                fx_for_plan = None
                if structural or rt.late_fx or (mix_on_bar and fx_sig != reg.fx_sig):
                    rt.late_fx = True
                    fx_for_plan = tr.fx.model_copy()          # lands with the swap, on the bar
                    reg.fx_sig = fx_sig
                elif fx_sig != reg.fx_sig:
                    reg.fx_sig = fx_sig
                    commands.append(lambda rt=rt, fx=tr.fx.model_copy(), bpm=song.bpm: rt.fx.configure(fx, bpm))
                send_ch = midi_ch if (tr.midi_out and p.engine != "midi_out") else None
                if send_ch != reg.midi_ch:
                    reg.midi_ch = send_ch
                    commands.append(lambda rt=rt, midi=MidiSender(send_ch) if send_ch else None: _set_midi(rt, midi))
                mix = (tr.gain, tr.pan, tr.muted, tr.solo)
                if reg.mix is None:
                    rt.set_mix(*mix)                          # brand new: nobody hears it yet
                elif mix != reg.mix:
                    if mix_on_bar:
                        rt.late = True
                    else:                                     # only what changed now: the rest may still wait
                        now = {k: v for k, v, was in zip(_MIX, mix, reg.mix) if v != was}
                        commands.append(lambda rt=rt, now=now: rt.__dict__.update(now))
                reg.mix = mix
                real = real or structural or rt.late or rt.late_fx
                entries.append(_PlanEntry(rt, reg.inst, reg.clip, tr.role, fx_for_plan, mix))
            for tid in [t for t in self._reg if t not in song.tracks]:
                del self._reg[tid]
                real = True
            with self._plan_lock:
                was = self._pending
                # tracks removed by an edit that has not landed yet are gone from _reg already
                gone = was is not None and was.real and {id(rt) for rt in self._active} - {id(e.rt) for e in entries}
                waiting = (was.fades if was is not None else []) + list(fades or [])
                self._pending = Plan(song.bpm, entries, bool(real or gone or waiting), waiting)
            self._commands.extend(commands)
            if immediate:
                self.command(self._apply_now)
            if song.playing != self._want_playing:
                self._want_playing = song.playing
                self.command(self._do_play if song.playing else self._do_stop)
        reap_instruments()

    # ------------------------------------------------------------------ render thread
    def preview(self, track_id: str, notes: list[tuple[float, float, int, int]], bpm: float) -> None:
        """Audition a short phrase [(beat, duration, pitch, velocity)] on a track's sound while
        the transport is stopped."""
        reg = self._reg.get(track_id)
        if reg is None:
            return
        rt = reg.rt
        spb = self.sr * 60.0 / max(40.0, bpm)

        def _go():
            if self.transport.playing:
                return
            if rt.instrument is not None:
                rt.instrument.all_notes_off()
            rt.preview.clear()
            t0 = self.timeline + self.n            # one block later: a pending sound swap lands first
            evs = []
            for b, d, pitch, vel in notes:
                evs.append((t0 + int(b * spb), NOTE_ON, int(pitch), int(vel)))
                evs.append((t0 + int((b + d) * spb), NOTE_OFF, int(pitch), 0))
            evs.sort(key=lambda e: (e[0], e[1]))
            rt.preview.extend(evs)
            rt.audition = (evs[-1][0] - self.timeline + int(1.5 * self.sr)) if evs else 0
        self.command(_go)

    def _do_play(self) -> None:
        tr = self.transport
        if tr.playing:
            return
        for rt in self._active:
            rt.audition = 0
            if rt.preview:
                rt.preview.clear()
                if rt.instrument is not None:
                    rt.instrument.all_notes_off()
        if self._fades_until >= 0:                 # fades of the last run that were still letting go
            self._fades_until = -1
            self._drop_fades(lambda f: f.b0 >= 0)
        self._apply_plan()
        tr.beat = self._play_from
        self._play_from = 0.0
        tr.playing = True
        self._on_bar(int(round(tr.beat / BEATS_PER_BAR)), self.timeline)

    def _apply_now(self) -> None:
        """Apply the plan in the middle of a bar (auditioning a sound)."""
        self._apply_plan()
        tr = self.transport
        self.ledger.write(self.timeline, tr.beat, tr.spb, tr.playing)

    def _do_stop(self) -> None:
        tr = self.transport
        tr.playing = False
        tr.beat = 0.0
        self.ledger.write(self.timeline, 0.0, tr.spb, False)
        self._play_from = 0.0
        for rt in self._active:
            rt.notes_off(hard=True)
        if self._fades:                            # let the tails ring out at the level they had
            self._fades_until = self.timeline + int(2.5 * self.sr)
        job = self.rec
        if job is not None and job.phase in ("armed", "count_in", "recording"):
            job.phase = "cancelled"
            job.done.set()

    def _apply_plan(self) -> None:
        with self._plan_lock:
            plan, self._pending = self._pending, None
        if plan is None:
            return
        seen = set()
        new_active = []
        for e in plan.entries:
            rt = e.rt
            if rt.instrument is not e.inst:
                if rt.instrument is not None:
                    rt.notes_off(hard=True)
                    rt.dying.append([rt.instrument, int(self.sr * 4)])
                rt.instrument = e.inst
                rt.sched.chase = True            # a chord held across this bar line goes on in the new sound
            if rt.clip is not e.clip:
                rt.notes_off()
                rt.clip = e.clip
                rt.sched.chase = True
            if e.fx is not None:
                rt.fx.configure(e.fx, plan.bpm)
            rt.set_mix(*e.mix)
            rt.late = rt.late_fx = False
            rt.role = e.role
            rt.fade_left = -1
            seen.add(id(rt))
            new_active.append(rt)
        for rt in self._active:
            if id(rt) not in seen:
                rt.notes_off(hard=True)
                rt.fade_left = int(self.sr * 2.5)
                self._dying_tracks.append(rt)
        self._active = new_active
        self.transport.bpm = plan.bpm
        self._add_fades(plan.fades)

    def _on_bar(self, bar: int, t_sample: int) -> None:
        """Called exactly on each bar line (and at play start) with its timeline sample."""
        if self._pending is not None:
            self._apply_plan()
        self.ledger.write(t_sample, bar * float(BEATS_PER_BAR), self.transport.spb, True)
        for f in self._fades:
            if f.b0 < 0:
                f.b0 = bar * float(BEATS_PER_BAR)
        job = self.rec
        if job is None:
            return
        if job.phase == "armed":
            # wait for the bar from which the count-in leads straight into the top of the loop
            wait = (-(bar + job.count_in_bars)) % max(1, int(job.align_bars))
            job.count_bar = bar + wait
            if wait == 0:
                job.phase = "count_in"
        if job.phase == "count_in" and bar >= job.count_bar + job.count_in_bars:
            job.phase = "recording"
            job.start_bar = bar
            job.start_beat = bar * float(BEATS_PER_BAR)
            job.bpm = self.transport.bpm
            job.t_start = t_sample
        elif job.phase == "recording" and bar >= job.start_bar + job.bars:
            job.t_end = t_sample
            job.phase = "captured"
            job.done.set()

    def _render_tracks(self, start: int, m: int, b0: float, b1: float, playing: bool) -> None:
        spb = self.transport.spb
        bps = self.transport.bps
        trig = self.triggers
        for rt in self._active:
            by_hand = []
            while rt.live:
                by_hand.append((0, *rt.live.popleft()))
            if playing:
                clip = rt.clip
                ev = rt.sched.events(clip, b0, b1, spb, m)
                if by_hand:
                    ev = by_hand + ev
                loop = clip.loop_beats if clip is not None else 16.0
                rt.render(start, m, ev, (b0 % loop) * spb, True, trig, b0, bps)
            else:
                ev = by_hand + (rt.preview_events(self.timeline + start, m) if rt.preview else [])
                if rt.audition > 0:
                    rt.audition -= m
                rt.render(start, m, ev, 0.0, False, trig, 0.0, bps)
        for rt in self._dying_tracks:
            rt.render(start, m, (), 0.0, False, trig)
        job = self.rec
        phase = job.phase if job is not None else ""
        count = phase == "count_in" or (phase == "recording" and job.click_during)
        if playing and (count or self.metronome):
            k = math.ceil(b0 - 1e-9)
            while k < b1:
                off = start + int((k - b0) * spb)
                accent = k % BEATS_PER_BAR == 0
                snd = self._chirp if count and job.mode == "calibrate" and phase == "recording" else \
                    self._click_hi if accent else self._click_lo
                self._clicks.append([snd, 0, min(self.n - 1, max(0, off)), 1.0 if phase == "count_in" else 0.45])
                k += 1

    def _render_block(self) -> np.ndarray:
        t0 = time.perf_counter()
        n = self.n
        cmds = self._commands
        while cmds:
            try:
                fn = cmds.popleft()
            except IndexError:
                break
            try:
                fn()
            except Exception:
                log.exception("engine command failed")

        tr = self.transport
        beat0 = tr.beat
        self._swap_at = None
        if self._fades_until >= 0 and self.timeline >= self._fades_until:
            self._fades_until = -1
            self._drop_fades(lambda f: f.b0 >= 0)
        if not tr.playing:
            if self._pending is not None:
                self._apply_plan()
            self._render_tracks(0, n, 0.0, 0.0, False)
        else:
            b0 = tr.beat
            b1 = b0 + n * tr.bps
            nb = tr.next_bar_beat()
            if nb <= b1:
                f = max(0, min(n, int(math.ceil((nb - b0) * tr.spb - 1e-6))))
                if f > 0:
                    self._render_tracks(0, f, b0, nb, True)
                tr.beat = nb
                self._swap_at = f
                self._on_bar(int(round(nb / BEATS_PER_BAR)), self.timeline + f)
                b1 = nb + (n - f) * tr.bps
                if n - f > 0:
                    self._render_tracks(f, n - f, nb, b1, True)
                tr.beat = b1
            else:
                self._render_tracks(0, n, b0, b1, True)
                tr.beat = b1

        playing = tr.playing
        bps = tr.bps
        if self._fades:                            # after a stop they hold still while the tails ring out
            level = self._run_fades(tr.beat) if playing else self._master_fade
        else:
            level = 1.0
        mix = np.zeros((2, n), dtype=F32)
        any_solo = any(rt.solo for rt in self._active)
        stems = self.stems
        for rt in self._active:
            x = rt.fx.process(rt.buf, beat0, bps, playing)
            gl, gr = rt.target_gains(any_solo)
            x = self._fader(rt, x, gl, gr, n, self._swap_at)
            if x is None:
                rt.level *= 0.85
            else:
                pk = float(np.max(np.abs(x)))
                rt.level = pk if pk > rt.level else rt.level * 0.88
                mix += x
            if stems is not None:
                stems.setdefault(rt.id, []).append(np.zeros((2, n), dtype=F32) if x is None else x.copy())
        if self._dying_tracks:
            keep = []
            for rt in self._dying_tracks:
                x = rt.fx.process(rt.buf, beat0, bps, False)
                total = int(self.sr * 2.5)
                g0 = max(0.0, rt.fade_left / total)
                rt.fade_left = max(0, rt.fade_left - n)
                g1 = rt.fade_left / total
                a = rt.gain ** 1.6
                l, r = pan_gains(rt.pan)
                ramp = np.linspace(g0, g1, n, dtype=F32) * F32(a)
                mix[0] += x[0] * ramp * F32(l)
                mix[1] += x[1] * ramp * F32(r)
                if rt.fade_left > 0:
                    keep.append(rt)
                else:
                    if rt.instrument is not None:
                        _close_later(rt.instrument)
                    for d in rt.dying:
                        _close_later(d[0])
            self._dying_tracks = keep

        out = self.master.bus(mix)
        if level != 1.0 or self._master_fade != 1.0:
            out = out * np.linspace(self._master_fade, level, n, dtype=F32)
            self._master_fade = level
        if self.tap is not None:                   # before the talk-over duck and the clicks
            try:
                self.tap(out, self._swap_at, playing)
            except Exception:  # pragma: no cover
                log.exception("performance tap failed")
                self.tap = None
        out = self.master.talk(out)

        if self._clicks:
            keep = []
            for c in self._clicks:
                snd, pos, off, gain = c
                m = min(n - off, snd.shape[1] - pos)
                if m > 0:
                    out[:, off:off + m] += snd[:, pos:pos + m] * F32(gain)
                c[1] = pos + m
                c[2] = 0
                if c[1] < snd.shape[1]:
                    keep.append(c)
            self._clicks = keep
            np.clip(out, -1.0, 1.0, out=out)

        self._block_i += 1
        pk = float(np.max(np.abs(out)))
        self.master_level = pk if pk > self.master_level else self.master_level * 0.9
        if self._block_i & 1:
            spec = np.abs(np.fft.rfft((out[0] + out[1]) * self._window))
            b = np.array([spec[lo:hi].max() for lo, hi in zip(self._band_lo, self._band_hi)])
            b = np.clip((20.0 * np.log10(b / (n * 0.25) + 1e-7) + 66.0) / 60.0, 0.0, 1.0)
            self.bands = np.maximum(b, self.bands * 0.82)

        self._keep_sent((out[0] + out[1]) * F32(0.5))
        self.timeline += n
        self.clock = (self.timeline, tr.beat)      # the beat alone moves on early in a block
        load = (time.perf_counter() - t0) / (n / self.sr)
        self.cpu += (load - self.cpu) * 0.05
        if load > self.cpu_peak:
            self.cpu_peak = load
        return np.ascontiguousarray(out.T)

    @staticmethod
    def _fader(rt: TrackRuntime, x: np.ndarray, gl: float, gr: float, n: int, at: int | None = None):
        """Apply the track fader/pan with a one-block (~11 ms) ramp. None if silent. With a bar line
        in the block (`at`) the change starts there, and a track that comes in is up within a
        millisecond: its first kick keeps its attack."""
        if gl == rt.gl and gr == rt.gr:
            if gl == 0.0 and gr == 0.0:
                return None
            y = np.empty_like(x)
            np.multiply(x[0], F32(gl), out=y[0])
            np.multiply(x[1], F32(gr), out=y[1])
            return y
        y = np.empty_like(x)
        if at is not None and at < n:
            comes_in = rt.gl == 0.0 and rt.gr == 0.0
            k = min(n - at, CUT_IN if comes_in else CUT_OUT if gl == 0.0 and gr == 0.0 else n)
            up = np.ones(n, dtype=F32)
            up[:at] = 0.0
            up[at:at + k] = np.linspace(0.0, 1.0, k + 1, dtype=F32)[1:]
            np.multiply(x[0], F32(rt.gl) + F32(gl - rt.gl) * up, out=y[0])
            np.multiply(x[1], F32(rt.gr) + F32(gr - rt.gr) * up, out=y[1])
        else:
            np.multiply(x[0], np.linspace(rt.gl, gl, n, dtype=F32), out=y[0])
            np.multiply(x[1], np.linspace(rt.gr, gr, n, dtype=F32), out=y[1])
        rt.gl, rt.gr = gl, gr
        return y

    # ------------------------------------------------------------------ telemetry / offline
    def drain_triggers(self) -> list[tuple]:
        out = []
        t = self.triggers
        while t:
            try:
                out.append(t.popleft())
            except IndexError:
                break
        return out

    def levels(self) -> dict[str, float]:
        return {rt.id: min(1.0, rt.level) for rt in self._active}

    def render_offline(self, blocks: int) -> np.ndarray:
        """Render `blocks` blocks synchronously (offline engines only) -> (2, N)."""
        assert self.offline and not self._running
        out = [self._render_block() for _ in range(blocks)]
        return np.concatenate(out, axis=0).T if out else np.zeros((2, 0), dtype=F32)


_MIX = ("gain", "pan", "muted", "solo")


def _set_midi(rt: TrackRuntime, midi: MidiSender | None) -> None:
    if rt.midi is not None:
        rt.midi.all_notes_off()
    rt.midi = midi


def _resample(clip: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from scipy.signal import resample_poly
    g = math.gcd(int(sr_in), int(sr_out))
    return resample_poly(clip, sr_out // g, sr_in // g, axis=1).astype(F32)
