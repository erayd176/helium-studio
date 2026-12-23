"""Check of everything that happens to a voice: from the microphone to the loop you hear.

    python -m backend.test_voice                 every group, side by side
    python -m backend.test_voice timing notes    only these

No sound card, no microphone, no model and no recordings: a synthetic singer (glottal pulses through
formants, with consonants, vibrato and scoops) performs over the running loop, arrives in the
microphone late like a real one, and is measured again in what the engine plays."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__" and "--here" not in sys.argv:          # before anything reads the settings
    os.environ.setdefault("HELIUM_DATA_DIR", tempfile.gettempdir())

import numpy as np

from backend.test_live import FAILS, Rig, check

sys.setswitchinterval(0.002)                                     # like the engine does when it has a sound card
ROOT = Path(__file__).resolve().parent.parent
SR = 44100
VOWELS = {"a": (730, 1090, 2440, 3400), "i": (270, 2290, 3010, 3700), "o": (570, 840, 2410, 3300),
          "e": (530, 1840, 2480, 3500), "u": (300, 870, 2240, 3300)}


# ------------------------------------------------------------------------------ the singer
def vowel(midi, dur: float, v: str = "a", vib: float = 0.0, gain: float = 0.3, scoop: float = 0.0, rise: float = 0.018) -> np.ndarray:
    from scipy import signal
    n = int(dur * SR)
    t = np.arange(n) / SR
    m = np.broadcast_to(np.asarray(midi, float), (n,)) + vib * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
    f = 440.0 * 2 ** ((m - scoop * np.exp(-t / 0.03) - 69) / 12)
    ph = np.cumsum(f) / SR
    x = sum(np.where(h * f < SR / 2.3, np.cos(2 * np.pi * h * ph), 0.0) / h for h in range(1, int(SR / 2.3 / f.min()) + 1))
    for fc, bw in zip(VOWELS[v], (80, 100, 130, 180)):
        r = np.exp(-np.pi * bw / SR)
        c = [1.0, -2 * r * np.cos(2 * np.pi * fc / SR), r * r]
        x = signal.lfilter([sum(c)], c, x)
    x *= gain / (np.abs(x).max() + 1e-9)
    a = max(2, int(rise * SR))
    x[:a] *= np.linspace(0, 1, a)
    x[-a:] *= np.linspace(1, 0, a)
    return x


def ess(dur: float, gain: float = 0.06, seed: int = 0) -> np.ndarray:
    from scipy import signal
    n = int(dur * SR)
    x = signal.sosfilt(signal.butter(4, [4500, 9500], "bandpass", fs=SR, output="sos"), np.random.default_rng(seed).standard_normal(n))
    a = int(0.01 * SR)
    x *= gain / np.abs(x).max()
    x[:a] *= np.linspace(0, 1, a)
    x[-a:] *= np.linspace(1, 0, a)
    return x


def put(y: np.ndarray, x: np.ndarray, at_s: float) -> None:
    a = int(round(at_s * SR))
    x = x[max(0, -a):]
    a = max(0, a)
    k = min(x.size, y.size - a)
    if k > 0:
        y[a:a + k] += x[:k]


def talk(seconds: float, seed: int, base: float = 47.0) -> np.ndarray:
    """Speech-like: short syllables whose pitch never rests, with consonants in between."""
    r = np.random.default_rng(seed)
    y = np.zeros(int((seconds + 0.6) * SR))
    t = 0.25
    while t < seconds:
        d = float(r.uniform(0.09, 0.21))
        n = int(d * SR)
        glide = np.linspace(0, float(r.uniform(-4.5, -1.8)) * (1 if r.random() < 0.7 else -1), n)
        put(y, vowel(base + r.uniform(-2.5, 3.5) - 1.2 * t / seconds + glide, d, str(r.choice(list("aeiou"))), gain=float(r.uniform(0.14, 0.3))), t)
        t += d
        c = float(r.uniform(0.04, 0.11))
        if r.random() < 0.6:
            put(y, ess(c, 0.05, int(r.integers(1e6))), t)
        t += c + (float(r.uniform(0.1, 0.25)) if r.random() < 0.2 else 0.0)
    return y


def beats(y: np.ndarray, line: list, bpm: float, at_beat: float, singer=vowel) -> list[tuple[float, float]]:
    """Perform [(beat, beats, midi, vowel, consonant s)] into y, whose first sample is `at_beat`.
    -> (second, midi) of every vowel"""
    out = []
    for b, d, m, v, c in line:
        s = (b - at_beat) * 60.0 / bpm
        if c:
            put(y, ess(c, seed=int(b * 100) % 9973), s - c)
        put(y, singer(m, d * 60.0 / bpm * 0.88, v, vib=0.2, scoop=0.6), s)
        out.append((s, m))
    return out


class Stage(Rig):
    """A rig with somebody in front of the microphone, who hears the loop and is heard `late_ms` later."""

    def __init__(self, late_ms: float = 0.0, tell: bool = True):
        super().__init__()
        self.late = int(round(late_ms * SR / 1000.0))
        if tell:
            self.st.set_setting("latency_ms", late_ms)
        self.air = np.zeros(SR * 90, dtype=np.float32)       # what is performed, by timeline sample
        self.speakers = 0.0                                  # how much of the loop the microphone hears
        self.box: np.ndarray | None = None
        self.rng = np.random.default_rng(5)
        self.room = 10 ** (-72 / 20)
        self.stall = 0                                       # blocks the browser is behind right now
        self._held: list[np.ndarray] = []

    def blocks(self, n: int):
        out = []
        for _ in range(n):
            t0 = self.eng.timeline
            out.append(super().blocks(1))
            if self.speakers:
                x = out[-1].mean(axis=0) * self.speakers
                if self.box is not None:                     # what a small speaker and a room make of it
                    from scipy import signal
                    x = signal.fftconvolve(np.tanh(0.5 * x / self.speakers) * 2.0 * self.speakers, self.box)
                put(self.air, x, t0 / SR)
            idx = np.arange(t0, self.eng.timeline) - self.late
            x = np.where(idx >= 0, self.air[np.clip(idx, 0, self.air.size - 1)], 0.0)
            self._held.append((x + self.rng.standard_normal(x.size) * self.room).astype(np.float32))
            if self.stall > 0:
                self.stall -= 1
                continue
            for x in self._held:
                self.st.mic.feed_browser(x.tobytes())
            self._held.clear()
        return np.concatenate(out, axis=1)

    def sing(self, line: list, start: float, end: float, extra=None) -> list[float]:
        """Hold the talk button from beat `start` to `end` and perform. -> the timeline sample of every vowel."""
        self.to_beat(start - 1.0)
        t0, b0 = self.eng.timeline, self.eng.transport.beat
        spb = self.eng.transport.spb
        y = np.zeros(int((end - start + 6) * spb))
        rows = beats(y, line, self.song.bpm, b0)
        if extra is not None:
            put(y, extra, (start - b0) * spb / SR)
        put(self.air, y, t0 / SR)
        self.to_beat(start)
        assert self.st.ptt_start()
        self.to_beat(end)
        self.st.pool, pool = Now(), self.st.pool             # listen right here, after the last sound has arrived
        hold = {}
        self.st._voice_turn, real = (lambda p: hold.update(p=p)), self.st._voice_turn
        self.st.ptt_stop()
        self.blocks(30 + self.late // self.n)
        self.st._voice_turn = real
        self.st._voice_turn(hold["p"])
        self.st.pool = pool
        return [t0 + s * SR for s, _ in rows]

    def settled(self, tid: str, bars: int = 40) -> bool:
        """Render until the sung loop on `tid` is baked and in."""
        for _ in range(bars * 16):
            t = self.song.tracks.get(tid)
            if t is not None and t.audio_clip_path == str(self.st.voice_path(t, self.song)):
                self.to_beat((self.eng.transport.beat // 4 + 1) * 4 + 0.01)
                return True
            self.blocks(4)
            time.sleep(0.01)
        return False

    def one_loop(self, tid: str, bars: int) -> np.ndarray:
        """What the engine plays of one track alone, from the top of its loop."""
        for t in list(self.song.tracks):
            self.st.set_mix(t, solo=t == tid)
        top = (self.eng.transport.beat // (bars * 4) + 2) * bars * 4
        self.to_beat(top)
        over = (self.eng.transport.beat - top) * self.eng.transport.spb
        x = self.to_beat(top + bars * 4 + 1)
        self.over = over                                     # samples by which the recording starts late
        return x


class Now:
    """A worker pool that does it at once."""
    def submit(self, fn, *a, **k):
        fn(*a, **k)


def envelope(x: np.ndarray, hop: int = 44) -> np.ndarray:
    from scipy import signal
    x = x if x.ndim == 1 else x.mean(axis=0)
    y = np.abs(signal.sosfiltfilt(signal.butter(2, [150, 2800], "bandpass", fs=SR, output="sos"), x))
    return signal.sosfiltfilt(signal.butter(2, 60.0, "lowpass", fs=SR, output="sos"), y)[::hop]


def onset_near(env: np.ndarray, s: float, hop: int = 44) -> float | None:
    """The moment a vowel is half as loud as it gets, near second `s`."""
    i = int(s * SR / hop)
    a, b = max(0, i - 70), min(env.size, i + 130)
    if b - a < 20:
        return None
    w = env[a:b]
    top = w[min(len(w) - 1, i - a):].max() if i - a < len(w) else w.max()
    k = max(0, i - a - 45)
    peak = k + int(np.argmax(w[k:] >= 0.95 * top))
    hits = np.flatnonzero((w[k + 1:peak + 1] >= 0.5 * top) & (w[k:peak] < 0.5 * top))
    return (a + k + 1 + hits[-1]) * hop / SR if hits.size else None


def cents(y: np.ndarray, want: float, a: float, b: float) -> float:
    from backend.audio.voice.analysis import FRAME_S, track
    p = track(y, SR).midi[int(a / FRAME_S):int(b / FRAME_S)]
    return float(np.nanmedian(p) - want) * 100.0 if np.isfinite(p).sum() > 8 else float("nan")


# ------------------------------------------------------------------------------ 1. the anchor
def anchor() -> None:
    """The first sample of a recording is known to the sample, whatever the browser does meanwhile."""
    for late, stalls in ((0.0, False), (87.0, False), (180.0, True)):
        r = Stage(late)
        r.band()
        r.to_beat(3)
        mic = r.st.mic
        if stalls:                                           # the page hangs while the button goes down
            r.stall = 25
        cap = mic.begin_capture()
        clicks = [r.eng.timeline + int(k * 0.37 * SR) + 5000 + k * 13 for k in range(6)]
        want = [r.eng.transport.beat + (c - r.eng.timeline) / r.eng.transport.spb for c in clicks]
        for c in clicks:
            r.air[c] = 0.9
        for k in range(230):
            if stalls and k % 60 == 59:
                r.stall = 18
            r.blocks(1)
        done = mic.end_capture(cap.seq)
        audio = mic.read(done.first, mic.written - done.first)
        start = done.first + done.offset - r.st.latency_ms() * SR / 1000.0
        got = [r.eng.ledger.beat_at(start + i) for i in np.flatnonzero(np.abs(audio) > 0.5)]
        off = max(abs(a - b) for a, b in zip(got, want)) * r.eng.transport.spb if len(got) == 6 else 9e9
        check(off <= 1.0, f"six clicks are placed to the sample ({late:.0f} ms late{', page hangs' if stalls else ''})", f"{off:.2f} samples off")
        check(done.stamped, "and the recording was stamped with its own audio")
    a = mic.begin_capture()
    b = mic.begin_capture()
    check(mic.end_capture(a.seq) is None and mic.end_capture(b.seq) is b, "an old recording cannot end a new one")
    a = mic.begin_capture()
    first = a.offset
    r.stall = 10
    r.blocks(9)
    check(not a.stamped and a.offset == first, "before its first audio a recording uses the alignment known so far")

    # the clock across a tempo change and a stop
    r.tool("set_session", bpm=90)
    b0 = r.eng.transport.beat
    r.to_beat((b0 // 4 + 1) * 4 + 1.5)
    r.blocks(1)
    err = abs(r.eng.ledger.beat_at(r.eng.timeline) - r.eng.transport.beat)
    check(err < 1e-6, "the ledger follows a tempo change", f"{err:.1e} beats")
    r.tool("set_session", playing=False)
    r.blocks(4)
    check(r.eng.ledger.beat_at(r.eng.timeline) is None and r.eng.ledger.beat_at(r.eng.timeline - 10 * r.n) is not None,
          "a stopped loop has no beat, the time before it still has")

    # measuring the delay with chirps
    from backend.audio import vocal_recorder
    from backend.audio.fx_rack import chirp_sound
    chirp = chirp_sound(SR)[0]
    rng = np.random.default_rng(1)
    for delay, noise, music in ((1234, 0.002, 0.0), (7001, 0.01, 0.05), (410, 0.02, 0.1)):
        y = rng.standard_normal(SR * 5) * noise + music * np.sin(2 * np.pi * 110 * np.arange(SR * 5) / SR)
        for k in range(8):
            for echo, g in ((0, 0.12), (300, 0.05), (900, 0.03)):
                put(y, chirp * g, (k * 22050 + delay + echo) / SR)
        d = vocal_recorder.chirp_delay(y, chirp, 8, 22050.0, SR)
        check(d is not None and abs(d * SR - delay) <= 1, f"a delay of {delay} samples is measured in noise, echo and music",
              "not found" if d is None else f"{d * SR:.0f}")
    y = np.zeros(SR * 5)
    for k in range(8):
        put(y, ess(0.03, 0.4, k), (k * 22050 + 3000 + rng.integers(-500, 500)) / SR)
    check(vocal_recorder.chirp_delay(y, chirp, 8, 22050.0, SR) is None, "clapping is not mistaken for chirps")
    s = r.st
    s.mic.round_trip_ms = lambda: 143.4
    from backend.config import settings
    settings.set("latencies", {})                            # nobody has set or measured anything
    settings.set("latency_ms", 60.0)
    settings.set("calibrated_for", None)
    s.mic.round_trip_ms, says = lambda: None, s.mic.round_trip_ms
    check(s.latency_ms() == 60, "a new installation starts at 60 ms when the devices say nothing")
    s.mic.round_trip_ms = says
    s.mic.browser_device = "Desk microphone"
    first = s.latency_ms()
    s.set_setting("latency_ms", 61)
    s.mic.browser_device = "Headset"
    guess = s.latency_ms()
    s.set_setting("latency_ms", 150)
    own = s.latency_ms()
    s.mic.browser_device = "Desk microphone"
    check([first, guess, own, s.latency_ms()] == [143, 143, 150, 61], "every pair of devices has its own delay, new ones start with an estimate",
          str([first, guess, own, s.latency_ms()]))
    s.mic.browser_device = ""
    s.set_setting("latency_ms", 80)                          # by hand, before the microphone is open
    s.mic.browser_device = "Webcam"
    check(s.latency_ms() == 80, "one set before the microphone was named counts for it")


# ------------------------------------------------------------------------------ 2. sung live
def timing() -> None:
    """What is sung over the loop comes out of the engine where it was sung."""
    from backend.audio import vocal_recorder
    song = [(0.0, 0.9, 57.2, "a", 0.0), (1.0, 0.9, 60.1, "e", 0.09), (2.5, 0.45, 64.2, "i", 0.0), (3.0, 0.9, 62.1, "o", 0.06),
            (4.75, 0.7, 59.8, "a", 0.0), (6.0, 1.6, 57.1, "o", 0.10)]
    cases = [("from beat one", 8.0, song, 0.0),
             ("ending past the loop", 8.0 + 11.0, song, 143.0),
             ("with a pickup", 8.0, [(-0.5, 0.45, 55.1, "e", 0.05)] + song, 60.0)]
    for name, at, line, late in cases:
        r = Stage(late)
        r.band()
        r.tool("generate_groove_track", track_id="pad", style_pattern="sustained_pad", length_bars=4)
        there = [(b + at, *rest) for b, *rest in line]
        when = r.sing(there, at - 2.0, at + 9.5)
        kind = r.st.desk.now.voice.kind
        res = r.tool("keep_sung_vocal", harmony="none", track_id="vocal_1")
        check(res["ok"] and kind == "sung", f"{name}: kept as a vocal", res["result"][:110])
        t = r.song.tracks["vocal_1"]
        check(t.length_bars == 4 and t.take.live, f"{name}: as long as the loop, placed where it was sung", f"beat {t.take.pieces[0].beat:.2f}")
        check(r.settled("vocal_1"), f"{name}: baked and in")
        x = r.one_loop("vocal_1", 4)
        spb = r.eng.transport.spb
        ref = envelope(r.air[: int(when[-1]) + 3 * SR])

        def late(y: np.ndarray) -> list[float]:
            env, out = envelope(y), []
            for (b, *_), w in zip(there, when):
                here, sung = onset_near(env, (b % 16.0) * spb / SR), onset_near(ref, w / SR)
                out.append(9.0 if here is None or sung is None else (here - (b % 16.0) * spb / SR) - (sung - w / SR))
            return out

        ms = lambda off: " ".join(f"{o * 1000:+.0f}" for o in off) + " ms"
        off = late(vocal_recorder.load_mono(t.raw_clip_path)[0])
        check(max(map(abs, off)) <= 0.0025, f"{name}: cut and laid where it was sung", ms(off))
        off = late(np.concatenate((np.zeros((2, int(r.over))), x), axis=1))        # compressors lift every attack, which reads as early
        check(max(map(abs, off)) <= 0.012, f"{name}: every vowel comes out of the engine within 12 ms of it", ms(off))

    # asked for a place: the vowel is on the beat, the consonant before it
    r.st.desk.now.words = "put it on bar two"
    res = r.tool("keep_sung_vocal", harmony="none", track_id="vocal_1", trim_start_s=1.05, start_beat=4)
    t = r.song.tracks["vocal_1"]
    check(res["ok"] and not t.take.live and 3.75 <= t.take.pieces[0].beat <= 4.0, "asked for bar two: it starts just before it", res["result"][:80])
    r.st.desk.now.words = "keep that vocal"
    r.tool("keep_sung_vocal", harmony="none", track_id="vocal_1", start_beat=4)
    check(r.song.tracks["vocal_1"].take.live, "a place nobody asked for is ignored")


# ------------------------------------------------------------------------------ 3. notes
def notes() -> None:
    """Hummed lines land on the beats they were hummed on, with the delay taken off exactly once."""
    line = [(0.0, 0.9, 57.1, "o", 0.0), (1.0, 0.45, 60.2, "o", 0.0), (1.5, 0.45, 59.9, "a", 0.0), (2.0, 0.9, 64.1, "o", 0.0),
            (3.5, 0.45, 62.1, "a", 0.0), (4.0, 1.7, 60.1, "o", 0.0), (6.0, 0.9, 59.2, "a", 0.0), (7.0, 0.9, 57.0, "o", 0.0)]
    want = [(b, round(m)) for b, _, m, *_ in line]
    for late in (0.0, 95.0, 210.0):
        r = Stage(late)
        r.band()
        r.sing([(b + 12.0, *x) for b, *x in line], 11.0, 20.5)
        t = r.song.tracks.get("hum_1")                       # without a key a hummed line becomes notes by itself
        got = [(n.beat, n.pitch) for n in t.notes] if t else []
        shift = round((got[0][1] - want[0][1]) / 12) * 12 if got else 0
        at = [((b + 12.0) % 8.0, m + shift) for b, m in want]
        check(sorted(at) == got, f"{late:.0f} ms late: eight notes on their beats", str(got))
        pk = json.dumps(__import__("backend.audio.voice.take", fromlist=["packet"]).packet(r.st.desk.now))
        first = json.loads(pk)["detected_notes_on_loop"].split()[-8:]
        beat = min(abs(float(x.split(":")[0]) - 12.0) for x in first)
        check(beat < 0.05, "and the model is told the same beats", " ".join(first[:3]))
    label = [m for m in r.msgs if m.get("type") == "ai_action"][-1]
    check(label["status"] == "done" and label["tool_calls"][0]["name"] == "voice_to_notes", "without a key it says what it did", label["reply"])
    n = len(r.song.tracks)
    r.st.undo(quiet=True)
    check(len(r.song.tracks) == n - 1, "and one undo takes it back")
    r.st.redo(quiet=True)
    free = r.tool("reread_hum", track_id="hum_1", strength=0.0)
    off = [abs(n.beat - round(n.beat * 2) / 2) * 0.5 for n in r.song.tracks["hum_1"].notes]
    check(free["ok"] and max(off) < 0.02, "read again without a grid: as performed", f"at most {max(off) * 1000:.0f} ms from the beat")
    tri = r.tool("reread_hum", track_id="hum_1", quantize_grid=1 / 3, strength=1.0)
    check(tri["ok"] and all(abs(n.beat * 3 - round(n.beat * 3)) < 0.01 for n in r.song.tracks["hum_1"].notes), "and in triplets")

    r = Stage(40.0)
    r.band()
    r.sing([(11.5, 0.45, 55.1, "o", 0.0)] + [(b + 12.0, *x) for b, *x in line], 10.0, 20.5)
    got = [(n.beat, n.pitch % 12) for n in r.song.tracks["hum_1"].notes]
    bars = r.song.tracks["hum_1"].length_bars
    check(bars == 2 and ((12 - 0.5) % 8.0, 7) in got and len(got) == 9, "a pickup wraps round to the end of the loop", f"{bars} bars, {got}")

    # the speakers in the microphone
    from backend.audio.voice import analysis
    r = Stage(30.0)
    r.tool("set_session", bpm=100, key="A", mode="minor", playing=True, swing=0.0, progression=[{"chord": "Am"}])
    r.tool("compose_midi_notes", track_id="lead", pattern="0:E5:1 2:C5:1 4:A4:1 6:E5:1", length_bars=2)
    r.speakers = 0.35
    r.sing([(9.0, 0.9, 50.1, "a", 0.0), (11.0, 0.9, 52.1, "o", 0.0), (13.0, 0.9, 53.0, "a", 0.0)], 8.0, 16.5)
    v = r.st.desk.now.voice
    pcs = [round(x.midi) for x in v.notes]
    check(pcs == [50, 52, 53], "notes of the loop from the speakers are not the singer's", f"kept {pcs}")
    t = r.st.desk.now
    from backend.audio.voice.take import loop_sounds
    at = loop_sounds([r.song.tracks["lead"]])
    v = analysis.analyse(t.audio, SR, lambda s: at(t.beat_of(s)))
    pcs = [round(x.midi) for x in v.notes]
    check(pcs == [50, 52, 53] and v.bleed >= 2, "nor when nobody knows what was played", f"kept {pcs}, dropped {v.bleed}")
    r.speakers = 0.0
    r.sing([(b, *x) for b, *x in ((25.0, 0.9, 64.0, "a", 0.0), (27.0, 0.9, 60.1, "o", 0.0), (29.0, 0.9, 57.0, "a", 0.0))], 24.0, 32.5)
    v = r.st.desk.now.voice
    plain = analysis.analyse(r.st.desk.now.audio, SR)
    same = [(x.start, x.midi) for x in v.notes] == [(x.start, x.midi) for x in plain.notes] and np.array_equal(v.pitch.midi, plain.pitch.midi, equal_nan=True)
    check(v.bleed == 0 and same and len(v.notes) == 3, "on headphones nothing is touched, even singing the same notes as the loop")


# ------------------------------------------------------------------------------ singing, talking, nothing
def laptop() -> np.ndarray:
    """What two small speakers and a room do to a click."""
    from scipy import signal
    rng = np.random.default_rng(11)
    n = int(0.3 * SR)
    ir = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.045 * SR)) * 0.10
    ir[0] = 1.0
    return signal.sosfilt(signal.butter(2, [170, 9000], "bandpass", fs=SR, output="sos"), ir)


def speakers() -> None:
    """Humming in front of a laptop that plays the loop, and humming the way people do."""
    from backend.audio import hum_to_midi
    from backend.audio.voice import analysis
    line = [(0.0, 0.9, 57.1, "o", 0.0), (1.0, 0.45, 60.2, "o", 0.0), (1.5, 0.45, 59.9, "a", 0.0), (2.0, 0.9, 64.1, "o", 0.0),
            (3.5, 0.45, 62.1, "a", 0.0), (4.0, 1.7, 60.1, "o", 0.0), (6.0, 0.9, 59.2, "a", 0.0)]
    want = [(b, round(m) % 12) for b, _, m, *_ in line]
    for db_ in (-12, 0):
        r = Stage(90.0)
        r.band()
        r.box = laptop()
        r.speakers = 1.0
        r.to_beat(4.0)
        loop = analysis.db(np.sqrt(np.mean(r.air[SR:2 * SR] ** 2)))
        r.speakers = float(10 ** ((-23.0 + db_ - loop) / 20))                 # the voice is at about -23 dB
        r.sing([(b + 12.0, *x) for b, *x in line], 11.0, 20.5)
        t = r.song.tracks.get("hum_1")
        got = sorted((n.beat, n.pitch % 12) for n in t.notes) if t else []
        hit = len(set(got) & {((b + 12.0) % 8.0, p) for b, p in want})
        check(hit >= len(want) - (db_ > -6) and len(got) <= len(want) + (db_ > -6), f"talk button, the loop {db_:+d} dB against the voice: only what was hummed", f"{hit} of {len(want)}, {len(got)} notes: {got}")

    # the same with the H key, which records in the background
    r.tool("record_hummed_melody", bars=2)
    job = r.st._rec_job
    tid = job.track_id
    r.blocks(2)
    while not job.t_start:
        r.blocks(1)
    y = np.zeros(int(9 * r.eng.transport.spb))
    beats(y, line, 120, 0.0)
    put(r.air, y, job.t_start / SR)
    until = time.time() + 30
    while r.st._rec_job is not None and time.time() < until:
        r.blocks(1)
        time.sleep(0.002 if job.phase == "captured" else 0.0)
    t = r.song.tracks.get(tid)
    got = sorted((n.beat, n.pitch % 12) for n in t.notes) if t else []
    hit = len(set(got) & set(want))
    check(hit >= len(want) - 1 and len(got) <= len(want) + 1, "H key, as loud as the voice: the same", f"{hit} of {len(want)}, {len(got)} notes: {got}")

    r = Stage(60.0)
    r.band()
    r.sing([(b + 12.0, *x) for b, *x in line], 11.0, 20.5)
    check(r.st.desk.now.heard is r.st.desk.now.audio, "on headphones the recording stays as it is")

    from backend.test_features import beatbox
    groove = {b + h: k for b in (0.0, 4.0) for h, k in ((0.0, "k"), (0.5, "h"), (1.0, "s"), (1.5, "h"), (2.0, "k"), (2.5, "k"), (3.0, "s"), (3.5, "h"))}
    for db_ in (-20, -6):
        r = Stage(90.0)
        r.band()
        r.box, r.speakers = laptop(), 1.0
        r.to_beat(4.0)
        y = beatbox(groove, 120) * 0.5
        r.speakers = float(np.std(y) / np.std(r.air[SR:2 * SR]) * 10 ** (db_ / 20))
        r.sing([], 11.0, 20.5, extra=np.concatenate((np.zeros(int(r.eng.transport.spb)), y)))
        t = next((t for t in r.song.tracks.values() if t.origin == "beatbox"), None)
        got = {round((n.beat + 12.0) % 8.0, 2): {36: "k", 38: "s", 42: "h"}.get(n.pitch) for n in t.notes} if t else {}
        hit = sum(got.get((b + 12.0 + 12.0) % 8.0) == k for b, k in groove.items())
        check(hit >= 14 and len(got) <= 18, f"beatboxing, the loop {db_:+d} dB against it: the groove, not the band's", f"{hit} of 16 hits, {len(got)} notes")

    # nobody hums like a synthesiser
    bps = 122 / 60.0
    segs = [(0.52, 1.0, 48.7, 1.0), (1.04, 1.28, 47.6, 1.0), (1.30, 1.80, 48.5, 1.0), (1.84, 3.10, 45.5, 1.0)]
    n = hum_to_midi.segments_to_notes(segs, 122, "A", "minor", 0.25, 8.0)
    up = [np.sign(b.pitch - a.pitch) for a, b in zip(n, n[1:])]
    check(up == [-1, 1, -1], "the line goes up and down where the hum did", " ".join(str(x.pitch) for x in n))
    late = [(b / bps + 0.065, (b + 0.4) / bps + 0.065, 57.0 + i % 3, 1.0) for i, b in enumerate((1.0, 2.0, 2.5, 4.0, 5.5, 6.0))]
    n = hum_to_midi.segments_to_notes(late, 122, "A", "minor", 0.25, 8.0)
    check([x.beat for x in n] == [1.0, 2.0, 2.5, 4.0, 5.5, 6.0], "a hum that is always a little late lands on the beat", str([x.beat for x in n]))
    even = [(b / bps, (b + 0.2) / bps, 57.0, 1.0) for b in (0.0, 0.25, 0.75, 1.0, 1.75, 2.25)]
    n = hum_to_midi.segments_to_notes(even, 122, "A", "minor", 0.25, 8.0)
    check([x.beat for x in n] == [0.0, 0.25, 0.75, 1.0, 1.75, 2.25], "one that is on time stays there, sixteenths too", str([x.beat for x in n]))
    y = np.zeros(int(2.5 * SR))
    t = np.arange(int(1.4 * SR)) / SR
    m = 52.6 + 2.6 * np.clip(1.0 - t / 0.22, 0.0, 1.0)                        # slides down into the note
    ph = 2 * np.pi * np.cumsum(440.0 * 2.0 ** ((m - 69.0) / 12.0)) / SR
    put(y, sum(np.sin(k * ph) / k for k in range(1, 9)) * 0.15 * np.minimum(1.0, np.minimum(t / 0.02, (1.4 - t) / 0.05)), 0.5)
    got = analysis.analyse(y.astype(np.float32), SR).notes
    check(len(got) == 1 and abs(got[0].midi - 52.6) < 0.3 and abs(got[0].start - 0.5) < 0.04, "sliding into a note is one note", str([(round(x.start, 2), round(x.midi, 1)) for x in got]))


def kinds() -> None:
    from backend.audio.voice.analysis import analyse
    rng = np.random.default_rng(2)
    room = lambda n, db: rng.standard_normal(n) * 10 ** (db / 20)
    said = [analyse(talk(3.0, s, base) + room(int(3.6 * SR), -62), SR).kind for s, base in zip(range(24), [44, 47, 52, 57] * 6)]
    check(said.count("spoken") >= 21 and "sung" not in said, "24 spoken sentences", f"{said.count('spoken')} spoken, {said.count('mixed')} unsure")
    sung = []
    for s in range(24):
        r = np.random.default_rng(s)
        y, t, m = np.zeros(int(4.2 * SR)), 0.2, float(r.integers(48, 66))
        while t < 3.6:
            d = float(r.choice([0.25, 0.4, 0.6]))
            m = float(np.clip(m + r.integers(-4, 5), 45, 70))
            if r.random() < 0.5:
                put(y, ess(0.05, seed=s), t - 0.05)
            put(y, vowel(m + r.normal(0, 0.12), d * 0.9, str(r.choice(list("aeiou"))), vib=float(r.uniform(0, 0.4)), scoop=float(r.uniform(0, 1.5))), t)
            t += d
        sung.append(analyse(y + room(y.size, -62), SR).kind)
    check(sung.count("sung") >= 23, "24 sung phrases", f"{sung.count('sung')} sung")
    both = np.concatenate((talk(2.2, 3), np.zeros(int(0.5 * SR)), vowel(57, 0.6, "a", 0.2), vowel(60, 0.6, "o", 0.2), vowel(64, 0.9, "e", 0.2), np.zeros(SR // 3)))
    v = analyse(both + room(both.size, -62), SR)
    a = 2.8 + 0.5
    check(v.kind == "mixed" and len(v.sung) == 1 and abs(v.sung[0][0] - a) < 0.2, "talking, then singing: the sung part is found", f"{v.sung}, sung from {a:.1f} s")
    hits = np.zeros(3 * SR)
    for k in range(10):
        put(hits, ess(0.05, 0.4, k) if k % 2 else np.sin(2 * np.pi * 90 * np.arange(3000) / SR * np.exp(-np.arange(3000) / 1500)) * np.exp(-np.arange(3000) / 700) * 0.6, 0.2 + k * 0.25)
    check(analyse(hits + room(hits.size, -66), SR).kind == "percussive", "beatboxing")
    t = np.arange(3 * SR) / SR
    click = np.zeros(3 * SR)
    click[SR:SR + 60] = 0.5
    for what, y in (("nothing", np.zeros(3 * SR)), ("a noisy room", room(3 * SR, -50)), ("mains hum", 0.01 * np.sin(2 * np.pi * 100 * t)),
                    ("a click", click + room(3 * SR, -70))):
        check(analyse(y, SR).kind == "silence", f"{what} is silence")

    # silence costs nothing: no request, no edit
    r = Stage()
    r.band()
    from backend import config
    asked = []
    config.provider = lambda: "gemini"
    r.st.agent.run = lambda **k: asked.append(k) or {"transcript": "", "reply": "", "tool_calls": [], "error": None}
    r.st.agent.warm = lambda: None
    rev = r.st.store.rev
    r.sing([], 8.0, 11.0)
    last = [m for m in r.msgs if m.get("type") == "ai_action"][-1]
    check(not asked and r.st.store.rev == rev and last["status"] == "error", "a silent recording is not sent and changes nothing", last["error"])
    r.sing([], 16.0, 21.0, extra=talk(2.0, 1))
    check(len(asked) == 1 and asked[0]["take"].voice.kind == "spoken", "a spoken one is")
    import io
    import soundfile as sf
    y, rate = sf.read(io.BytesIO(asked[0]["wav"]))
    check(rate == 16000 and y.ndim == 1 and abs(len(y) / rate - asked[0]["take"].seconds) < 0.01, "as 16 kHz mono with the same clock as the measurements")


# ------------------------------------------------------------------------------ 4. other singers
def _formants(y: np.ndarray, a: float, b: float) -> list[float]:
    from scipy import signal
    from backend.audio.voice import dsp
    s = dsp.Source(y, SR)
    hz = np.arange(150, 4200, 5.0)
    fr = (s.seconds > a) & (s.seconds < b)
    e = (s.envelope[fr].mean(0) @ dsp._basis(s.envelope.shape[1], hz, SR)) * 8.686
    return [float(hz[i]) for i in signal.find_peaks(e, prominence=1.0)[0]]


def _centroid(y: np.ndarray, a: float, b: float) -> float:
    seg = y[int(a * SR):int(b * SR)]
    p = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    f = np.fft.rfftfreq(seg.size, 1 / SR)
    return float((f * p).sum() / p.sum())


def _h1h2(y: np.ndarray, f0: float, a: float, b: float) -> float:
    seg = y[int(a * SR):int(b * SR)]
    p = np.abs(np.fft.rfft(seg * np.hanning(seg.size), 1 << 18))
    f = np.fft.rfftfreq(1 << 18, 1 / SR)
    top = lambda c: 20 * np.log10(p[(f > c * 0.95) & (f < c * 1.05)].max())
    return top(f0) - top(2 * f0)


def gender() -> None:
    from backend.audio.voice import dsp, tuning
    y = np.zeros(int(4 * SR))
    put(y, ess(0.22, 0.06, 4), 0.25)
    put(y, vowel(44.0, 2.4, "e", vib=0.4), 0.5)
    x = y.astype(np.float32)
    src = dsp.Source(x, SR)
    f0 = 440 * 2 ** ((44 - 69) / 12)
    she, he = tuning.singer("female", src.median_hz), tuning.singer("male", 240.0)
    check(she.pitch == 12 and she.formant == 4 and tuning.singer("female", 210.0).pitch == 0 and he.pitch == -12, "a low voice goes up an octave, a high one stays",
          f"{src.median_hz:.0f} Hz")
    who = dsp.Character(she.formant, 1.0, 1.0, she.low_cut, she.air_db, 3)
    f = dsp.voice(src, she.pitch, who)
    plain = dsp.voice(src, she.pitch)
    a, b = _formants(x, 0.9, 2.6), _formants(dsp.voice(src, 0.0, dsp.Character(she.formant)), 0.9, 2.6)
    f1, f2 = b[0] / a[0], b[1] / a[1]
    check(f2 > f1 > 1.0 and 1.12 < f2 < 1.35, "the second formant moves more than the first", f"F1 x{f1:.2f}, F2 x{f2:.2f}")
    check(abs(cents(f, 56.0, 0.9, 2.6)) < 25, "the pitch is exactly an octave up", f"{cents(f, 56.0, 0.9, 2.6):+.1f} cents")
    c0, c1 = _centroid(x, 0.28, 0.45), _centroid(f, 0.28, 0.45)
    check(abs(c1 / c0 - 1) < 0.035, "the s stays an s", f"{c0:.0f} -> {c1:.0f} Hz")
    h0, h1 = _h1h2(plain, 2 * f0, 1.0, 2.5), _h1h2(dsp.voice(src, 12.0, dsp.Character(0.0, 1.0)), 2 * f0, 1.0, 2.5)
    check(h1 > h0 + 2.0, "a softer glottis", f"H1-H2 {h0:+.1f} -> {h1:+.1f} dB")
    m = _h1h2(dsp.voice(src, 0.0, dsp.Character(0.0, -1.0)), f0, 1.0, 2.5) - _h1h2(x, f0, 1.0, 2.5)
    check(m < -1.5, "and the other way for a man", f"{m:+.1f} dB")
    db = lambda z: 20 * np.log10(np.sqrt(np.mean(np.square(z))) + 1e-12)
    from scipy import signal
    band = signal.butter(4, [5200, 7400], "bandpass", fs=SR, output="sos")
    air = lambda z: db(signal.sosfilt(band, z)[int(1.0 * SR):int(2.5 * SR)])
    dry = dsp.voice(src, 12.0, dsp.Character(she.formant, 1.0, 0.0, she.low_cut, she.air_db, 3))
    level = db((f - dry)[int(1.0 * SR):int(2.5 * SR)]) - db(dry[int(1.0 * SR):int(2.5 * SR)])
    check(-27 < level < -20, "breath under the vowels", f"{level:.1f} dB below them, {air(f) - air(dry):+.1f} dB at 6 kHz")
    check(db(f[int(3.2 * SR):int(3.9 * SR)]) < -65, "and none where nobody sings", f"{db(f[int(3.2 * SR):int(3.9 * SR)]):.0f} dBFS")
    loud = db(plain[int(1.0 * SR):int(2.5 * SR)]) - db(x[int(1.0 * SR):int(2.5 * SR)])
    check(abs(loud) < 1.0, "as loud as before", f"{loud:+.2f} dB")
    err = [abs(cents(dsp.voice(src, st), 44.0 + st, 0.9, 2.6)) for st in (-7, -5, -2, 1, 4, 7, 10)]
    check(max(err) < 5, "every other shift is in tune as well", f"at most {max(err):.1f} cents off")
    check(np.array_equal(dsp.voice(src, 0.0), x), "and none at all leaves the recording untouched")
    seam = np.zeros(2 * SR)                                  # a note that runs over the loop point
    z = vowel(50.0, 1.2, "a")
    idx = (np.arange(z.size) + int(1.4 * SR)) % seam.size
    seam[idx] = z
    q = dsp.voice(dsp.Source(seam.astype(np.float32), SR), 5.0, dsp.Character(2.0))
    jump = abs(q[0] - q[-1]) / np.abs(np.diff(q)).max()
    check(jump < 1.0 and abs(cents(np.roll(q, SR), 55.0, 0.5, 1.4)) < 25, "a note across the loop point has no click", f"{jump:.2f} of the steepest step")
    noisy = x + (np.random.default_rng(0).standard_normal(x.size) * 0.004 + 0.008 * np.sin(2 * np.pi * 50 * np.arange(x.size) / SR)).astype(np.float32)
    n = dsp.denoise(noisy, SR)
    q = slice(int(3.2 * SR), int(3.9 * SR))
    check(db(n[q]) < db(noisy[q]) - 8 and np.array_equal(dsp.denoise(x, SR), x), "hum and hiss go, a clean recording is left alone",
          f"{db(noisy[q]):.0f} -> {db(n[q]):.0f} dBFS in the pause")


# ------------------------------------------------------------------------------ the choir
LINE = [(0.0, 0.9, 45.3, "a"), (1.0, 0.9, 48.2, "o"), (2.0, 1.8, 51.7, "e"), (4.0, 1.8, 53.3, "a"), (6.0, 0.9, 51.8, "a"), (7.0, 0.9, 50.3, "e"),
        (8.0, 1.8, 47.7, "o"), (10.0, 1.8, 55.2, "a"), (12.0, 1.8, 50.4, "o"), (14.0, 1.4, 47.2, "e")]


def _sung_line() -> np.ndarray:
    y = np.zeros(8 * SR)
    for b, d, m, v in LINE:
        put(y, vowel(m, d * 0.5 * 0.94, v, vib=0.25, scoop=0.8), b * 0.5)
    return y.astype(np.float32)


def _sings(y: np.ndarray) -> list[float]:
    from backend.audio.voice.analysis import FRAME_S, track
    p = track(y, SR).midi
    return [float(np.nanmedian(p[int((b + 0.4 * d) * 0.5 / FRAME_S):int((b + 0.85 * d) * 0.5 / FRAME_S)])) for b, d, *_ in LINE]


def choir() -> None:
    import dataclasses
    from concurrent.futures import ThreadPoolExecutor

    from backend.audio.voice import choir as ch
    from backend.audio.voice import tuning
    from backend.state.models import ChordSlot, SongState, VocalConfig
    song = SongState(key="A", mode="minor", bpm=120, progression=[ChordSlot(chord=c, bars=1) for c in ("Am", "F", "C", "G")])
    H = tuning.Harmony.of(song, 16)
    x = _sung_line()
    for kw, move in ((dict(), 0), (dict(voice="female"), 12), (dict(semitone_shift=-3), -3)):
        s = ch.sing(x, SR, VocalConfig(autotune_strength=1.0, retune_speed=0.0, tune_to="chords", **kw), song, 16)
        got = _sings(s.lead)
        ok = all(abs(g - round(g)) < 0.12 and round(g) % 12 in H.at(b).legal and abs(g - m - move) < 1.6 for g, (b, _, m, _) in zip(got, LINE))
        check(ok, f"tuned to the chords ({kw or 'as sung'})", f"{s.off_cents:.1f} cents off")

    def alone(name: str, k: int, **kw) -> list[float]:
        """One backing voice of a style by itself."""
        about, parts = tuning.STYLES[name]
        solo = f"{name}~{k}~{len(kw)}"
        tuning.STYLES[solo] = (about, tuple(dataclasses.replace(p, gain=float(i == k), pan=0.0, delay_ms=0.0) for i, p in enumerate(parts)))
        cfg = VocalConfig(autotune_strength=0.8, tune_to="chords", **kw).model_copy(update={"harmony": solo})
        return _sings(ch.sing(x, SR, cfg, song, 16).backing[0])

    jobs = [(name, k, v) for name, (_, parts) in list(tuning.STYLES.items()) for k in range(len(parts)) for v in ("", "female")]
    with ThreadPoolExecutor(4) as pool:
        heard = list(pool.map(lambda j: alone(j[0], j[1], voice=j[2]), jobs))
    by = {j: h for j, h in zip(jobs, heard)}
    for name, (_, parts) in [(n, s) for n, s in tuning.STYLES.items() if "~" not in n]:
        bad = []
        for v, up in (("", 0), ("female", 12)):
            for k, p in enumerate(parts):
                for (b, _, m, _), g in zip(LINE, by[(name, k, v)]):
                    if np.isnan(g) and m - 12 < 36:
                        continue                             # under the lowest note that can be measured
                    if not (abs(g - round(g)) < 0.25 and round(g) % 12 in H.at(b).legal and abs(g - m) < 13.0):
                        bad.append((p.name, v, b, round(g, 2)))
        near = [abs(g - m - 12) <= 12.5 for k in range(len(parts)) for (_, _, m, _), g in zip(LINE, by[(name, k, "female")])]
        check(not bad and all(near), f"{name}: every voice on a note of the chord or key, and a woman's choir stays around her", str(bad[:3]) if bad else "")
    up = [by[("lush", 1, "female")][i] - by[("lush", 1, "")][i] for i in range(len(LINE))]
    check(min(up) > 6 and all(abs(a - b) > 1 for a, b in zip(by[("lush", 0, "female")], by[("lush", 1, "female")])),
          "the lead an octave up: the third below turns over, no two voices meet", " ".join(f"{u:+.0f}" for u in up))

    full = lambda **kw: ch.sing(x, SR, VocalConfig(autotune_strength=0.7, tune_to="chords", harmony="lush", **kw), song, 16)
    a, b, c = full(), full(voice="female"), full(voice="", semitone_shift=0, formant_shift=0)
    check(np.array_equal(a.lead, c.lead) and np.array_equal(a.backing, c.backing) and not np.array_equal(a.backing, b.backing),
          "set back to natural it is exactly the choir from before")
    w = a.backing
    corr = float(np.corrcoef(w[0], w[1])[0, 1])
    check(corr < 0.6, "the choir is wide", f"left and right correlate {corr:.2f}")
    t = tuning.tighten_map(700, [0.53, 1.04, 1.47], 0.0, 2.0, 1.0)
    slope = np.diff(t)
    at = [float(np.interp(s / tuning.FRAME_S, t, np.arange(700))) * tuning.FRAME_S for s in (0.53, 1.04, 1.47)]
    check(0.64 < slope.min() and slope.max() < 1.51 and max(abs(p - q) for p, q in zip(at, (0.5, 1.0, 1.5))) < 0.004, "tightening moves syllables onto the 16ths",
          f"played at {slope.min():.2f} to {slope.max():.2f} times the speed")


# ------------------------------------------------------------------------------ the whole way with a session
def session() -> None:
    """Keep a vocal, change it, chop it, take it back; and the loop never waits for any of it."""
    from backend.ai import tools
    r = Stage(50.0)
    r.band()
    line = [(8.0, 0.9, 57.2, "a", 0.0), (9.0, 0.9, 60.1, "e", 0.08), (10.0, 1.8, 64.2, "o", 0.0), (12.0, 0.9, 62.1, "o", 0.06), (13.0, 2.0, 60.2, "a", 0.0)]
    r.sing(line, 7.0, 16.5)
    r.st.undo(quiet=True)                                    # without a key it became notes: not today
    base = r.st.store.history()["index"]
    res = r.tool("keep_sung_vocal")
    t = r.song.tracks["vocal_1"]
    check(res["ok"] and t.vocal.harmony == "lush" and t.vocal.tune_to == "chords" and t.audio_clip_path is None, "sung words get a choir, and wait until they are baked")
    ms = []
    t0 = time.perf_counter()
    while r.song.tracks["vocal_1"].audio_clip_path is None and time.perf_counter() - t0 < 30:
        a = time.perf_counter()
        r.eng._render_block()
        ms.append((time.perf_counter() - a) * 1e3)
        r.st.bars.tick()
        time.sleep(0.002)
    check(r.song.tracks["vocal_1"].audio_clip_path is not None, "it comes in by itself", f"{len(ms)} blocks later")
    p99, worst = float(np.percentile(ms, 99)), max(ms)
    ok = p99 < 512 / SR * 1000
    if ok or os.getenv("HELIUM_CHECK_SPEED") != "report":
        check(ok, "and the loop plays on in time meanwhile", f"99% of blocks under {p99:.1f} ms, worst {worst:.1f}, budget 11.6")
    check(r.st.store.history()["index"] == base + 1, "all of it is one step in the history")
    natural = r.song.tracks["vocal_1"].audio_clip_path
    r.tool("transform_vocal", track_id="vocal_1", voice="female")
    check(r.settled("vocal_1") and r.song.tracks["vocal_1"].audio_clip_path != natural, "make it female")
    r.st.undo(quiet=True)
    check(r.song.tracks["vocal_1"].audio_clip_path == natural and r.song.tracks["vocal_1"].vocal.voice == "", "one undo and the choir is back as it was")
    r.tool("transform_vocal", track_id="vocal_1", voice="female")
    r.tool("transform_vocal", track_id="vocal_1", voice="male", harmony="trio")
    r.tool("transform_vocal", track_id="vocal_1", voice="natural", harmony="lush")
    check(r.settled("vocal_1") and r.song.tracks["vocal_1"].audio_clip_path == natural, "three changes of mind: only the last one counts")
    r.tool("transform_vocal", track_id="vocal_1", vocal_preset="cathedral")
    check(r.song.tracks["vocal_1"].vocal.harmony == "lush", "another colour keeps the choir")
    r.tool("transform_vocal", track_id="vocal_1", vocal_preset="gospel_stack")
    check(r.song.tracks["vocal_1"].vocal.harmony == "", "a preset that is a stack replaces it")
    bad = r.tool("transform_vocal", track_id="vocal_1", harmony="polka")
    check(not bad["ok"] and "lush" in bad["result"], "an unknown harmony is refused with the list")

    r.st.undo(quiet=True)
    r.tool("transform_vocal", track_id="vocal_1", harmony="gospel")
    assert r.tool("mix_and_arrange", action="mute", track_ids=["bass"])["ok"]   # something else, before the choir is baked
    check(r.settled("vocal_1"), "a gospel choir")
    gospel = r.song.tracks["vocal_1"].audio_clip_path
    r.st.undo(quiet=True)
    check(not r.song.tracks["bass"].muted and r.song.tracks["vocal_1"].audio_clip_path == gospel, "taking back what came after it leaves the choir in")
    r.tool("transform_vocal", track_id="vocal_1", harmony="trio")
    r.st.undo(quiet=True)
    r.st.redo(quiet=True)                                    # there and back before it is baked
    check(r.settled("vocal_1"), "undo and redo while it is baked: it still comes in")

    was = r.song.tracks["vocal_1"]
    for style in ("chop", "stutter", "offbeat"):
        res = r.tool("rearrange_vocal", track_id="vocal_1", style=style)
        tk = r.song.tracks["vocal_1"].take
        check(res["ok"] and len(tk.pieces) >= 8 and tk.path == was.take.path, f"chopped: {style}", res["result"][:80])
    res = r.tool("rearrange_vocal", track_id="vocal_1", pieces="0.30-0.70@0 0.30-0.70@1.5 1.2-1.9@4")
    check(res["ok"] and [p.beat for p in r.song.tracks["vocal_1"].take.pieces] == [0.0, 1.5, 4.0], "chopped by hand")
    step = r.st.store.history()["entries"][-1]
    check("cut differently" in step["detail"], "the history says so", step["detail"])
    res = r.tool("rearrange_vocal", track_id="vocal_1", style="as_sung", move_beats=2)
    first = r.song.tracks["vocal_1"].take.pieces[0].beat
    check(res["ok"] and abs((first - was.take.pieces[0].beat) % 16 - 2) < 0.1, "back as sung, two beats later", res["result"][:80])
    check(r.settled("vocal_1"), "and baked again")
    snap = tools.summarize(r.song)["tracks"][-1]
    check(snap["sung_segments_s"] and snap["vocal"]["harmony"] == "trio", "the model sees where in the recording somebody sings", str(snap["sung_segments_s"][:3]))
    from backend.state.models import SongState
    again = SongState.model_validate_json(r.song.model_dump_json())
    check(again == r.song, "a session with recordings survives saving")

    n = r.tool("voice_to_notes", what="chords", track_id="organ", preset="hammond_b3")
    tr = r.song.tracks.get("organ")
    check(n["ok"] and len(tr.notes) == 15, "the same recording as chords", n["result"][:90])
    n = r.tool("voice_to_notes", what="bass", track_id="bass")
    check(n["ok"] and max(x.pitch for x in r.song.tracks["bass"].notes) < 53, "and as the bass line", n["result"][:90])


# ------------------------------------------------------------------------------ Helium in the loop
def routing() -> None:
    """What the model is told, what it may do with it, and what happens when it does nothing."""
    from backend import config
    from backend.ai import agent
    config.provider = lambda: "gemini"
    r = Stage(35.0)
    r.band()
    ag = r.st.agent
    ag.warm = lambda: None
    seen: list[tuple] = []
    script: list = []

    def user(text, wav, thinking, on_text=None):
        seen.append(("user", text, wav, ag.gemini.timeout_s))
        return script.pop(0)

    ag.gemini.user = user
    ag.gemini.results = lambda items, thinking: (seen.append(("results", items)), ([], ""))[1]
    line = lambda at: [(at, 0.9, 57.2, "a", 0.0), (at + 1, 0.9, 60.1, "e", 0.08), (at + 2, 1.8, 64.2, "o", 0.0)]
    script[:] = [([("1", "keep_sung_vocal", {"start_beat": 7})], "HEARD: la la love\nThat's a keeper.")]
    r.sing(line(8.0), 7.0, 12.5)
    text = seen[0][1]
    pk = json.loads(text.split("VOICE ANALYSIS: ")[1].split("\n\n")[0])
    check(pk["sounds_like"] == "sung" and pk["detected_notes_on_loop"].startswith("8:A3:") and "pitch_curve_s" in pk, "the measurements travel with the audio",
          pk["detected_notes_on_loop"][:60])
    check(len(pk["pitch_curve_s"].split()) <= 256 and seen[0][3] == config.HELIUM_AUDIO_TIMEOUT_S, "at most 256 points, and time to think", f"{seen[0][3]:.0f} s")
    t = r.song.tracks.get("vocal_1")
    check(t is not None and t.take.live and abs(t.take.pieces[0].beat - 8.0) < 0.1, "a start_beat the model made up does not move it", f"beat {t.take.pieces[0].beat:.2f}")
    seen.clear()
    script[:] = [([], "HEARD: hmm hmm\nNice."), ([("1", "voice_to_notes", {"what": "melody"})], "There it is.")]
    r.sing(line(24.0), 23.0, 28.5)
    check([s[0] for s in seen] == ["user", "user", "results"] and seen[1][1] == agent.NUDGE and "hum_1" in r.song.tracks, "singing that it ignored: it is asked once more")
    seen.clear()
    script[:] = [([], "HEARD: hmm\nNice."), ([], "Just talk.")]
    n = r.st.store.rev
    r.sing(line(40.0), 39.0, 44.5)
    check(len(seen) == 2 and r.st.store.rev == n, "once, not for ever")
    seen.clear()
    script[:] = [([], "HEARD: how are you\nGood.")]
    r.sing([], 55.0, 59.0, extra=talk(1.6, 4))
    check(len(seen) == 1, "talk is not asked about")
    sp = agent.system_prompt()
    check(all(w in sp for w in ("keep_sung_vocal", "voice_to_notes", "rearrange_vocal", "never add recording_started_on_beat")), "the prompt knows the four kinds of recording",
          f"~{len(sp) // 4} tokens")
    names = {t["name"] for t in __import__("backend.ai.tools", fromlist=["x"]).STUDIO_TOOLS}
    check(names == set(__import__("backend.ai.tools", fromlist=["x"]).TOOL_IMPL), "every declared tool exists and the other way round")


# ------------------------------------------------------------------------------ cutting
def cutting() -> None:
    from backend.audio.voice import slicing
    y = np.zeros(6 * SR)
    put(y, ess(0.12, 0.07, 1), 1.0)
    put(y, vowel(57, 0.5, "a"), 1.12)
    put(y, vowel(60, 0.5, "o"), 1.80)
    put(y, ess(0.09, 0.07, 2), 2.32)
    put(y, vowel(62, 0.6, "e"), 3.4)
    y = (y + np.random.default_rng(0).standard_normal(y.size) * 10 ** (-66 / 20)).astype(np.float32)
    for name, a, b, want in (("roughly right", 0.8, 2.6, (1.0, 2.41)), ("in the middle of the s", 1.06, 2.36, (1.0, 2.41)), ("only the last word", 2.9, 5.5, (3.4, 4.0))):
        got = slicing.refine(y, SR, a, b)
        check(got is not None and -0.035 <= got[0] - want[0] <= 0.005 and -0.01 <= got[1] - want[1] <= 0.06, f"a cut {name} moves between the words",
              "nothing" if got is None else f"{got[0]:.3f} to {got[1]:.3f} s")
    check(slicing.refine(y, SR, 4.5, 5.8) is None, "nothing is cut out of silence")
    c = slicing.cut(y * 0.02, SR, 0.9, 2.5)
    pk = 20 * np.log10(np.abs(c.audio).max())
    was = 20 * np.log10(np.abs(y[int(0.9 * SR):int(2.5 * SR)]).max() * 0.02)
    check(abs(pk - was - 24) < 0.3 and abs(c.audio[0]) < 1e-3 and abs(c.audio[-1]) < 1e-3, "a whisper is raised, not blown up", f"{was:.0f} -> {pk:.0f} dBFS")
    loud = slicing.cut(y, SR, 0.9, 2.5)
    check(abs(20 * np.log10(np.abs(loud.audio).max()) + 3) < 0.2 and -56 <= loud.gate_db <= -32, "peaks at -3 dBFS")
    lead = slicing.lead_in(slicing.cut(y, SR, 1.0, 2.4).audio, SR)
    check(0.10 <= lead <= 0.120 + 1e-9 and slicing.lead_in(slicing.cut(y, SR, 3.4, 4.0).audio, SR) < 0.05, "the beat is on the vowel, not on the s", f"{lead * 1000:.0f} ms in")
    n = 4 * SR
    out = slicing.lay([(np.ones(SR, np.float32), n - SR // 4)], n, SR)
    check(out[: SR // 2].min() == 1 and out[SR:n - SR // 4].max() == 0 and out.size == n, "what runs past the end goes on at the start")
    out = slicing.lay([(np.ones(9 * SR, np.float32), 100)], n, SR)
    check(out.size == n and out.max() <= 1.0, "and is never longer than the loop")


GROUPS = {f.__name__: f for f in (anchor, timing, notes, speakers, kinds, gender, choir, session, routing, cutting)}


def main() -> int:
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    if "--here" in sys.argv:                                 # one group, in this process
        t0 = time.time()
        print(f"\n== {names[0]} ==")
        try:
            GROUPS[names[0]]()
        except Exception:
            import traceback
            traceback.print_exc(file=sys.stdout)
            FAILS.append("it broke off")
        print(f"{names[0]}: {'pass' if not FAILS else 'FAIL: ' + '; '.join(FAILS)}  ({time.time() - t0:.1f} s)", flush=True)
        os._exit(1 if FAILS else 0)
    names = names or list(GROUPS)
    from concurrent.futures import ThreadPoolExecutor

    def one(name: str) -> int:
        with tempfile.TemporaryDirectory(prefix="helium-voice-", ignore_cleanup_errors=True) as data:
            env = dict(os.environ, HELIUM_DATA_DIR=data, HELIUM_PROVIDER="none", AUDIO_OUTPUT_DEVICE="none", PYTHONUTF8="1")
            p = subprocess.run([sys.executable, "-m", "backend.test_voice", name, "--here"], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(p.stdout.decode("utf-8", "replace"), flush=True)
        return p.returncode

    crowd = [n for n in names if n != "session"]
    with ThreadPoolExecutor(max(1, min(len(crowd), (os.cpu_count() or 2) // 2))) as pool:
        codes = list(pool.map(one, crowd))
    if "session" in names:                                   # it measures speed, so it runs by itself
        crowd.append("session")
        codes.append(one("session"))
    names = crowd
    bad = [n for n, c in zip(names, codes) if c]
    print(f"\nVOICE CHECK: {'PASS' if not bad else 'FAIL in ' + ', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
