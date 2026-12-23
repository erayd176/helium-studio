"""Microphone hub: one ring buffer fed either by the studio's own input device
(sounddevice) or by PCM streamed from the browser, aligned to the engine timeline.

Alignment: every incoming chunk is stamped with the timeline sample the sound card is
playing at that moment. Stamps can only ever be late (scheduling jitter), never early, so
the true mapping is the running minimum of (timeline - samples_written). The remaining
constant offset - speaker + mic latency - is the user's `latency_ms` setting.
"""
from __future__ import annotations

import collections
import logging
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from backend.audio import devices
from backend.config import SAMPLE_RATE, settings

log = logging.getLogger("helium.mic")
F32 = np.float32


def list_devices() -> dict:
    out = {"inputs": [], "outputs": []}
    try:
        import sounddevice as sd
        out = devices.list_devices(sd)
    except Exception as e:  # pragma: no cover
        log.warning("device query failed: %s", e)
    return out


def default_input_is_bluetooth() -> bool:
    """Opening a Bluetooth headset mic flips it into low-quality hands-free mode, which
    wrecks playback. Detect that (Linux/PipeWire/Pulse) so `auto` can prefer the browser."""
    if not sys.platform.startswith("linux"):
        return False
    for cmd in (["pactl", "get-default-source"], ["wpctl", "inspect", "@DEFAULT_AUDIO_SOURCE@"]):
        if shutil.which(cmd[0]) is None:
            continue
        try:
            txt = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5).stdout.lower()
        except Exception:
            continue
        if txt.strip():
            return "bluez" in txt or "bluetooth" in txt
    return False


@dataclass
class Capture:
    """One recording out of the running microphone stream, tied to the engine's clock."""
    seq: int
    first: int                      # mic index it starts at
    stream: int                     # which stream it came from (a new one has a new alignment)
    began: float
    offset: float | None = None     # timeline sample = mic index + offset
    stamped: bool = False           # offset was taken on the audio thread, with this capture's own audio


class MicHub:
    def __init__(self, engine, sr: int = SAMPLE_RATE, seconds: int = 120):
        self.engine = engine
        self.sr = sr
        self.size = sr * seconds
        self.buf = np.zeros(self.size, dtype=F32)
        self.written = 0                       # total samples ever written
        self.level = 0.0
        self.offset: float | None = None       # timeline_sample = mic_index + offset
        self._offsets: collections.deque = collections.deque()
        self._lock = threading.Lock()
        self._stream = None
        self._stream_sr = sr
        self._resampler = None
        self._resampler_rate = 0
        self.browser_rate = sr
        self.last_write = 0.0
        self.last_source = "none"
        self.error: str | None = None
        self.browser_device = ""               # what the browser records with, and the delay it reports
        self.browser_latency_ms: float | None = None
        self._streams = 0
        self._seq = 0
        self._capture: Capture | None = None

    # ------------------------------------------------------------------ source selection
    def has_studio_input(self) -> bool:
        return bool(list_devices()["inputs"])

    def effective_source(self) -> str:
        want = settings.get("mic_source") or "auto"
        has_in = self.has_studio_input()
        if want == "browser" or not has_in:
            return "browser"
        if want == "studio":
            return "studio"
        if not sys.platform.startswith("linux"):
            return "browser"       # browsers ask for permission; macOS just feeds a refused app silence
        return "browser" if default_input_is_bluetooth() else "studio"

    def alive(self) -> bool:
        """True if audio has arrived within the last half second."""
        return (time.perf_counter() - self.last_write) < 0.5

    # ------------------------------------------------------------------ studio input
    def open_studio(self) -> bool:
        if self._stream is not None:
            return True
        try:
            import sounddevice as sd
            dev = settings.get("input_device")
            if isinstance(dev, str) and dev.strip().lstrip("-").isdigit():
                dev = int(dev)
            dev = dev if dev not in ("", None) else None
            try:
                rate = self.sr
                stream = devices.open_stream(sd, "input", dev, samplerate=rate, channels=1, dtype="float32",
                                             blocksize=512, callback=self._on_studio)
            except Exception:
                rate = int(sd.query_devices(dev, "input")["default_samplerate"])
                stream = devices.open_stream(sd, "input", dev, samplerate=rate, channels=1, dtype="float32",
                                             blocksize=512, callback=self._on_studio)
            self._stream_sr = rate
            stream.start()
            self._stream = stream
            self.error = None
            log.info("studio mic open (%d Hz)", rate)
            return True
        except Exception as e:
            self.error = str(e)
            self._stream = None
            log.warning("could not open studio mic: %s", e)
            return False

    def close_studio(self) -> None:
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
                s.close()
            except Exception:  # pragma: no cover
                pass

    def _on_studio(self, indata, frames, time_info, status) -> None:
        self._ingest(indata[:, 0], self._stream_sr, "studio")

    # ------------------------------------------------------------------ browser input
    def feed_browser(self, data: bytes) -> None:
        n = len(data) // 4
        if n:
            self._ingest(np.frombuffer(data, dtype="<f4", count=n), self.browser_rate, "browser")

    # ------------------------------------------------------------------ core
    def _ingest(self, x: np.ndarray, rate: int, source: str) -> None:
        if rate != self.sr:
            if self._resampler is None or self._resampler_rate != rate:
                import soxr
                self._resampler = soxr.ResampleStream(rate, self.sr, 1, dtype="float32")
                self._resampler_rate = rate
            x = self._resampler.resample_chunk(np.ascontiguousarray(x, dtype=F32))
        else:
            x = np.asarray(x, dtype=F32)
        n = x.shape[0]
        if n == 0:
            return
        if not np.isfinite(x).all():
            x = np.nan_to_num(x)
        now = time.perf_counter()
        with self._lock:
            if source != self.last_source or now - self.last_write > 1.0:
                self._offsets.clear()                  # new stream: forget the old alignment
                self.offset = None
                self._streams += 1
            self.last_source = source
            pos = self.written % self.size
            end = pos + n
            if end <= self.size:
                self.buf[pos:end] = x
            else:
                k = self.size - pos
                self.buf[pos:] = x[:k]
                self.buf[:end - self.size] = x[k:]
            self.written += n
            self.last_write = now
            off = self.engine.device_timeline_now() - self.written
            dq = self._offsets
            dq.append((now, off))
            while dq and now - dq[0][0] > 4.0:
                dq.popleft()
            self.offset = min(o for _, o in dq)
            c = self._capture
            if c is not None:
                if not c.stamped or c.stream != self._streams:
                    c.offset, c.stream, c.stamped = self.offset, self._streams, True
                elif now - c.began < 4.0:              # later chunks can only show that it was earlier
                    c.offset = min(c.offset, self.offset)
        pk = float(np.max(np.abs(x)))
        self.level = pk if pk > self.level else self.level * 0.8 + pk * 0.2

    def read(self, start: int, n: int) -> np.ndarray:
        """n samples from absolute mic index `start`; zeros where nothing was recorded."""
        out = np.zeros(max(0, n), dtype=F32)
        with self._lock:
            lo = max(start, self.written - self.size, 0)
            hi = min(start + n, self.written)
            if hi > lo:
                idx = (np.arange(lo, hi) % self.size)
                out[lo - start:hi - start] = self.buf[idx]
        return out

    def read_timeline(self, t_start: float, n: int, latency_samples: float = 0.0) -> np.ndarray:
        """Audio that was *performed* at timeline [t_start, t_start+n): mic samples are looked
        up `latency_samples` later, because the performer heard the beat late and the mic
        delivered it later still."""
        off = self.offset if self.offset is not None else self.engine.device_timeline_now() - self.written
        return self.read(int(round(t_start + latency_samples - off)), n)

    def have_until(self, t: float, latency_samples: float = 0.0) -> bool:
        if self.offset is None:
            return False
        return self.written >= t + latency_samples - self.offset

    # ------------------------------------------------------------------ one recording
    def begin_capture(self) -> Capture:
        """Start a recording at the sample that arrives next. The alignment known so far is only a
        stand-in: the first chunk that belongs to the recording stamps it, on the audio thread."""
        with self._lock:
            self._seq += 1
            self._capture = Capture(self._seq, self.written, self._streams, time.perf_counter(), self.offset)
            return self._capture

    def end_capture(self, seq: int) -> Capture | None:
        """Stop following recording `seq`. None if another one has started since."""
        with self._lock:
            c = self._capture
            if c is None or c.seq != seq:
                return None
            self._capture = None
            return c

    def round_trip_ms(self) -> float | None:
        """What the devices say about their own delay, from the loop leaving the engine to the voice
        arriving here. None when one of them does not say."""
        out = self.engine.output_latency() * 1000.0
        if self._stream is not None:
            try:
                into = float(self._stream.latency) * 1000.0
            except Exception:  # pragma: no cover
                return None
        else:
            into = self.browser_latency_ms
        return None if not out or not into else max(5.0, min(400.0, out + into))

    def mark(self) -> int:
        return self.written

    def since(self, mark: int, pre_roll: int = 0) -> np.ndarray:
        start = max(0, mark - pre_roll)
        return self.read(start, self.written - start)
