"""Records what the room hears while you play: every mute, fade, scene and talked-in change, as one
WAV. Clicks and the push-to-talk duck are not on it (they are added after this point)."""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

import numpy as np

from backend.config import SAMPLE_RATE

log = logging.getLogger("helium.performance")
TAIL_S = 2.5                 # goes on this long after a stop, so reverbs and echoes ring out


class Performance:
    """One recording. The engine calls `feed` for each block; a thread of its own writes the file,
    so a slow disk never holds up the sound."""

    def __init__(self, path: Path, on_end, sr: int = SAMPLE_RATE):
        self.path = path
        self.sr = sr
        self.frames = 0                          # recorded so far
        self.state = "waiting"                   # waiting (for a bar line) -> running -> tail -> done
        self.failed: str | None = None
        self.peak = 0.0
        self._on_end = on_end
        self._tail = int(TAIL_S * sr)
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._write, name="helium-performance", daemon=True)
        self._thread.start()

    # ---- render thread
    def feed(self, block: np.ndarray, bar_at: int | None, playing: bool) -> None:
        if self.state == "waiting":
            if not playing:
                return
            if bar_at is None and self._was_playing:
                return                           # already rolling when armed: begin on the bar line
            self.state = "running"
            block = block[:, bar_at or 0:]
        elif self.state == "running" and not playing:
            self.state = "tail"
        elif self.state == "tail" and playing:
            self.state = "running"               # stopped and started again: one take
            self._tail = int(TAIL_S * self.sr)
        elif self.state == "done":
            return
        self.frames += block.shape[1]
        self._q.put(np.array(block, dtype=np.float32))
        if self.state == "tail":
            self._tail -= block.shape[1]
            if self._tail <= 0:
                self.finish()

    _was_playing = False

    def armed(self, playing: bool) -> "Performance":
        self._was_playing = playing
        return self

    # ---- any thread
    @property
    def seconds(self) -> float:
        return self.frames / self.sr

    def finish(self) -> None:
        if self.state != "done":
            self.state = "done"
            self._q.put(None)

    def wait(self, timeout: float = 10.0) -> None:
        self._thread.join(timeout)

    # ---- its own thread
    def _write(self) -> None:
        import soundfile as sf
        f = None
        try:
            saved = time.monotonic()
            while True:
                block = self._q.get()
                if block is None:
                    break
                if f is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    f = sf.SoundFile(str(self.path), "w", samplerate=self.sr, channels=2, subtype="PCM_24", format="WAV")
                    # keep the length in the header right, so a crash costs seconds and not the take
                    try:
                        sf._snd.sf_command(f._file, 0x1061, sf._ffi.NULL, 1)       # SFC_SET_UPDATE_HEADER_AUTO
                    except Exception:  # pragma: no cover
                        pass
                self.peak = max(self.peak, float(np.max(np.abs(block))))
                f.write(block.T)
                if time.monotonic() - saved > 2.0:
                    f.flush()
                    saved = time.monotonic()
        except Exception as e:
            log.exception("performance recording failed")
            self.failed, self.state = str(e), "done"
        finally:
            if f is not None:
                f.close()
        try:
            self._on_end(self)
        except Exception:  # pragma: no cover
            log.exception("performance end failed")
