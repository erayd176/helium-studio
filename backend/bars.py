"""Things that have to happen on a later bar line: a drop that ends, a scene that waits for the
next 8 bars, a fade-out that turns into a mute.

A job runs a little before its bar, so that what it commits is ready when the bar line comes and
the engine swaps it in sample-accurately."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

from backend.config import BEATS_PER_BAR

log = logging.getLogger("helium.bars")
LEAD_S = 0.3


@dataclass
class Job:
    key: str
    bar: int                       # bar line it is for (bar 0 = where playing starts)
    fn: Callable[[], None]
    on_stop: bool = True           # run it when the loop stops first (False: forget it)


class BarJobs:
    def __init__(self, transport):
        self.transport = transport
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._was_playing = False
        self._alive = False

    def start(self) -> None:
        self._alive = True
        threading.Thread(target=self._loop, name="helium-bars", daemon=True).start()

    def stop(self) -> None:
        self._alive = False

    def next_bar(self) -> int:
        """The bar line that a change committed now lands on."""
        tr = self.transport
        return int(tr.beat // BEATS_PER_BAR) + 1 if tr.playing else 0

    def add(self, key: str, bar: int, fn: Callable[[], None], on_stop: bool = True) -> None:
        """Replaces a waiting job with the same key."""
        with self._lock:
            self._jobs[key] = Job(key, bar, fn, on_stop)

    def cancel(self, prefix: str = "") -> int:
        with self._lock:
            gone = [k for k in self._jobs if k.startswith(prefix)]
            for k in gone:
                del self._jobs[k]
        return len(gone)

    def get(self, key: str) -> Job | None:
        return self._jobs.get(key)

    def tick(self) -> None:
        tr = self.transport
        playing, beat = tr.playing, tr.beat
        stopped = self._was_playing and not playing
        self._was_playing = playing
        if not self._jobs or not (playing or stopped):
            return
        lead = LEAD_S * tr.bpm / 60.0
        due = []
        with self._lock:
            for k, j in list(self._jobs.items()):
                if stopped or beat >= j.bar * BEATS_PER_BAR - lead:
                    del self._jobs[k]
                    if playing or j.on_stop:
                        due.append(j)
        for j in due:
            try:
                j.fn()
            except Exception:
                log.exception("bar job %s failed", j.key)

    def _loop(self) -> None:
        while self._alive:
            time.sleep(0.02)
            try:
                self.tick()
            except Exception:  # pragma: no cover
                log.exception("bar jobs failed")
