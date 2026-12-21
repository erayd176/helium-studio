"""Bar-locked audio loop player (vocal takes). The sequencer tells it where the loop is
every block; it free-runs between hints and only re-seats itself if it has drifted."""
from __future__ import annotations

import numpy as np

from backend.audio.instruments.base import F32, Instrument
from backend.config import SAMPLE_RATE


class AudioLoop(Instrument):
    engine = "audio_loop"
    _FADE = 384          # ~9 ms gain ramp for start/stop and re-seats

    def __init__(self, clip: np.ndarray | None, sr: int = SAMPLE_RATE):
        super().__init__(sr)
        if clip is None or clip.size == 0:
            clip = np.zeros((2, 1), dtype=F32)
        if clip.ndim == 1:
            clip = np.stack((clip, clip))
        self.clip = np.ascontiguousarray(clip, dtype=F32)
        self.length = self.clip.shape[1]
        self.pos = 0
        self._gain = 0.0
        self._target = 0.0

    def sync(self, loop_pos: float, playing: bool) -> None:
        self._target = 1.0 if playing else 0.0
        if not playing:
            return
        want = int(loop_pos) % self.length
        drift = (want - self.pos + self.length // 2) % self.length - self.length // 2
        if abs(drift) > 12:
            if abs(drift) > 256:
                self._gain = 0.0          # big jump (tempo change / first start): fade back in
            self.pos = want

    def note_on(self, pitch: int, velocity: int) -> None:
        pass

    def note_off(self, pitch: int) -> None:
        pass

    def all_notes_off(self) -> None:
        self._target = 0.0

    def is_silent(self) -> bool:
        return self._gain <= 1e-4 and self._target == 0.0

    def render(self, n: int) -> np.ndarray:
        if self._gain <= 1e-4 and self._target == 0.0:
            return np.zeros((2, n), dtype=F32)
        end = self.pos + n
        if end <= self.length:
            out = self.clip[:, self.pos:end].copy()
        else:
            idx = (self.pos + np.arange(n)) % self.length
            out = self.clip[:, idx]
        self.pos = end % self.length
        if self._gain != self._target:
            step = n / self._FADE
            new = min(self._target, self._gain + step) if self._target > self._gain else max(self._target, self._gain - step)
            out *= np.linspace(self._gain, new, n, dtype=F32)
            self._gain = new
        elif self._gain != 1.0:
            out *= F32(self._gain)
        return out
