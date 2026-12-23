"""Optional live MIDI out: a virtual port ("Helium Studio") that an external DAW can record.

Used two ways: engine="midi_out" tracks are silent here and only send MIDI, and any
track with `midi_out=True` mirrors its notes to the port while still sounding internally.
"""
from __future__ import annotations

import sys
import threading

import numpy as np

from backend.audio import midi_system
from backend.audio.instruments.base import F32, Instrument
from backend.config import SAMPLE_RATE

PORT_NAME = "Helium Studio"

_port = None
_port_error: str | None = None
_lock = threading.Lock()
_tried = False


def _open_loopback(mido):
    """Windows programs cannot create MIDI ports, so use one made with loopMIDI (or any port named
    after Helium). Never just the first port: that is Windows' built-in synth, which would play along."""
    global _port_error
    for name in filter(None, mido.get_output_names()):
        if "loopmidi" in name.lower() or "helium" in name.lower():
            return mido.open_output(name)
    _port_error = "create one with loopMIDI (free, tobias-erichsen.de), then restart Helium Studio"
    return None


def get_port():
    """Open (once) a virtual MIDI output; falls back to the first hardware/loopback port.
    On Windows, a loopMIDI port."""
    global _port, _port_error, _tried
    with _lock:
        if _tried:
            return _port
        if not midi_system.ready():                  # it may come up later, so ask again next time
            _port_error = midi_system.NOT_READY
            return None
        _tried = True
        try:
            import mido  # type: ignore
        except Exception as e:  # pragma: no cover
            _port_error = f"mido unavailable: {e}"
            return None
        try:
            if sys.platform == "win32":
                _port = _open_loopback(mido)
                return _port
            _port = mido.open_output(PORT_NAME, virtual=True)
        except Exception as e:
            try:
                names = [n for n in mido.get_output_names() if n]
                _port = mido.open_output(names[0]) if names else None
                if _port is None:
                    _port_error = f"no MIDI outputs ({e})"
            except Exception as e2:  # pragma: no cover
                _port_error = str(e2)
                _port = None
        return _port


def available() -> bool:
    return get_port() is not None


def port_error() -> str | None:
    return _port_error


class MidiSender:
    """Tiny helper bound to one channel; safe to call from the render thread."""

    def __init__(self, channel: int = 1):
        self.channel = max(0, min(15, int(channel) - 1))
        self._on: set[int] = set()

    def note_on(self, pitch: int, velocity: int) -> None:
        port = get_port()
        if port is None:
            return
        import mido
        try:
            port.send(mido.Message("note_on", channel=self.channel, note=int(pitch), velocity=int(velocity)))
            self._on.add(int(pitch))
        except Exception:
            pass

    def note_off(self, pitch: int) -> None:
        port = get_port()
        if port is None:
            return
        import mido
        try:
            port.send(mido.Message("note_off", channel=self.channel, note=int(pitch), velocity=0))
            self._on.discard(int(pitch))
        except Exception:
            pass

    def all_notes_off(self) -> None:
        for p in list(self._on):
            self.note_off(p)


class MidiOutInstrument(Instrument):
    engine = "midi_out"

    def __init__(self, preset: str = "", patch=None, sr: int = SAMPLE_RATE, default_channel: int = 1):
        super().__init__(sr)
        ch = getattr(patch, "midi_channel", None) if patch is not None else None
        self.sender = MidiSender(ch or default_channel)

    def note_on(self, pitch: int, velocity: int) -> None:
        self.sender.note_on(pitch, velocity)

    def note_off(self, pitch: int) -> None:
        self.sender.note_off(pitch)

    def all_notes_off(self) -> None:
        self.sender.all_notes_off()

    def render(self, n: int) -> np.ndarray:
        return np.zeros((2, n), dtype=F32)
