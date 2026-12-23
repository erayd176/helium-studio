"""Is the system's MIDI service there? Ask before touching the MIDI library.

On a Mac the library ends the whole program when the MIDI service does not answer (RtMidi throws
from a function that promises not to, which Python cannot catch). So this makes a MIDI client of
its own first, where a failure is only a number, and keeps it: once one exists the service is up.
macOS also reports what is plugged in and pulled out to the thread that made the first client, and
only while that thread runs its event loop, so it has a thread to itself."""
from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Callable

log = logging.getLogger("helium.midi")
NOT_READY = "the MIDI service of this Mac does not answer"


class Service:
    """`create()` makes the client and returns 0 or an error number; `turn()` runs the event loop for a moment."""

    def __init__(self, create: Callable[[], int], turn: Callable[[], None], retry_s: float = 5.0, wait_s: float = 10.0):
        self._create, self._turn, self._retry_s, self._wait_s = create, turn, retry_s, wait_s
        self._up = False
        self._asked = threading.Event()              # the first answer is in
        threading.Thread(target=self._run, name="helium-midi-system", daemon=True).start()

    def _run(self) -> None:
        told = False
        while True:
            try:
                status = self._create()
            except Exception as e:
                status = e
            if status == 0:
                break
            if not told:
                log.warning("%s (%s), trying again now and then", NOT_READY, status)
                told = True
            self._asked.set()
            time.sleep(self._retry_s)
        self._up = True
        self._asked.set()
        if told:
            log.info("the MIDI service answers now")
        while True:
            self._turn()

    def ready(self) -> bool:
        """Waits for the first answer only; after that it tells what is known."""
        if not self._asked.wait(self._wait_s):
            self._asked.set()
        return self._up


def _core_midi() -> Service:                         # pragma: no cover (macOS)
    import ctypes as c
    frameworks = "/System/Library/Frameworks/{0}.framework/{0}"
    cf, midi = c.CDLL(frameworks.format("CoreFoundation")), c.CDLL(frameworks.format("CoreMIDI"))
    cf.CFStringCreateWithCString.restype = c.c_void_p
    cf.CFStringCreateWithCString.argtypes = [c.c_void_p, c.c_char_p, c.c_uint32]
    cf.CFRunLoopRunInMode.restype = c.c_int32
    cf.CFRunLoopRunInMode.argtypes = [c.c_void_p, c.c_double, c.c_ubyte]
    midi.MIDIClientCreate.restype = c.c_int32
    midi.MIDIClientCreate.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.POINTER(c.c_uint32)]
    mode = c.c_void_p.in_dll(cf, "kCFRunLoopDefaultMode")
    name = cf.CFStringCreateWithCString(None, b"Helium Studio devices", 0x08000100)      # UTF-8
    client = c.c_uint32(0)

    def turn() -> None:
        if cf.CFRunLoopRunInMode(mode, 1.0, 0) == 1:         # nothing to wait for, so it came back at once
            time.sleep(0.5)

    return Service(lambda: midi.MIDIClientCreate(name, None, None, c.byref(client)), turn)


_service: Service | None = None
_lock = threading.Lock()


def ready() -> bool:
    """True when the MIDI library may be used."""
    global _service
    if sys.platform != "darwin":
        return True
    with _lock:
        if _service is None:
            _service = _core_midi()
    return _service.ready()
