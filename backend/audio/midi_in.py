"""MIDI controllers and keyboards: whatever is plugged in, whenever it is plugged in.

Knobs, faders and pads are taught ("learn": click a control on screen, move one on the box), and a
taught control is never a note. Everything else that is played goes to the armed track and is
heard as soon as the engine can. The last bars that were played can be kept as notes."""
from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Callable

from backend.audio import midi_system
from backend.audio.instruments.midi_out import PORT_NAME
from backend.config import BEATS_PER_BAR, settings

log = logging.getLogger("helium.midi")
POLL_S = 2.0
FADER_TOP = 1.2                     # gain at the top of a hardware fader, as on screen
# our own port, the loopback it uses on Windows, and the system's patch bay
_IGNORE = (PORT_NAME.lower(), "midi through", "loopmidi")
TARGETS = ("fader", "mute", "solo", "scene", "master", "play", "record", "talk", "metronome")


def valid_target(t: str) -> bool:
    name, _, n = str(t).partition(":")
    if name not in TARGETS:
        return False
    return n.isdigit() and 1 <= int(n) <= 32 if name in ("fader", "mute", "solo", "scene") else n == ""


class MidiIn:
    """`act(target, value 0..1, pressed)` does what a taught control asks for. `play(on, pitch, vel)`
    gets the notes. `changed()` is called when the devices, the map or the learn state change."""

    def __init__(self, act: Callable[[str, float, bool], None], play: Callable[[bool, int, int], None],
                 changed: Callable[[], None], value_of: Callable[[str], float | None]):
        self._act, self._play, self._changed, self._value_of = act, play, changed, value_of
        self.map: dict[str, str] = {k: t for k, t in dict(settings.get("midi_map") or {}).items() if valid_target(t)}
        self.learning: str | None = None
        self.error: str | None = None
        self._ports: dict[str, object] = {}
        self._alive = False
        self._lock = threading.RLock()
        self._moves: dict[str, float] = {}           # newest value of each moving fader
        self._wake = threading.Event()
        self._grip: dict[str, tuple[float, bool]] = {}      # fader -> (last value, has it picked the level up)
        self._sent: dict[str, float] = {}
        self._pedal = False
        self._held: set[int] = set()                 # keys that are down
        self._ringing: set[int] = set()              # released, but the pedal holds them

    # ---- devices
    def start(self) -> None:
        self._alive = True
        threading.Thread(target=self._watch, name="helium-midi-in", daemon=True).start()
        threading.Thread(target=self._ride, name="helium-midi-faders", daemon=True).start()

    def stop(self) -> None:
        self._alive = False
        self._wake.set()
        with self._lock:
            ports, self._ports = self._ports, {}
        for p in ports.values():
            self._close(p)

    @staticmethod
    def _close(p) -> None:
        try:
            p.close()
        except Exception:  # pragma: no cover
            pass

    @property
    def inputs(self) -> list[str]:
        return sorted(self._ports)

    def scan(self) -> None:
        """Open what has been plugged in, let go of what has been pulled out."""
        if not midi_system.ready():
            raise RuntimeError(midi_system.NOT_READY)
        import mido
        # one that is just being pulled out can be listed without a name
        names = [n for n in dict.fromkeys(mido.get_input_names()) if n and not any(w in n.lower() for w in _IGNORE)]
        with self._lock:
            gone = [n for n in self._ports if n not in names]
            new = [n for n in names if n not in self._ports]
            for n in gone:
                self._close(self._ports.pop(n))
            for n in new:
                try:
                    self._ports[n] = mido.open_input(n, callback=self.message)
                    log.info("MIDI in: %s", n)
                except Exception as e:
                    log.warning("could not open MIDI input %s: %s", n, e)
        if gone:
            self.release_all()
        if gone or any(n in self._ports for n in new):
            self._changed()

    def _watch(self) -> None:
        while self._alive:
            try:
                self.scan()
                self.error = None
            except Exception as e:                    # no MIDI on this system: look again now and then
                if self.error is None:
                    log.info("no MIDI input: %s", e)
                self.error = str(e)
                time.sleep(10 * POLL_S)
            time.sleep(POLL_S)

    # ---- learning
    def learn(self, target: str | None) -> None:
        self.learning = target if target and valid_target(target) else None
        self._changed()

    def forget(self, target: str) -> None:
        self.map = {k: t for k, t in self.map.items() if t != target}
        settings.set("midi_map", self.map)
        self._changed()

    def _teach(self, key: str) -> None:
        target, self.learning = self.learning, None
        self.map = {**{k: t for k, t in self.map.items() if t != target}, key: target}
        settings.set("midi_map", self.map)
        self._grip.pop(target, None)
        log.info("MIDI %s -> %s", key, target)
        self._changed()

    # ---- messages (called on the driver's thread)
    def message(self, m) -> None:
        try:
            self._message(m)
        except Exception:
            log.exception("MIDI message failed: %s", m)

    def _message(self, m) -> None:
        if m.type == "control_change":
            key, value = f"cc:{m.channel}:{m.control}", m.value / 127.0
        elif m.type in ("note_on", "note_off"):
            key, value = f"note:{m.channel}:{m.note}", (m.velocity if m.type == "note_on" else 0) / 127.0
        elif m.type == "program_change":
            key, value = f"pc:{m.channel}:{m.program}", 1.0
        else:
            return
        if self.learning and value > 0:
            self._teach(key)
            return
        target = self.map.get(key)
        if target is not None:
            if target.startswith("fader") or target == "master":
                if m.type == "control_change":
                    self._moves[target] = value
                    self._wake.set()
            else:                                    # a button: pads send notes, others 127 and 0
                self._act(target, value, value >= 0.5 if m.type == "control_change" else value > 0)
            return
        if m.type == "note_on" and m.velocity > 0:
            self._ringing.discard(m.note)
            self._held.add(m.note)
            self._play(True, m.note, m.velocity)
        elif m.type in ("note_on", "note_off"):
            self._held.discard(m.note)
            if self._pedal:
                self._ringing.add(m.note)
            else:
                self._play(False, m.note, 0)
        elif m.type == "control_change" and m.control == 64:
            self._pedal = value >= 0.5
            if not self._pedal:
                ringing, self._ringing = self._ringing, set()
                for p in ringing:
                    self._play(False, p, 0)
        elif m.type == "control_change" and m.control in (120, 123):
            self.release_all()

    def release_all(self) -> None:
        held, self._held, self._ringing, self._pedal = self._held | self._ringing, set(), set(), False
        for p in held:
            self._play(False, p, 0)

    # ---- faders: only the newest position counts, and a fader first has to meet the level on
    #      screen before it moves it, so touching one never makes the sound jump
    def _ride(self) -> None:
        while self._alive:
            self._wake.wait()
            self._wake.clear()
            self.ride()
            time.sleep(0.025)

    def ride(self) -> None:
        moves, self._moves = self._moves, {}
        for target, v in moves.items():
            now = self._value_of(target)
            if now is None:
                continue
            last, on = self._grip.get(target, (v, False))
            if on and abs(now - self._sent.get(target, now)) > 0.02:
                on = False                           # moved on screen or by a scene since
            if not on:
                on = abs(v - now) <= 0.04 or (last - now) * (v - now) < 0
            self._grip[target] = (v, on)
            if on:
                self._sent[target] = v
                self._act(target, v, True)

    def state(self) -> dict:
        return {"inputs": self.inputs, "map": self.map, "learning": self.learning}


class Played:
    """The last notes played by hand, on the beat they were heard on."""

    def __init__(self):
        self.notes: collections.deque = collections.deque(maxlen=2000)     # [track, pitch, vel, beat on, beat off]
        self._open: dict[tuple[str, int], list] = {}

    def on(self, track: str, pitch: int, vel: int, beat: float) -> None:
        self.off(track, pitch, beat)
        n = [track, pitch, vel, beat, None]
        self._open[(track, pitch)] = n
        self.notes.append(n)

    def off(self, track: str, pitch: int, beat: float) -> None:
        n = self._open.pop((track, pitch), None)
        if n is not None:
            n[4] = beat

    def clear(self) -> None:
        self.notes.clear()
        self._open.clear()

    def last_pass(self, track: str, bars: int, now: float, grid: float = 0.25) -> list[dict]:
        """What was played on a track in the last `bars` bars, folded onto the loop."""
        total = bars * float(BEATS_PER_BAR)
        out = []
        for tid, pitch, vel, a, b in list(self.notes):
            if tid != track or a < now - total or a > now + 1:
                continue
            length = max(grid / 2 if grid else 0.05, (b if b is not None else now) - a)
            on = round(a / grid) * grid if grid else a
            out.append({"beat": round(on % total, 4), "duration": round(min(length, total), 4), "pitch": pitch, "velocity": vel})
        return sorted(out, key=lambda n: (n["beat"], n["pitch"]))
