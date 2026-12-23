"""Thread-safe song state with undo/redo and JSON sessions.

All mutations go through `commit()`: it keeps the previous state for undo, bumps the
revision and notifies listeners (the audio engine's `sync` and the WebSocket broadcast).

A committed state is never changed again, so states share what did not change: a fader move on
a song with 16-bar parts and eight scenes copies a few small objects, not thousands of notes.
Note lists are the shared part. Replace them (`track.notes = [...]`), never edit one in place.
"""
from __future__ import annotations

import copy
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable

from backend import config
from backend.config import SESSIONS_DIR
from backend.files import write_atomic
from backend.state.models import NoteEvent, Scene, SceneClip, SongState, Track

log = logging.getLogger("helium.store")
AUTOSAVE = "_autosave"
MAX_UNDO = 80


def _safe_name(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9 _\-]+", "", (name or "").strip())[:60].strip()
    return name or time.strftime("session-%Y%m%d-%H%M%S")


def _copy_track(t: Track) -> Track:
    new = t.model_copy()
    new.patch = t.patch.model_copy(update={"params": dict(t.patch.params)})
    new.fx = t.fx.model_copy()
    if t.vocal is not None:
        new.vocal = t.vocal.model_copy(update={"add_harmonies": list(t.vocal.add_harmonies)})
    if t.hum is not None:
        new.hum = t.hum.model_copy()
    if t.gen is not None:
        new.gen = copy.deepcopy(t.gen)
    return new


def _copy_scene(sc: Scene) -> Scene:
    clips = {tid: c.model_copy(update={"gen": copy.deepcopy(c.gen)}) for tid, c in sc.clips.items()}
    prog = None if sc.progression is None else [s.model_copy() for s in sc.progression]
    return sc.model_copy(update={"clips": clips, "progression": prog})


def working_copy(song: SongState) -> SongState:
    """A copy to edit: everything is private to it except the note lists, which are shared."""
    return song.model_copy(update={
        "progression": [s.model_copy() for s in song.progression],
        "tracks": {tid: _copy_track(t) for tid, t in song.tracks.items()},
        "scenes": {slot: _copy_scene(sc) for slot, sc in song.scenes.items()},
    })


class _Notes:
    """Validates note lists once each. A list that the old state already holds is known to be
    good and stays the same object, and so does one that a track and a scene have in common."""

    def __init__(self, old: SongState):
        self.known: dict[int, list[NoteEvent]] = {}
        for t in old.tracks.values():
            self.known[id(t.notes)] = t.notes
        for sc in old.scenes.values():
            for c in sc.clips.values():
                self.known[id(c.notes)] = c.notes

    def check(self, notes: list, *same_as: list | None) -> list[NoteEvent]:
        hit = self.known.get(id(notes))
        if hit is None:
            hit = [NoteEvent.model_validate(n.__dict__ if isinstance(n, NoteEvent) else n) for n in notes]
            for other in same_as:                    # rewritten, but note for note what it was
                if other is not None and hit == other:
                    hit = other
                    break
            self.known[id(notes)] = self.known[id(hit)] = hit
        return hit


def _validated(new: SongState, old: SongState) -> SongState:
    """`new` with every value checked and clamped, sharing all that equals `old`."""
    notes = _Notes(old)
    keep = [t.notes for t in new.tracks.values()]    # ids stay unique while these are alive
    keep += [c.notes for sc in new.scenes.values() for c in sc.clips.values()]
    tracks: dict[str, Track] = {}
    for tid, t in new.tracks.items():
        was = old.tracks.get(tid)
        checked = Track.model_validate({**t.model_dump(exclude={"notes"}), "notes": []})
        checked.notes = notes.check(t.notes, was.notes if was is not None else None)
        tracks[tid] = was if was is not None and was == checked else checked
    scenes: dict[str, Scene] = {}
    for slot, sc in new.scenes.items():
        was_sc = old.scenes.get(slot)
        clips: dict[str, SceneClip] = {}
        for tid, c in sc.clips.items():
            was_c = was_sc.clips.get(tid) if was_sc is not None else None
            cc = SceneClip.model_validate({**c.model_dump(exclude={"notes"}), "notes": []})
            cc.notes = notes.check(c.notes, was_c.notes if was_c is not None else None)
            clips[tid] = was_c if was_c is not None and was_c == cc else cc
        head = Scene.model_validate({**sc.model_dump(exclude={"clips"}), "clips": {}})
        head.clips = clips
        scenes[slot] = was_sc if was_sc is not None and was_sc == head else head
    out = SongState.model_validate({**new.model_dump(exclude={"tracks", "scenes"}), "tracks": {}, "scenes": {}})
    out.tracks, out.scenes = tracks, scenes
    del keep
    return out


def _relink(song: SongState) -> None:
    """Find takes again after the data folder moved: a session names them by full path. A path that
    is gone is looked up by file name among the recordings."""
    def find(path: str | None) -> str | None:
        if not path or Path(path).is_file():
            return path
        here = config.RECORDINGS_DIR / re.split(r"[\\/]", path)[-1]
        return str(here) if here.is_file() else path

    for t in song.tracks.values():
        t.audio_clip_path, t.raw_clip_path = find(t.audio_clip_path), find(t.raw_clip_path)
        t.sample_path = find(t.sample_path)
        if t.take is not None:
            t.take = t.take.model_copy(update={"path": find(t.take.path)})


class StateStore:
    def __init__(self, sessions_dir: Path = SESSIONS_DIR, autosave: bool = True,
                 describe: Callable[[SongState, SongState], str] | None = None):
        self._lock = threading.RLock()
        self._song = SongState()
        # undo: the state BEFORE each change; redo: the state AFTER each undone change.
        # Every entry carries what the history shows: label, detail, source, t.
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._steps = 0
        self._listeners: list[Callable[[SongState], None]] = []
        self._describe = describe
        self.rev = 0
        self.dir = sessions_dir
        self._autosave = autosave
        self._save_timer: threading.Timer | None = None
        self._save_lock = threading.Lock()
        self.notice: str | None = None               # something the user should know after a start

    # -- observers -----------------------------------------------------------------
    def subscribe(self, fn: Callable[[SongState], None]) -> None:
        self._listeners.append(fn)

    def _notify(self, song: SongState) -> None:
        for fn in list(self._listeners):
            try:
                fn(song)
            except Exception:
                log.exception("state listener failed")
        self._schedule_autosave()

    # -- access --------------------------------------------------------------------
    def get(self) -> SongState:
        """A copy that the caller may change and pass back to commit(). Its note lists are the
        live ones: assign a new list to `track.notes`, do not edit the notes themselves."""
        return working_copy(self._song)

    @property
    def song(self) -> SongState:
        """The live state. Treat as read-only."""
        return self._song

    @property
    def top(self) -> int:
        """The number of the newest undo step (0 = there is none)."""
        return self._undo[-1]["n"] if self._undo else 0

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def history(self) -> dict:
        """The undo timeline (wire format: HistoryMsg). entries[:index] are applied."""
        with self._lock:
            keys = ("label", "detail", "source", "t")
            entries = [{k: e[k] for k in keys} for e in self._undo] + [{k: e[k] for k in keys} for e in reversed(self._redo)]
            return {"type": "history", "entries": entries, "index": len(self._undo)}

    # -- mutation ------------------------------------------------------------------
    def commit(self, new: SongState, label: str = "", undoable: bool = True, coalesce: str | None = None,
               source: str = "ui") -> SongState:
        """Install `new` as the current state. `coalesce` merges rapid repeats of the same
        kind of edit (a fader drag) into a single undo step."""
        with self._lock:
            old = self._song
            new = _validated(new, old)
            if undoable and new != old:
                now = time.monotonic()
                last = self._undo[-1] if self._undo else None
                window = 1.5 if (coalesce or '').startswith('mix:') else 900.0
                if coalesce and last and last["coalesce"] == coalesce and now - last["mono"] < window:
                    last["mono"] = now
                else:
                    detail = ""
                    if self._describe is not None:
                        try:
                            detail = self._describe(old, new)
                        except Exception:  # pragma: no cover
                            log.exception("could not describe the change")
                    self._steps += 1
                    self._undo.append({"n": self._steps, "label": label or "edit", "detail": detail, "source": source, "t": time.time(),
                                       "song": old, "coalesce": coalesce, "mono": now})
                    del self._undo[:-MAX_UNDO]
                self._redo.clear()
            self._song = new
            self.rev += 1
            song = new
        self._notify(song)
        return song

    def _step(self, back: bool) -> str | None:
        """One undo (back) or redo step, without telling anyone yet. Call with the lock held."""
        src, dst = (self._undo, self._redo) if back else (self._redo, self._undo)
        if not src:
            return None
        e = src.pop()
        dst.append({**e, "song": self._song, "coalesce": None, "mono": time.monotonic()})
        # undo never touches the transport
        self._song = e["song"].model_copy(update={"playing": self._song.playing})
        self.rev += 1
        return e["label"]

    def undo(self) -> str | None:
        with self._lock:
            label = self._step(True)
            song = self._song
        if label is None:
            return None
        self._notify(song)
        return label or "last change"

    def redo(self) -> str | None:
        with self._lock:
            label = self._step(False)
            song = self._song
        if label is None:
            return None
        self._notify(song)
        return label or "change"

    def jump(self, index: int) -> int:
        """Go to a point of the history: undo or redo until `index` entries are applied.
        One notification for the whole jump. Returns the number of steps taken."""
        with self._lock:
            index = max(0, min(len(self._undo) + len(self._redo), int(index)))
            steps = 0
            while len(self._undo) > index and self._step(True) is not None:
                steps += 1
            while len(self._undo) < index and self._step(False) is not None:
                steps += 1
            song = self._song
        if steps:
            self._notify(song)
        return steps

    # -- sessions ------------------------------------------------------------------
    def list_sessions(self) -> list[str]:
        files = sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [p.stem for p in files if p.stem != AUTOSAVE]

    def save(self, name: str | None = None) -> str:
        name = _safe_name(name or "")
        write_atomic(self.dir / f"{name}.json", self._stopped(self._song).model_dump_json(indent=1))
        return name

    @staticmethod
    def _stopped(song: SongState) -> SongState:
        return song.model_copy(update={"playing": False})

    @classmethod
    def _read(cls, path: Path) -> SongState:
        song = SongState.model_validate_json(path.read_text(encoding="utf-8"))
        _relink(song)
        return cls._stopped(song)

    def load(self, name: str) -> bool:
        path = self.dir / f"{_safe_name(name)}.json"
        if not path.is_file():
            return False
        try:
            song = self._read(path)
        except Exception as e:
            log.warning("could not load session %s: %s", name, e)
            return False
        self.commit(song, label=f"Loaded “{name}”", source="system")
        return True

    def new_session(self) -> None:
        self.commit(SongState(), label="New session", source="system")

    def restore_autosave(self) -> bool:
        """Bring back the last loop. An autosave that cannot be read is put aside, never
        overwritten, and the one from the run before takes its place. `self.notice` then holds a
        line for the user."""
        path, backup = self.dir / f"{AUTOSAVE}.json", self.dir / f"{AUTOSAVE}.bak"
        self.notice = None
        for candidate in (path, backup):
            if not candidate.is_file():
                continue
            try:
                song = self._read(candidate)
            except Exception as e:
                log.warning("could not read %s: %s", candidate.name, e)
                aside = self.dir / f"{candidate.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
                try:
                    candidate.replace(aside)
                except OSError:  # pragma: no cover
                    pass
                self.notice = f"The last loop could not be read. The file is kept as {aside.name} in {self.dir}."
                continue
            if candidate is backup:
                self.notice = "The last loop could not be read, so this is the one from the run before." if self.notice else None
            else:
                try:
                    write_atomic(backup, song.model_dump_json())
                except OSError:  # pragma: no cover
                    log.warning("could not write the autosave backup")
            with self._lock:
                self._song = song
                self.rev += 1
            return True
        return False

    def _schedule_autosave(self) -> None:
        if not self._autosave:
            return
        with self._lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
            self._save_timer = threading.Timer(2.0, self._write_autosave)
            self._save_timer.daemon = True
            self._save_timer.start()

    def _write_autosave(self) -> None:
        if not self._autosave:              # test rigs and offline renders never touch the saved session
            return
        try:
            with self._save_lock:
                write_atomic(self.dir / f"{AUTOSAVE}.json", self._stopped(self._song).model_dump_json())
        except Exception:  # pragma: no cover
            log.exception("autosave failed")
