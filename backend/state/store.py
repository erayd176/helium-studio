"""Thread-safe song state with undo/redo and JSON sessions.

All mutations go through `commit()`: it snapshots the previous state for undo, bumps the
revision and notifies listeners (the audio engine's `sync` and the WebSocket broadcast).
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable

from backend.config import SESSIONS_DIR
from backend.state.models import SongState

log = logging.getLogger("helium.store")
AUTOSAVE = "_autosave"
MAX_UNDO = 80


def _safe_name(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9 _\-]+", "", (name or "").strip())[:60].strip()
    return name or time.strftime("session-%Y%m%d-%H%M%S")


class StateStore:
    def __init__(self, sessions_dir: Path = SESSIONS_DIR, autosave: bool = True,
                 describe: Callable[[SongState, SongState], str] | None = None):
        self._lock = threading.RLock()
        self._song = SongState()
        # undo: the state BEFORE each change; redo: the state AFTER each undone change.
        # Every entry carries what the history shows: label, detail, source, t.
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._listeners: list[Callable[[SongState], None]] = []
        self._describe = describe
        self.rev = 0
        self.dir = sessions_dir
        self._autosave = autosave
        self._save_timer: threading.Timer | None = None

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
        """A private deep copy that the caller may mutate and pass back to commit()."""
        with self._lock:
            return self._song.model_copy(deep=True)

    @property
    def song(self) -> SongState:
        """The live state. Treat as read-only."""
        return self._song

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
            new = SongState.model_validate(new.model_dump())
            old = self._song
            old_json = old.model_dump_json()
            if undoable and new.model_dump_json() != old_json:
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
                    self._undo.append({"label": label or "edit", "detail": detail, "source": source, "t": time.time(),
                                       "json": old_json, "coalesce": coalesce, "mono": now})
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
        dst.append({**e, "json": self._song.model_dump_json(), "coalesce": None, "mono": time.monotonic()})
        restored = SongState.model_validate_json(e["json"])
        restored.playing = self._song.playing              # undo never touches the transport
        self._song = restored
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
        with self._lock:
            data = self._song.model_dump()
        data["playing"] = False
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        return name

    def load(self, name: str) -> bool:
        path = self.dir / f"{_safe_name(name)}.json"
        if not path.is_file():
            return False
        try:
            song = SongState.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("could not load session %s: %s", name, e)
            return False
        song.playing = False
        self.commit(song, label=f"Loaded “{name}”", source="system")
        return True

    def new_session(self) -> None:
        self.commit(SongState(), label="New session", source="system")

    def restore_autosave(self) -> bool:
        path = self.dir / f"{AUTOSAVE}.json"
        if not path.is_file():
            return False
        try:
            song = SongState.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return False
        song.playing = False
        with self._lock:
            self._song = song
            self.rev += 1
        return True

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
            with self._lock:
                data = self._song.model_dump()
            data["playing"] = False
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"{AUTOSAVE}.json").write_text(json.dumps(data), encoding="utf-8")
        except Exception:  # pragma: no cover
            log.exception("autosave failed")
