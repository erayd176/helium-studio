"""Safe file writes and the place where the user's work lives."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path


def write_atomic(path: Path, text: str, private: bool = False) -> None:
    """Write a text file so that a crash or a full disk leaves the old one, never half of a new
    one. `private` makes it readable by its owner only (Windows ignores that)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def user_data_dir() -> Path:
    """The per-user folder this system keeps application data in."""
    if sys.platform == "win32":
        base = os.getenv("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "Helium Studio"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Helium Studio"
    base = os.getenv("XDG_DATA_HOME")
    return (Path(base) if base and Path(base).is_absolute() else Path.home() / ".local" / "share") / "helium-studio"


def has_work(folder: Path) -> bool:
    """Whether a data folder holds anything (empty folders and dot files do not count)."""
    try:
        return any(p.is_file() and not p.name.startswith(".") for p in folder.rglob("*"))
    except OSError:
        return False


def pick_data_dir(app_dir: Path) -> Path:
    """Where sessions, takes, exports and settings go.

    HELIUM_DATA_DIR wins. A `data` folder inside the app that already holds work stays in use, so
    nobody's sessions move. Everyone else gets the per-user folder, which a new download of the
    app finds again."""
    env = (os.getenv("HELIUM_DATA_DIR") or "").strip()
    if env:
        return Path(env).expanduser()
    local = app_dir / "data"
    if has_work(local):
        return local
    folder = user_data_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if os.access(folder, os.W_OK):
            return folder
    except OSError:
        pass
    return local
