"""Global configuration: audio constants, paths, env keys and persisted user settings."""
from __future__ import annotations

import atexit
import json
import os
import threading
from pathlib import Path

from backend.files import pick_data_dir, write_atomic

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is optional
    load_dotenv = None

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent

if load_dotenv is not None:
    load_dotenv(BACKEND_DIR / ".env")
    load_dotenv(ROOT_DIR / ".env")

# ----------------------------------------------------------------------------- audio
SAMPLE_RATE = 44100
BLOCK_SIZE = 512                # ~11.6 ms
QUEUE_BLOCKS = 3                # pre-rendered blocks buffered ahead of the sound card
QUEUE_BLOCKS_LOW = 1            # the same with "low delay" on
BEATS_PER_BAR = 4

# ----------------------------------------------------------------------------- paths
ASSETS_DIR = ROOT_DIR / "assets"
SOUNDFONT_DIR = ASSETS_DIR / "soundfonts"
# Sessions, recordings, exports and settings: HELIUM_DATA_DIR (tests use a throw-away folder), else
# ./data when it already holds work, else the per-user folder, which outlives a new download
DATA_DIR = pick_data_dir(ROOT_DIR)
SESSIONS_DIR = DATA_DIR / "sessions"
EXPORTS_DIR = DATA_DIR / "exports"
RECORDINGS_DIR = DATA_DIR / "recordings"
SETTINGS_PATH = DATA_DIR / "settings.json"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

for _d in (SOUNDFONT_DIR, SESSIONS_DIR, EXPORTS_DIR, RECORDINGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SYSTEM_SOUNDFONT_DIRS = [
    Path("/usr/share/sounds/sf2"),
    Path("/usr/share/soundfonts"),
    Path("/usr/local/share/soundfonts"),
    Path("/opt/homebrew/share/soundfonts"),
    Path.home() / ".local/share/soundfonts",
]

# ----------------------------------------------------------------------------- AI
HELIUM_MODEL = os.getenv("HELIUM_MODEL", "gemini-helium")
HELIUM_THINKING = os.getenv("HELIUM_THINKING", "low")          # creative composing
HELIUM_THINKING_FAST = os.getenv("HELIUM_THINKING_FAST", "minimal")  # mix / mute edits
HELIUM_TIMEOUT_S = float(os.getenv("HELIUM_TIMEOUT_S", "45"))
# A hummed melody is thought about for much longer than "mute the bass"
HELIUM_AUDIO_TIMEOUT_S = float(os.getenv("HELIUM_AUDIO_TIMEOUT_S", "150"))
# OpenRouter holds back credit for the longest possible reply. Without a limit that is 65,536
# tokens, and keys with little credit are refused. A command needs a few hundred.
HELIUM_MAX_TOKENS = int(os.getenv("HELIUM_MAX_TOKENS", "16000"))
VOICE_CONVERSION_WEBHOOK = os.getenv("VOICE_CONVERSION_WEBHOOK", "")
VOICE_CONVERSION_API_KEY = os.getenv("VOICE_CONVERSION_API_KEY", "")


OPENROUTER_URL = os.getenv("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-helium")


# A key typed into the settings panel. It wins over backend/.env, stays on this machine in a file
# only its owner can read, and is never sent to the browser or written to a log.
KEY_PATH = DATA_DIR / "key.json"
_saved_key: dict | None = None


def saved_key() -> dict:
    """{"provider", "key"} or {}."""
    global _saved_key
    if _saved_key is None:
        try:
            d = json.loads(KEY_PATH.read_text(encoding="utf-8"))
            _saved_key = d if isinstance(d, dict) and d.get("provider") in ("gemini", "openrouter") and d.get("key") else {}
        except (OSError, ValueError):
            _saved_key = {}
    return _saved_key


def key_provider(key: str) -> str:
    """Which service a key is for, from the way it starts ('' = neither)."""
    return "openrouter" if key.startswith("sk-or-") else "gemini" if key.startswith(("AIza", "AQ.")) else ""


def save_key(key: str) -> None:
    """Keep a key ('' forgets it, and backend/.env counts again)."""
    global _saved_key
    if key:
        _saved_key = {"provider": key_provider(key), "key": key}
        write_atomic(KEY_PATH, json.dumps(_saved_key), private=True)
    else:
        _saved_key = {}
        KEY_PATH.unlink(missing_ok=True)


def _key_for(service: str) -> str:
    s = saved_key()
    return s["key"] if s.get("provider") == service else ""


def api_key() -> str:
    """Google AI key (direct Gemini Interactions API)."""
    return _key_for("gemini") or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""


def openrouter_key() -> str:
    return _key_for("openrouter") or os.getenv("OPENROUTER_API_KEY") or ""


def key_source() -> str | None:
    """Where the key in use comes from: 'app' (typed in), 'env' (backend/.env) or None."""
    p = provider()
    return None if not p else "app" if saved_key().get("provider") == p else "env"


def provider() -> str:
    """Which service runs Helium: 'gemini' (Google direct), 'openrouter', or '' (no key).
    HELIUM_PROVIDER forces one; otherwise a key typed into the settings wins, then a Google key,
    then an OpenRouter key."""
    want = (os.getenv("HELIUM_PROVIDER") or "auto").strip().lower()
    if want in ("none", "off"):                      # run without the model (tests, offline use)
        return ""
    if want == "openrouter":
        return "openrouter" if openrouter_key() else ""
    if want == "gemini":
        return "gemini" if api_key() else ""
    if saved_key():
        return saved_key()["provider"]
    if api_key():
        return "gemini"
    return "openrouter" if openrouter_key() else ""


def model_name() -> str:
    return OPENROUTER_MODEL if provider() == "openrouter" else HELIUM_MODEL


# ----------------------------------------------------------------------------- server
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
TELEMETRY_HZ = 30


def allowed_hosts() -> frozenset[str] | None:
    """Host names the server answers to, or None for any.

    The studio has no login: it trusts whoever can reach it. On the default loopback address
    that must not include a web page on some other site, which can make the browser connect
    to 127.0.0.1 on its behalf. So requests whose Host or Origin names anything but this
    machine are refused (backend.main.LocalOnly). HELIUM_ALLOWED_HOSTS adds names
    (comma separated); "*" or binding to all interfaces switches the check off."""
    extra = {h.strip().lower() for h in (os.getenv("HELIUM_ALLOWED_HOSTS") or "").split(",") if h.strip()}
    if "*" in extra or HOST in ("0.0.0.0", "::"):
        return None
    return frozenset({"127.0.0.1", "localhost", "::1", HOST.lower()} | extra)

# ----------------------------------------------------------------------------- PTT
PTT_DUCK_DB = -10.0             # how far the loop steps back while you talk or sing into it
TALK_MAX_S = 60.0               # the longest recording one press of the talk button can make
PTT_SAMPLE_RATE = 16000         # voice commands are sent to Helium as 16 kHz mono WAV


def find_soundfont() -> Path | None:
    """First .sf2 in assets/soundfonts (largest wins), else a system-wide one."""
    env = os.getenv("SOUNDFONT")
    if env and Path(env).is_file():
        return Path(env)
    local = sorted(SOUNDFONT_DIR.glob("*.sf2"), key=lambda p: p.stat().st_size, reverse=True)
    if local:
        return local[0]
    for d in SYSTEM_SOUNDFONT_DIRS:
        if d.is_dir():
            found = sorted(
                (p for p in d.glob("*.sf2") if p.exists()),
                key=lambda p: p.stat().st_size,
                reverse=True,
            )
            if found:
                return found[0].resolve()
    return None


LATENCY_DEFAULT_MS = 60.0       # used when nobody has measured the delay and the devices do not say


class Settings:
    """Small persisted key/value store for things the user tunes once (latency, devices)."""

    DEFAULTS: dict = {
        "latency_ms": float(os.getenv("LATENCY_MS") or LATENCY_DEFAULT_MS),
        "mic_source": os.getenv("MIC_SOURCE", "auto"),      # auto | studio | browser
        "output_device": os.getenv("AUDIO_OUTPUT_DEVICE") or None,
        "input_device": os.getenv("AUDIO_INPUT_DEVICE") or None,
        "master_gain": 0.9,
        "count_in_bars": 1,
        "launch_bars": 1,                                   # scenes come in on the next multiple of this many bars
        "low_delay": False,                                 # fewer waiting blocks: for playing a keyboard
        "latencies": {},                                    # the same per microphone and output: {path: ms}
        "calibrated_for": None,                             # the mic and speakers latency_ms was measured or set for
        "midi_map": {},                                     # what the knobs and pads of a controller do
    }

    def __init__(self, path: Path = SETTINGS_PATH):
        self._path = path
        self._lock = threading.Lock()
        self._data = dict(self.DEFAULTS)
        self._timer: threading.Timer | None = None
        atexit.register(self.flush)
        if path.is_file():
            try:
                self._data.update(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass

    def get(self, key: str):
        with self._lock:
            return self._data.get(key, self.DEFAULTS.get(key))

    def set(self, key: str, value) -> None:
        with self._lock:
            self._data[key] = value
            if self._timer is None:              # a fader sends many values: write once, a moment later
                self._timer = threading.Timer(0.5, self.flush)
                self._timer.daemon = True
                self._timer.start()

    def flush(self) -> None:
        with self._lock:
            if self._timer is None:
                return
            self._timer.cancel()
            self._timer = None
            try:
                write_atomic(self._path, json.dumps(self._data, indent=2))
            except OSError:
                pass

    def all(self) -> dict:
        with self._lock:
            return dict(self._data)


settings = Settings()
