#!/usr/bin/env bash
# Start Helium Studio on http://127.0.0.1:8000
#
# The first run sets things up: a Python environment in .venv, the built UI in frontend/dist
# and the sampled instruments in assets/soundfonts (GeneralUser GS, 32 MB). Later runs only
# start the server.
#
#   HELIUM_NO_BROWSER=1 ./run.sh    do not open a browser tab
#   HELIUM_NO_FETCH=1 ./run.sh      do not download the sampled instruments
#   PORT=8010 ./run.sh              another port
set -euo pipefail
cd "$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")"      # macOS before 12.3 has no readlink -f
MAC=""; [ "$(uname -s)" = Darwin ] && MAC=1

if [ ! -x .venv/bin/python ]; then
  if [ -n "$MAC" ]; then
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != 1 ]; then
      echo "Helium Studio needs a Mac with Apple Silicon (M1 or newer): Numba no longer supports Intel Macs." >&2
      exit 1
    fi
    export UV_PYTHON_PREFERENCE=only-managed
  fi
  # python-rtmidi has ready-made builds for Python 3.11 and 3.12 only. Without one of those, uv brings 3.11.
  if ! command -v uv >/dev/null \
     && { [ -n "$MAC" ] || ! python3 -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 11), (3, 12)))' 2>/dev/null; }; then
    export UV_INSTALL_DIR="$PWD/.uv" UV_NO_MODIFY_PATH=1         # into this folder only
    if [ ! -x .uv/uv ] && ! curl -LsSf https://astral.sh/uv/install.sh | sh; then
      echo "Could not fetch uv, which installs the right Python. Install it yourself (https://docs.astral.sh/uv/) and start again." >&2
      exit 1
    fi
    PATH="$UV_INSTALL_DIR:$PATH"
  fi
  echo "Setting up the Python environment (one time, a few minutes)…"
  # an interrupted setup must not look finished at the next start
  [ -e .venv ] || trap 'rm -rf .venv; echo "The setup did not finish. Start again to retry." >&2' EXIT
  if command -v uv >/dev/null; then
    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python -r backend/requirements.lock
  else
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r backend/requirements.lock
  fi
  trap - EXIT
  if [ -n "$MAC" ] && [ ! -e /opt/homebrew/lib/libfluidsynth.dylib ]; then
    BREW="$(command -v brew || echo /opt/homebrew/bin/brew)"
    if [ -x "$BREW" ]; then
      echo "Installing FluidSynth with Homebrew, for the sampled instruments (one time)…"
      "$BREW" install fluid-synth || true
    fi
  fi
  # The two system libraries pip cannot bring along. The studio starts without them, with less.
  .venv/bin/python - <<'PY' || true
try:
    import sounddevice  # noqa: F401
except Exception:
    print("\nNote: PortAudio was not found, so there will be no sound output."
          "\n      Debian/Ubuntu: sudo apt install libportaudio2\n")
from backend.audio.instruments import sf2_engine
if sf2_engine._module() is None:
    print("\nNote: FluidSynth was not found, so the sampled instruments are off (the synthesised ones work)."
          "\n      Debian/Ubuntu: sudo apt install libfluidsynth3"
          "\n      macOS: install Homebrew (https://brew.sh), then: brew install fluid-synth\n")
PY
fi

BUILD_UI=""
if [ ! -f frontend/dist/index.html ]; then
  if ! command -v node >/dev/null; then
    echo "Node.js (20.19 or newer) is needed once, to build the UI: https://nodejs.org" >&2
    exit 1
  fi
  BUILD_UI=1
  echo "Building the UI (one time)…"
elif [ -e .git ] && [ -n "$(find frontend/src frontend/index.html frontend/package.json -newer frontend/dist/index.html | head -n 1)" ]; then
  # a git clone that was updated: the built UI is older than its source
  if command -v node >/dev/null; then
    BUILD_UI=1
    echo "Building the UI again, it has changed…"
  else
    echo "Note: the UI is from an older version. Install Node.js (https://nodejs.org) to have it rebuilt."
  fi
fi
if [ -n "$BUILD_UI" ]; then
  if command -v pnpm >/dev/null; then TOOL=pnpm; else TOOL=npm; fi
  if ! (cd frontend && "$TOOL" install && "$TOOL" run build); then
    [ -f frontend/dist/index.html ] || exit 1
    echo "The UI could not be built (see above). Starting with the older one."
  fi
fi

if [ -z "${HELIUM_NO_FETCH:-}" ] && ! ls assets/soundfonts/*.sf2 >/dev/null 2>&1; then
  echo "Fetching the sampled instruments (one time)…"
  .venv/bin/python -m scripts.fetch_sounds generaluser \
    || echo "Could not fetch them now. The synthesised sounds work without; it is tried again at the next start."
fi

if [ ! -f backend/.env ]; then
  cp backend/.env.example backend/.env
  echo "Created backend/.env for settings. To talk to Helium, paste a model key into the start screen; everything else works without."
fi

URL="http://${HOST:-127.0.0.1}:${PORT:-8000}"
if [ -z "${HELIUM_NO_BROWSER:-}" ]; then
  OPENER="$(command -v xdg-open || command -v open || true)"
  if [ -n "$OPENER" ]; then
    if [ -n "$MAC" ]; then                           # the first start compiles the audio code, so wait for it
      (for _ in $(seq 180); do curl -fs -m 2 "$URL/api/health" >/dev/null 2>&1 && break; sleep 1; done
       "$OPENER" "$URL" >/dev/null 2>&1 || true) &
    else
      (sleep 3; "$OPENER" "$URL" >/dev/null 2>&1 || true) &
    fi
  fi
fi
exec .venv/bin/python -m backend.main
