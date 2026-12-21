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
cd "$(dirname "$(readlink -f "$0")")"

if [ ! -x .venv/bin/python ]; then
  echo "Setting up the Python environment (one time, a few minutes)…"
  if command -v uv >/dev/null; then
    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python -r backend/requirements.txt
  elif command -v python3 >/dev/null && python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r backend/requirements.txt
  else
    echo "Python 3.11 or newer is needed. Install it, or install uv (https://docs.astral.sh/uv/), which fetches it for you." >&2
    exit 1
  fi
  # The two system libraries pip cannot bring along. The studio starts without them, with less.
  .venv/bin/python - <<'PY' || true
try:
    import sounddevice  # noqa: F401
except Exception:
    print("\nNote: PortAudio was not found, so there will be no sound output."
          "\n      Debian/Ubuntu: sudo apt install libportaudio2      macOS: brew install portaudio\n")
try:
    import fluidsynth  # noqa: F401
except Exception:
    print("\nNote: FluidSynth was not found, so the sampled instruments are off (the synthesised ones work)."
          "\n      Debian/Ubuntu: sudo apt install libfluidsynth3     macOS: brew install fluid-synth\n")
PY
fi

if [ ! -f frontend/dist/index.html ]; then
  if ! command -v node >/dev/null; then
    echo "Node.js (20.19 or newer) is needed once, to build the UI: https://nodejs.org" >&2
    exit 1
  fi
  echo "Building the UI (one time)…"
  if command -v pnpm >/dev/null; then
    (cd frontend && pnpm install && pnpm build)
  else
    (cd frontend && npm install && npm run build)
  fi
fi

if [ -z "${HELIUM_NO_FETCH:-}" ] && ! ls assets/soundfonts/*.sf2 >/dev/null 2>&1; then
  echo "Fetching the sampled instruments (one time)…"
  .venv/bin/python -m scripts.fetch_sounds generaluser \
    || echo "Could not fetch them now. The synthesised sounds work without; it is tried again at the next start."
fi

if [ ! -f backend/.env ]; then
  cp backend/.env.example backend/.env
  echo "Created backend/.env. Add OPENROUTER_API_KEY or GEMINI_API_KEY there to talk to Helium; everything else works without."
fi

URL="http://${HOST:-127.0.0.1}:${PORT:-8000}"
if [ -z "${HELIUM_NO_BROWSER:-}" ]; then
  OPENER="$(command -v xdg-open || command -v open || true)"
  if [ -n "$OPENER" ]; then
    (sleep 3; "$OPENER" "$URL" >/dev/null 2>&1 || true) &
  fi
fi
exec .venv/bin/python -m backend.main
