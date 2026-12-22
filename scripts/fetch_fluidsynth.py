"""Windows only: put FluidSynth, which plays the sampled instruments, into assets/bin/fluidsynth.

    python -m scripts.fetch_fluidsynth

pip does not bring the library along. This takes the FluidSynth project's own Windows build from
GitHub, checks it against the checksum below and unpacks the DLLs. Nothing is installed system-wide.
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

DEST = Path(__file__).resolve().parent.parent / "assets" / "bin" / "fluidsynth"
URL = "https://github.com/FluidSynth/fluidsynth/releases/download/v2.6.4/fluidsynth-v2.6.4-win10-x64-cpp11.zip"
SHA256 = "c61d0a5df1228b67efed6d7265ca51075153f6d7edb5d38bbb5fc4b806282ac4"


def main() -> int:
    if sys.platform != "win32":
        print("Only needed on Windows. Debian/Ubuntu: sudo apt install libfluidsynth3   macOS: brew install fluid-synth")
        return 0
    if (DEST / "libfluidsynth-3.dll").is_file():
        return 0
    req = urllib.request.Request(URL, headers={"User-Agent": "fluidsynth-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        print("The FluidSynth download does not match its checksum, so it was not used.", file=sys.stderr)
        return 1
    DEST.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        dlls = [n for n in z.namelist() if n.lower().endswith(".dll")]
        # the main library last: finding it means the set is complete
        for n in sorted(dlls, key=lambda n: "fluidsynth-3.dll" in n):
            (DEST / PurePosixPath(n).name).write_bytes(z.read(n))
    print(f"FluidSynth is in {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
