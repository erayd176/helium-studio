"""Download free sampled instruments into assets/soundfonts.

    python -m scripts.fetch_sounds                 the recommended General MIDI set (32 MB)
    python -m scripts.fetch_sounds --list          what is available
    python -m scripts.fetch_sounds ydp_grand steel_guitar
    python -m scripts.fetch_sounds --all           everything below (about 540 MB)

Every .sf2 found there becomes part of the sound library the next time the studio starts
(its presets are read from the file). You can also drop your own .sf2 files into that folder.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "assets" / "soundfonts"

# name -> (url, MB, licence, what it is)
SOURCES: dict[str, tuple[str, int, str, str]] = {
    "generaluser": (
        "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2", 32,
        "GeneralUser GS licence v2.0 (free, also commercially)",
        "General MIDI set: 261 instruments and 13 drum kits. The recommended base."),
    "ydp_grand": (
        "https://freepats.zenvoid.org/Piano/YDP-GrandPiano/YDP-GrandPiano-SF2-20160804.tar.bz2", 37,
        "CC-BY 3.0", "A sampled grand piano."),
    "steel_guitar": (
        "https://freepats.zenvoid.org/Guitar/FSS-SteelStringGuitar/FSS-SteelStringGuitar-SF2-20200521.tar.xz", 13,
        "GPLv3 with sampling exception", "A sampled steel-string acoustic guitar."),
    "fluid_r3": (
        "https://github.com/pianobooster/fluid-soundfont/releases/download/v3.1/FluidR3_GM.sf2", 148,
        "MIT", "The classic large General MIDI set."),
    "salamander_grand": (
        "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz", 310,
        "CC-BY 3.0", "A detailed Yamaha C5 grand, 16 velocity layers."),
}


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "soundfont-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def _is_soundfont(path: Path) -> bool:
    with open(path, "rb") as f:
        head = f.read(12)
    return len(head) == 12 and head[:4] == b"RIFF" and head[8:12] == b"sfbk"


def fetch(name: str) -> bool:
    url, mb, licence, about = SOURCES[name]
    print(f"{name}: {about}  ({mb} MB, {licence})")
    DEST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="helium-sounds-") as tmp:
        tmp_dir = Path(tmp)
        raw = tmp_dir / "download.bin"
        _download(url, raw)
        found: list[Path] = []
        if _is_soundfont(raw):
            target = tmp_dir / Path(url).name
            raw.rename(target)
            found.append(target)
        elif tarfile.is_tarfile(raw):
            out = tmp_dir / "x"
            out.mkdir()
            with tarfile.open(raw) as tar:
                for m in tar:
                    # only plain .sf2 files, written under a flat name of our choosing
                    if m.isfile() and m.name.lower().endswith(".sf2"):
                        src = tar.extractfile(m)
                        if src is None:
                            continue
                        target = out / Path(m.name).name
                        with open(target, "wb") as f:
                            shutil.copyfileobj(src, f)
                        if _is_soundfont(target):
                            found.append(target)
        if not found:
            print("  no SoundFont found in the download", file=sys.stderr)
            return False
        for f in found:
            shutil.move(str(f), DEST / f.name)
            print(f"  -> {DEST / f.name}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="what to fetch (default: generaluser)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (_u, mb, lic, about) in SOURCES.items():
            print(f"{k:18s} {mb:4d} MB  {about}  [{lic}]")
        return 0
    names = list(SOURCES) if a.all else (a.names or ["generaluser"])
    bad = [n for n in names if n not in SOURCES]
    if bad:
        print("unknown: " + ", ".join(bad) + "  (see --list)", file=sys.stderr)
        return 2
    ok = True
    for n in names:
        try:
            ok = fetch(n) and ok
        except Exception as e:
            print(f"  failed: {e}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
