"""Sampled instruments through FluidSynth.

Every .sf2 / .sf3 in assets/soundfonts/ is part of the sound library: the preset list is read
straight from each file, so a General MIDI set shows up as a few hundred named sounds and a
dedicated piano or guitar font as its own entries (`python -m scripts.fetch_sounds` downloads
a good free set). Tracks with engine="sf2" play them; each track owns a private FluidSynth
instance so it keeps its own FX chain and stem.
"""
from __future__ import annotations

import difflib
import os
import re
import struct
import sys
import threading
from pathlib import Path

import numpy as np

from backend.audio.instruments.base import F32, Instrument
from backend.config import ASSETS_DIR, SAMPLE_RATE, SOUNDFONT_DIR, find_soundfont

GM_NAMES = [
    "acoustic_grand_piano", "bright_acoustic_piano", "electric_grand_piano", "honky_tonk_piano",
    "electric_piano_1", "electric_piano_2", "harpsichord", "clavinet", "celesta", "glockenspiel",
    "music_box", "vibraphone", "marimba", "xylophone", "tubular_bells", "dulcimer", "drawbar_organ",
    "percussive_organ", "rock_organ", "church_organ", "reed_organ", "accordion", "harmonica",
    "tango_accordion", "nylon_guitar", "steel_guitar", "jazz_guitar", "clean_guitar", "muted_guitar",
    "overdriven_guitar", "distortion_guitar", "guitar_harmonics", "acoustic_bass", "fingered_bass",
    "picked_bass", "fretless_bass", "slap_bass_1", "slap_bass_2", "synth_bass_1", "synth_bass_2",
    "violin", "viola", "cello", "contrabass", "tremolo_strings", "pizzicato_strings", "orchestral_harp",
    "timpani", "string_ensemble_1", "string_ensemble_2", "synth_strings_1", "synth_strings_2",
    "choir_aahs", "voice_oohs", "synth_voice", "orchestra_hit", "trumpet", "trombone", "tuba",
    "muted_trumpet", "french_horn", "brass_section", "synth_brass_1", "synth_brass_2", "soprano_sax",
    "alto_sax", "tenor_sax", "baritone_sax", "oboe", "english_horn", "bassoon", "clarinet", "piccolo",
    "flute", "recorder", "pan_flute", "blown_bottle", "shakuhachi", "whistle", "ocarina", "lead_square",
    "lead_sawtooth", "lead_calliope", "lead_chiff", "lead_charang", "lead_voice", "lead_fifths",
    "lead_bass_lead", "pad_new_age", "pad_warm", "pad_polysynth", "pad_choir", "pad_bowed",
    "pad_metallic", "pad_halo", "pad_sweep", "fx_rain", "fx_soundtrack", "fx_crystal", "fx_atmosphere",
    "fx_brightness", "fx_goblins", "fx_echoes", "fx_scifi", "sitar", "banjo", "shamisen", "koto",
    "kalimba", "bagpipe", "fiddle", "shanai", "tinkle_bell", "agogo", "steel_drums", "woodblock",
    "taiko_drum", "melodic_tom", "synth_drum", "reverse_cymbal", "guitar_fret_noise", "breath_noise",
    "seashore", "bird_tweet", "telephone_ring", "helicopter", "applause", "gunshot",
]

ALIASES = {
    "piano": 0, "grand_piano": 0, "acoustic_piano": 0, "bright_piano": 1, "house_piano": 1, "rhodes": 4,
    "epiano": 4, "electric_piano": 4, "dx_piano": 5, "clav": 7, "vibes": 11, "organ": 16, "hammond": 16,
    "guitar": 27, "acoustic_guitar": 25, "funk_guitar": 28, "electric_guitar": 27, "bass": 33,
    "electric_bass": 33, "upright_bass": 32, "slap_bass": 36, "strings": 48, "string_section": 48,
    "pizzicato": 45, "harp": 46, "choir": 52, "brass": 61, "horns": 61, "sax": 66, "saxophone": 66,
    "flute": 73, "steel_drum": 114,
}

DRUM_KITS = {"standard_kit": 0, "drums": 0, "live_drums": 0, "room_kit": 8, "power_kit": 16,
             "electronic_kit": 24, "tr808_kit": 25, "808_kit": 25, "jazz_kit": 32, "brush_kit": 40,
             "orchestra_kit": 48}

# what the agent is told it can ask for
PRESET_NAMES = sorted(set(list(ALIASES) + list(DRUM_KITS) + GM_NAMES[:80] + ["kalimba", "steel_drums", "sitar", "banjo"]))


def resolve_program(preset: str, sf2_program: int | None, is_drums: bool) -> tuple[int, int, bool]:
    """-> (bank, program, is_drum_kit)"""
    key = (preset or "").lower().strip().replace(" ", "_").replace("-", "_")
    if key.startswith("sf2_"):
        key = key[4:]
    if key in DRUM_KITS or (is_drums and sf2_program is None and key not in ALIASES and key not in GM_NAMES):
        return 128, DRUM_KITS.get(key, 0), True
    if sf2_program is not None:
        return (128, int(sf2_program) % 128, True) if is_drums else (0, int(sf2_program) % 128, False)
    if key in ALIASES:
        return 0, ALIASES[key], False
    if key in GM_NAMES:
        return 0, GM_NAMES.index(key), False
    match = difflib.get_close_matches(key, list(ALIASES) + GM_NAMES, n=1, cutoff=0.5)
    if match:
        m = match[0]
        return 0, ALIASES[m] if m in ALIASES else GM_NAMES.index(m), False
    return 0, 0, False


def read_presets(path: Path) -> list[tuple[int, int, str]]:
    """(bank, program, name) of every preset in a SoundFont, read from its `phdr` chunk
    without loading any sample data."""
    out: list[tuple[int, int, str]] = []
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"sfbk":
                return out
            end = 8 + struct.unpack("<I", head[4:8])[0]
            while f.tell() + 8 <= end:
                cid, size = struct.unpack("<4sI", f.read(8))
                nxt = f.tell() + size + (size & 1)
                if cid == b"LIST" and f.read(4) == b"pdta":
                    while f.tell() + 8 <= nxt:
                        sid, ssize = struct.unpack("<4sI", f.read(8))
                        if sid == b"phdr":
                            data = f.read(ssize)
                            for i in range(0, len(data) - 38, 38):          # the last record is a terminator
                                name = data[i:i + 20].split(b"\0", 1)[0].decode("latin-1", "replace").strip()
                                prog, bank = struct.unpack("<HH", data[i + 20:i + 24])
                                if name:
                                    out.append((int(bank), int(prog), name))
                            return sorted(out)
                        f.seek(ssize + (ssize & 1), 1)
                f.seek(nxt)
    except (OSError, struct.error):
        pass
    return sorted(out)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "preset"


_GM_FAMILY = ["Keys", "Bells & Mallets", "Organs", "Guitars", "Basses", "Strings & Choir", "Strings & Choir",
              "Brass & Winds", "Brass & Winds", "Brass & Winds", "Leads", "Pads", "Textures & FX", "World",
              "Percussion", "Textures & FX"]
_index: dict | None = None
_index_lock = threading.Lock()


_fonts: list[Path] | None = None


def soundfonts(refresh: bool = False) -> list[Path]:
    """Every font in the library, the General MIDI base first (= the one with the most presets):
    the fonts in assets/soundfonts, else the best system one."""
    global _fonts
    if _fonts is not None and not refresh:
        return _fonts
    own = [p for p in SOUNDFONT_DIR.glob("*.sf[23]") if p.is_file()]
    if own:
        own.sort(key=lambda p: (-len(read_presets(p)), -p.stat().st_size))
    else:
        fallback = find_soundfont()
        own = [fallback] if fallback else []
    _fonts = own
    return own


def default_font() -> Path | None:
    fonts = soundfonts()
    return fonts[0] if fonts else None


def library(refresh: bool = False) -> dict[str, dict]:
    """slug -> {file, bank, program, name, cat, drums}. The largest font is the General MIDI
    base; presets of the other fonts are added under their own names."""
    global _index
    with _index_lock:
        if _index is not None and not refresh:
            return _index
        idx: dict[str, dict] = {}
        for n, path in enumerate(soundfonts(refresh)):
            for bank, prog, name in read_presets(path):
                drums = bank >= 120
                slug = _slug(name) + ("_kit" if drums and "kit" not in name.lower() and "drum" not in name.lower() else "")
                if slug in idx:
                    if drums and idx[slug]["drums"] and idx[slug]["file"] == path.name:
                        if bank == 128:                  # the same kit under both drum banks: keep 128
                            idx[slug].update(bank=bank, program=prog)
                        continue
                    slug = f"{slug}_{bank}_{prog}" if n == 0 else f"{slug}_{_slug(path.stem)[:12]}"
                    if slug in idx:
                        continue
                cat = "Drums" if drums else _GM_FAMILY[min(15, prog // 8)]
                if not drums and prog == 47:
                    cat = "Percussion"
                idx[slug] = {"file": path.name, "path": str(path), "bank": bank, "program": prog, "name": name,
                             "cat": cat, "drums": drums}
        _index = idx
        return idx


def _by_program(bank: int, prog: int) -> dict | None:
    fonts = soundfonts()
    if not fonts:
        return None
    base = fonts[0].name
    for v in library().values():
        if v["file"] == base and v["bank"] == bank and v["program"] == prog:
            return v
    return None


def lookup(preset: str, is_drums: bool = False) -> dict | None:
    """Find a library entry for a (possibly sloppy) name: the font's own preset names first,
    then General MIDI names and everyday words ("piano", "strings", "808_kit")."""
    lib = library()
    if not lib:
        return None
    key = _slug(preset or "")
    if key.startswith("sf2_"):
        key = key[4:]
    hit = lib.get(key)
    if hit is not None:
        return hit
    if key in DRUM_KITS:
        hit = _by_program(128, DRUM_KITS[key]) or _by_program(120, DRUM_KITS[key])
    elif key in ALIASES:
        hit = _by_program(0, ALIASES[key])
    elif key in GM_NAMES:
        hit = _by_program(0, GM_NAMES.index(key))
    if hit is not None:
        return hit
    pool = [k for k, v in lib.items() if v["drums"] == is_drums] or list(lib)
    m = difflib.get_close_matches(key, pool, n=1, cutoff=0.72) if key else []
    if m:
        return lib[m[0]]
    for k in pool:                                   # "grand" -> "grand_piano"
        if key and len(key) >= 4 and (key in k or k in key):
            return lib[k]
    m = difflib.get_close_matches(key, list(ALIASES) + GM_NAMES, n=1, cutoff=0.6) if key else []
    if m:
        return _by_program(0, ALIASES[m[0]] if m[0] in ALIASES else GM_NAMES.index(m[0]))
    return None


_fluidsynth = None
_checked = False


def _find_library() -> None:
    """Help pyfluidsynth find FluidSynth where the system does not look by itself."""
    if sys.platform == "win32":                      # put there by scripts/fetch_fluidsynth.py
        folder = ASSETS_DIR / "bin" / "fluidsynth"
        if folder.is_dir():
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ.get('PATH', '')}"
    elif sys.platform == "darwin" and Path("/opt/homebrew/lib/libfluidsynth.dylib").exists():
        os.environ.setdefault("HOMEBREW_PREFIX", "/opt/homebrew")


def _module():
    global _fluidsynth, _checked
    if not _checked:
        _checked = True
        try:
            _find_library()
            import fluidsynth  # type: ignore
            _fluidsynth = fluidsynth
        except Exception:  # missing library / shared object
            _fluidsynth = None
    return _fluidsynth


def available() -> Path | None:
    """Path of the SoundFont that will be used, or None if sf2 playback is unavailable."""
    if _module() is None:
        return None
    return default_font()


class SF2Instrument(Instrument):
    engine = "sf2"

    def __init__(self, preset: str = "piano", patch=None, sr: int = SAMPLE_RATE, is_drums: bool = False):
        super().__init__(sr)
        fs_mod = _module()
        path = default_font()
        if fs_mod is None or path is None:
            raise RuntimeError("SoundFont playback unavailable (no FluidSynth or no .sf2 found)")
        self.preset = preset
        program = getattr(patch, "sf2_program", None) if patch is not None else None
        bank_in = getattr(patch, "sf2_bank", None) if patch is not None else None
        file_in = getattr(patch, "sf2_file", None) if patch is not None else None
        if file_in:
            cand = SOUNDFONT_DIR / Path(str(file_in)).name
            if cand.exists():
                path = cand
        entry = None if (program is not None and bank_in is not None) else lookup(preset, is_drums)
        if program is not None and bank_in is not None:
            bank, prog, drums = int(bank_in), int(program) % 128, int(bank_in) >= 120
        elif entry is not None and not (program is not None):
            bank, prog, drums = entry["bank"], entry["program"], entry["drums"]
            path = Path(entry["path"])
        else:
            bank, prog, drums = resolve_program(preset, program, is_drums)
        self.chan = 9 if drums else 0
        self.fs = fs_mod.Synth(gain=0.7, samplerate=float(sr), channels=16)
        self.fs.setting("synth.reverb.active", 0)
        self.fs.setting("synth.chorus.active", 0)
        self.fs.setting("synth.dynamic-sample-loading", 1)
        self.sfid = self.fs.sfload(str(path))
        if self.sfid < 0:
            raise RuntimeError(f"could not load SoundFont {path}")
        if self.fs.program_select(self.chan, self.sfid, bank, prog) != 0:
            self.fs.program_select(self.chan, self.sfid, 128 if drums else 0, 0)
        self._held = 0
        self._tail = 0            # frames rendered since the last key was released

    def note_on(self, pitch: int, velocity: int) -> None:
        self.fs.noteon(self.chan, int(pitch), int(max(1, min(127, velocity))))
        self._held += 1
        self._tail = 0

    def note_off(self, pitch: int) -> None:
        self.fs.noteoff(self.chan, int(pitch))
        self._held = max(0, self._held - 1)

    def all_notes_off(self) -> None:
        self.fs.all_notes_off(self.chan)
        self._held = 0

    def is_silent(self) -> bool:
        return self._held == 0 and self._tail > self.sr * 3

    def render(self, n: int) -> np.ndarray:
        s = self.fs.get_samples(n)
        if self._held == 0:
            self._tail += n
        return np.ascontiguousarray(s.reshape(-1, 2).T, dtype=F32) * F32(1.0 / 32768.0)

    def close(self) -> None:
        try:
            self.fs.delete()
        except Exception:
            pass
