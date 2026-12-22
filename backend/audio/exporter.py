"""Offline bounce: render the session through a private engine (identical DSP, no sound
card) to a mix WAV, per-track stems and a multi-track MIDI file."""
from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.audio.dsp import cosine_fade
from backend.config import BEATS_PER_BAR, BLOCK_SIZE, EXPORTS_DIR, SAMPLE_RATE
from backend.state.models import SongState

log = logging.getLogger("helium.export")
F32 = np.float32


def song_bars(song: SongState) -> int:
    """Length of one full pass: the least common multiple of the track loop lengths (capped)."""
    lengths = [t.length_bars for t in song.tracks.values() if t.notes or t.audio_clip_path] or [4]
    n = 1
    for length in lengths:
        n = n * length // math.gcd(n, length)
        if n > 32:
            return max(lengths)
    prog = max(1, math.ceil(song.progression_bars() - 1e-6))
    while n < prog and n < 32:
        n *= 2
    return max(1, n)


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", s).strip("_") or "track"


def export_midi(song: SongState, path: Path, passes: int = 1) -> None:
    import mido

    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("track_name", name="Helium Studio", time=0))
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(song.bpm), time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mid.tracks.append(meta)
    total_bars = song_bars(song) * passes
    ch = 0
    for t in song.tracks.values():
        if not t.notes:
            continue
        drums = t.role in ("drums", "percussion")
        channel = 9 if drums else ch
        if not drums:
            ch = ch + 1 if ch + 1 != 9 else 10
            ch = min(ch, 15)
        events: list[tuple[int, int, object]] = []
        loop = t.length_bars * BEATS_PER_BAR
        for rep in range(max(1, math.ceil(total_bars / t.length_bars))):
            base = rep * loop
            if base >= total_bars * BEATS_PER_BAR:
                break
            for n in t.notes:
                if n.beat >= loop:
                    continue
                on = int(round((base + n.beat) * tpb))
                off = int(round((base + n.beat + n.duration) * tpb))
                events.append((on, 1, mido.Message("note_on", channel=channel, note=n.pitch, velocity=n.velocity)))
                events.append((max(on + 1, off), 0, mido.Message("note_off", channel=channel, note=n.pitch, velocity=0)))
        events.sort(key=lambda e: (e[0], e[1]))
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=f"{t.id} ({t.patch.preset})", time=0))
        last = 0
        for tick, _, msg in events:
            tr.append(msg.copy(time=tick - last))
            last = tick
        mid.tracks.append(tr)
    mid.save(str(path))


def bounce(song: SongState, passes: int = 2, tail_s: float = 2.5, stems: bool = True):
    """-> (mix (2, n), {track_id: (2, n)}). Rendered in an isolated offline engine."""
    from backend.audio.engine import AudioEngine

    eng = AudioEngine(offline=True)
    s = song.model_copy(deep=True)
    s.playing = True
    eng.sync(s)
    if stems:
        eng.stems = {}
    spb = SAMPLE_RATE * 60.0 / s.bpm
    body = int(round(song_bars(s) * passes * BEATS_PER_BAR * spb))
    blocks = math.ceil((body + int(tail_s * SAMPLE_RATE)) / BLOCK_SIZE)
    body_blocks = math.ceil(body / BLOCK_SIZE)
    out = []
    for i in range(blocks):
        if i == body_blocks:                      # let reverbs and releases ring out
            eng.command(eng._do_stop)
        out.append(eng._render_block())
    mix = np.concatenate(out, axis=0).T
    fade = int(0.4 * SAMPLE_RATE)
    mix[:, -fade:] *= cosine_fade(fade)[::-1]
    stem_audio = {}
    if stems and eng.stems:
        for tid, chunks in eng.stems.items():
            x = np.concatenate(chunks, axis=1)
            x[:, -fade:] *= cosine_fade(fade)[::-1]
            stem_audio[tid] = x
    for reg in list(eng._reg.values()):
        try:
            if reg.inst is not None:
                reg.inst.close()
        except Exception:  # pragma: no cover
            pass
    return mix, stem_audio


def export_session(song: SongState, fmt: str = "all", name: str | None = None) -> list[dict]:
    """Write files into data/exports/<stamp>/ and return [{name, url, kind}]."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = _slug(name or f"helium-{song.key}{'m' if song.mode in ('minor', 'dorian', 'phrygian') else ''}-{round(song.bpm)}bpm")
    folder = EXPORTS_DIR / f"{stamp}-{base}"
    folder.mkdir(parents=True, exist_ok=True)
    files: list[dict] = []

    def add(path: Path, kind: str) -> None:
        files.append({"name": path.name, "url": f"/exports/{folder.name}/{path.name}", "kind": kind})

    want_stems = fmt in ("stems", "all")
    if fmt in ("mix", "stems", "all"):
        mix, stem_audio = bounce(song, stems=want_stems)
        if fmt in ("mix", "all"):
            p = folder / f"{base}-mix.wav"
            sf.write(str(p), mix.T, SAMPLE_RATE, subtype="PCM_24")
            add(p, "mix")
        if want_stems:
            for tid, x in stem_audio.items():
                if float(np.max(np.abs(x))) < 1e-5:
                    continue
                p = folder / f"{base}-{_slug(tid)}.wav"
                sf.write(str(p), np.clip(x, -1.0, 1.0).T, SAMPLE_RATE, subtype="PCM_24")
                add(p, "stem")
    if fmt in ("midi", "all"):
        if any(t.notes for t in song.tracks.values()):
            p = folder / f"{base}.mid"
            export_midi(song, p)
            add(p, "midi")
    if fmt == "all":
        p = folder / f"{base}.session.json"
        data = song.model_dump()
        data["playing"] = False
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")
        add(p, "session")
    return files
