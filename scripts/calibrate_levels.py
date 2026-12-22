"""Gain-stage every built-in preset so they all arrive at the mixer at a comparable level.

    python -m scripts.calibrate_levels      (from the repo root)

Renders a typical phrase per preset, measures peak and RMS, and writes per-preset trims to
backend/audio/instruments/trims.json (loaded by build_instrument). Re-run after adding or
re-voicing presets.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from backend.audio import instruments as lib
from backend.audio.instruments import drum_synth, sf2_engine
from backend.config import SAMPLE_RATE

OUT = Path(__file__).resolve().parent.parent / "backend" / "audio" / "instruments" / "trims.json"
BLOCK = 512

# loudness metric = sqrt(peak * rms): balances sustained pads against spiky plucks
TARGET = {"chords": 0.21, "bass": 0.19, "lead": 0.15, "pluck": 0.125, "drums": 0.62}


def phrase(inst, notes, vel, hold_s, tail_s):
    for p in notes:
        inst.note_on(p, vel)
    out = [inst.render(BLOCK) for _ in range(int(hold_s * SAMPLE_RATE / BLOCK))]
    for p in notes:
        inst.note_off(p)
    out += [inst.render(BLOCK) for _ in range(int(tail_s * SAMPLE_RATE / BLOCK))]
    return np.concatenate(out, axis=1)


def metric(x):
    peak = float(np.abs(x).max())
    mono = x.mean(axis=0)
    active = np.abs(mono) > peak * 0.02
    rms = float(np.sqrt(np.mean(mono[active] ** 2))) if active.any() else 0.0
    return math.sqrt(max(peak, 1e-9) * max(rms, 1e-9)), peak


def kind_of(entry, p):
    """Which reference phrase and loudness target a sound is measured against."""
    cat = entry["cat"]
    if cat == "Basses":
        return "bass"
    if p.get("mono"):
        return "lead"
    if cat in ("Plucks & Arps", "Bells & Mallets", "Guitars", "World") or entry["engine"] in ("plucked", "struck"):
        return "pluck"
    if p.get("sustain", 1.0) < 0.25:
        return "pluck"
    return "chords"


def main():
    trims = {}
    rows = []
    for entry in lib.sounds():
        engine, name = entry["engine"], entry["preset"]
        if engine in ("sf2", "drum_synth", "voice_sampler"):
            continue
        e = lib.ENGINES[engine]
        p = e["mod"].PRESETS[name]
        kind = kind_of(entry, p)
        inst = e["cls"](name)
        if kind == "bass":
            x = np.concatenate([phrase(inst, [n], 104, 0.22, 0.12) for n in (38, 38, 45, 41)], axis=1)
        elif kind == "lead":
            x = np.concatenate([phrase(inst, [n], 100, 0.3, 0.15) for n in (74, 77, 72, 69)], axis=1)
        elif kind == "pluck":
            x = np.concatenate([phrase(inst, ch, 98, 0.25, 0.4) for ch in ([62, 65, 69], [74], [60, 64, 67, 72])], axis=1)
        else:
            x = np.concatenate([phrase(inst, ch, 92, 0.9, 0.5) for ch in ([57, 60, 62, 65], [57, 60, 64, 65])], axis=1)
        m, peak = metric(x)
        trim = max(0.1, min(5.0, TARGET[kind] / m))
        trims[f"{engine}/{name}"] = round(trim, 3)
        rows.append((engine, name, kind, peak, m, trim))
    for kit in [k for k, v in drum_synth.PRESETS.items() if "kit" not in v]:
        inst = drum_synth.DrumSynth(kit)
        chunks = []
        for step in range(16):
            hits = []
            if step % 4 == 0:
                hits.append((36, 104))
            if step % 8 == 4:
                hits += [(38, 112), (39, 96)]
            if step % 4 == 2:
                hits.append((46, 88))
            elif step % 2 == 0:
                hits.append((42, 84))
            for note, vel in hits:
                inst.note_on(note, vel)
            chunks += [inst.render(BLOCK) for _ in range(10)]
        x = np.concatenate(chunks, axis=1)
        peak = float(np.abs(x).max())
        trim = TARGET["drums"] / peak
        trims[f"drum_synth/{kit}"] = round(trim, 3)
        rows.append(("drum_synth", kit, "drums", peak, peak, trim))
    for alias, kit in (("tambourine", "live_drums"), ("percussion", "live_drums")):
        trims[f"drum_synth/{alias}"] = trims[f"drum_synth/{kit}"]

    if sf2_engine.available() is not None:
        try:
            inst = sf2_engine.SF2Instrument("piano")
            x = np.concatenate([phrase(inst, ch, 92, 0.9, 0.5) for ch in ([57, 60, 62, 65], [57, 60, 64, 65])], axis=1)
            m, peak = metric(x)
            trims["sf2/*"] = round(max(0.2, min(5.0, TARGET["chords"] / m)), 3)
            rows.append(("sf2", "* (piano ref)", "chords", peak, m, trims["sf2/*"]))
            inst.close()
        except Exception as e:  # pragma: no cover
            print("sf2 calibration skipped:", e)

    for engine, name, kind, peak, m, trim in rows:
        print(f"{engine:11s} {name:20s} {kind:7s} peak {peak:5.2f}  metric {m:5.3f}  -> trim {trim:5.2f}")
    OUT.write_text(json.dumps(trims, indent=1, sort_keys=True), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
