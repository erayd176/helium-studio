"""Words for the session history: what one change did, in a line a musician can read."""
from __future__ import annotations

from backend.state.models import SongState, Track


def _sound(t: Track) -> str:
    if t.patch.engine == "audio_loop":
        return "voice loop"
    try:
        from backend.audio import instruments
        e = instruments.entry(t.patch.engine, t.patch.preset)
        return e["name"] if e else instruments.display_name(t.patch.preset)
    except Exception:  # pragma: no cover - never let a label break a commit
        return t.patch.preset.replace("_", " ")


def describe_change(old: SongState, new: SongState) -> str:
    parts: list[str] = []
    if abs(old.bpm - new.bpm) > 1e-6:
        parts.append(f"{new.bpm:g} BPM")
    if (old.key, old.mode) != (new.key, new.mode):
        parts.append(f"key {new.key} {new.mode}")
    if abs(old.swing - new.swing) > 1e-6:
        parts.append(f"swing {new.swing:g}")
    if new.scene != old.scene and new.scene and new.scene in new.scenes and new.scenes.get(new.scene) == old.scenes.get(new.scene):
        return " · ".join([f"scene {new.scene} “{new.scenes[new.scene].name}”"] + parts)
    for k, sc in new.scenes.items():
        if k not in old.scenes:
            parts.append(f"saved scene {k} “{sc.name}”")
        elif sc != old.scenes[k]:
            parts.append(f"scene {k} updated")
    parts += [f"scene {k} cleared" for k in old.scenes if k not in new.scenes]
    if old.progression != new.progression and new.progression:
        chords = " ".join(s.chord for s in new.progression[:6])
        parts.append(f"chords {chords}" + (" …" if len(new.progression) > 6 else ""))
    for tid, t in new.tracks.items():
        if tid not in old.tracks:
            parts.append(f"+ {tid} ({_sound(t)})")
    for tid in old.tracks:
        if tid not in new.tracks:
            parts.append(f"− {tid}")
    for tid, b in new.tracks.items():
        a = old.tracks.get(tid)
        if a is None:
            continue
        bits: list[str] = []
        pa, pb = a.patch, b.patch
        if (pa.engine, pa.preset, pa.sf2_program, pa.sf2_bank, pa.sf2_file) != (pb.engine, pb.preset, pb.sf2_program, pb.sf2_bank, pb.sf2_file) \
                or a.sample_path != b.sample_path:
            bits.append(f"→ {_sound(b)}")
        elif pa != pb:
            bits.append("sound shaped")
        if pb.engine == "audio_loop" and a.raw_clip_path != b.raw_clip_path:
            bits.append("cut differently" if a.take and b.take and a.take.path == b.take.path else "new take")
        elif a.audio_clip_path != b.audio_clip_path and b.audio_clip_path:
            bits.append("voice style")
        elif a.vocal != b.vocal:
            bits.append("voice style")
        if a.notes != b.notes or a.length_bars != b.length_bars:
            if b.origin == "hum" and a.raw_clip_path != b.raw_clip_path:
                bits.append("hummed line")
            elif b.origin == "beatbox" and a.raw_clip_path != b.raw_clip_path:
                bits.append("beatboxed pattern")
            else:
                bits.append("new line" if (not a.notes or (b.gen and b.gen != a.gen)) else "line edited")
        if a.fx != b.fx:
            bits.append("effects")
        if a.muted != b.muted:
            bits.append("muted" if b.muted else "back in")
        if a.solo != b.solo:
            bits.append("solo" if b.solo else "solo off")
        if abs(a.gain - b.gain) > 1e-6:
            bits.append("level")
        if abs(a.pan - b.pan) > 1e-6:
            bits.append("pan")
        if bits:
            parts.append(f"{tid}: {', '.join(bits)}")
    if len(parts) > 5:
        parts = parts[:5] + [f"+{len(parts) - 5} more"]
    return " · ".join(parts)
