"""Feature check for the studio layer: tools, sound changes, takes, scenes, history.

    python -m backend.test_features

Runs the real engine offline (no sound card, no microphone, no model): tool calls go through
the same path the UI and Helium use, the audio is rendered block by block and inspected.
Microphone takes are simulated with synthetic "sung" and "beatboxed" audio.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from backend import config
from backend.ai import grooves, tools
from backend.audio import instruments as lib
from backend.audio import vocal_fx, vocal_recorder
from backend.audio.engine import RecordJob
from backend.config import BLOCK_SIZE, SAMPLE_RATE
from backend.state.models import SongState, VocalConfig

SR = SAMPLE_RATE
FAILS: list[str] = []


def check(ok: bool, what: str, detail: str = "") -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(what)
    return ok


def sing(notes, bpm: float, cents_off: float = 20.0, seed: int = 0) -> np.ndarray:
    """A vowel-like tone with vibrato, slightly off pitch: [(beat, beats, midi)] -> mono."""
    spb = SR * 60.0 / bpm
    total = int(np.ceil(max(b + d for b, d, _ in notes) / 4.0) * 4 * spb)
    y = np.zeros(total)
    for b, d, m in notes:
        n = int(d * spb * 0.9)
        t = np.arange(n) / SR
        f = 440.0 * 2 ** ((m + cents_off / 100.0 + 0.2 * np.sin(2 * np.pi * 5.5 * t) - 69) / 12)
        ph = 2 * np.pi * np.cumsum(f) / SR
        x = sum(np.sin(k * ph) * a for k, a in ((1, 1.0), (2, 0.6), (3, 0.5), (4, 0.25), (5, 0.2)))
        a0 = int(b * spb)
        y[a0:a0 + n] += x * np.minimum(1, t / 0.03) * np.minimum(1, (n / SR - t) / 0.05) * 0.2
    return (y + np.random.default_rng(seed).standard_normal(total) * 0.002).astype(np.float32)


def beatbox(pattern: dict, bpm: float, seed: int = 3) -> np.ndarray:
    from scipy import signal
    spb = SR * 60 / bpm
    rng = np.random.default_rng(seed)
    y = np.zeros(int(8 * spb))
    for b, k in pattern.items():
        n = int(0.12 * SR)
        t = np.arange(n) / SR
        if k == "k":
            h = np.sin(2 * np.pi * (90 + 120 * np.exp(-t * 35)) * t) * np.exp(-t * 26) * 0.9
        elif k == "s":
            bb, aa = signal.butter(2, [700, 3500], "bandpass", fs=SR)
            h = signal.lfilter(bb, aa, rng.standard_normal(n)) * np.exp(-t * 30) * 1.6
        else:
            bb, aa = signal.butter(2, 6500, "highpass", fs=SR)
            h = signal.lfilter(bb, aa, rng.standard_normal(n)) * np.exp(-t * 90) * 0.8
        off = max(0, int((b + rng.uniform(-0.03, 0.03)) * spb))
        y[off:off + n] += h[: len(y) - off]
    return y.astype(np.float32)


class Rig:
    """A studio without hardware. `tool()` is the UI path; `render()` advances the engine."""

    def __init__(self):
        from backend.studio import Studio
        self.studio = Studio(autosave=False, offline=True)
        self.studio.mic_problem = lambda: None               # pretend a microphone is there
        self.msgs: list[dict] = []
        self.studio.outbox.append(self.msgs.append)
        self.recordings: list[tuple] = []
        self.studio.start_recording = lambda mode, bars, tid, sample_preset=None: self.recordings.append(
            (mode, bars, tid, sample_preset))
        self.block_ms: list[float] = []

    def tool(self, _tool: str, **args) -> dict:
        return self.studio.ui_tool(_tool, args, quiet=True)[0]

    def render(self, bars: float = 1.0) -> np.ndarray:
        eng = self.studio.engine
        n = int(bars * 4 * 60.0 / self.song.bpm * SR / BLOCK_SIZE) + 1
        out = []
        for _ in range(n):
            t0 = time.perf_counter()
            out.append(eng._render_block())
            self.block_ms.append((time.perf_counter() - t0) * 1e3)
        return np.concatenate(out, axis=0)

    @property
    def song(self) -> SongState:
        return self.studio.store.song

    def take(self, mode: str, audio: np.ndarray, start_beat: float = 0.0):
        """Deliver a simulated microphone take to the last armed recording."""
        m, bars, tid, preset = self.recordings.pop()
        assert m == mode, (m, mode)
        job = RecordJob(bars=bars, mode=mode, track_id=tid)
        job.bpm, job.start_beat = self.song.bpm, start_beat
        n = int(bars * 4 * 60.0 / self.song.bpm * SR)
        audio = np.pad(audio, (0, max(0, n - len(audio))))[:n + SR // 10]
        st = self.studio
        if mode == "hum_capture":
            st._finish_hum(job, audio, n)
        elif mode == "beatbox_capture":
            st._finish_beatbox(job, audio, n)
        elif mode == "sample_capture":
            st._finish_sample(job, audio, n, preset or "my_voice")
        else:
            st._finish_vocal(job, audio, n)
        return tid


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="helium-test-"))
    config.RECORDINGS_DIR = tmp                                # keep test takes out of data/recordings
    vocal_recorder.RECORDINGS_DIR = tmp
    rig = Rig()
    st = rig.studio
    t_all = time.time()

    print("\n== catalog (what the browser gets) ==")
    hello = st.hello()
    cat = hello["catalog"]
    blob = json.dumps(hello)
    check(len(cat["sounds"]) >= 200, f"{len(cat['sounds'])} sounds in {len(cat['categories'])} categories",
          f"hello message {len(blob) // 1024} kB")
    check(len(cat["engine_info"]) >= 9 and all("params" in e and "knobs" in e for e in cat["engine_info"]), "engine controls described")
    check(len(cat["vocal_library"]) == len(vocal_fx.PRESETS) >= 26, f"{len(cat['vocal_library'])} vocal chains")
    check(len(cat["style_info"]) == len(grooves.STYLE_INFO), f"{len(cat['style_info'])} playing styles")
    check(hello["history"]["type"] == "history" and isinstance(hello["actions"], list), "history and command log in hello")

    print("\n== building a band by hand (the UI path) ==")
    r = rig.tool("set_session", bpm=110, key="A", mode="minor", playing=True,
                 progression=[{"chord": "Am7"}, {"chord": "Fmaj7"}, {"chord": "C"}, {"chord": "G"}])
    check(r["ok"], "session set", r["result"])
    for args in (dict(new=True, engine="plucked", preset="steel_guitar"),
                 dict(new=True, engine="struck", preset="grand_piano"),
                 dict(new=True, preset="upright_bass"),
                 dict(new=True, preset="boom_bap"),
                 dict(new=True, engine="wavetable", preset="vowel_pad"),
                 dict(new=True, engine="plucked", preset="steel_guitar")):
        r = rig.tool("generate_groove_track", **args)
        check(r["ok"], "add " + args["preset"], r["result"][:110])
    ids = list(rig.song.tracks)
    check(ids == ["guitar", "piano", "bass", "drums", "pad", "guitar_2"], "readable, unique track ids", str(ids))
    check(rig.song.tracks["guitar"].gen["style"] == "guitar_strum" and rig.song.tracks["piano"].gen["style"] == "piano_pop"
          and rig.song.tracks["bass"].gen["style"] == "walking_bass", "each sound got a fitting style")
    audio = rig.render(4)
    check(np.isfinite(audio).all() and 0.05 < np.abs(audio).max() <= 1.0, "band renders", f"peak {np.abs(audio).max():.2f}")

    print("\n== sound design ==")
    r = rig.tool("change_instrument_patch", track_id="pad", params={"filter": "bp", "lfo_cutoff": 0.5, "lfo_sync": 0.5, "nonsense": 3})
    p = rig.song.tracks["pad"].patch
    check(r["ok"] and p.params.get("filter_mode") == "bp" and "nonsense" not in p.params, "engine parameters set, unknown ones refused", r["result"][:120])
    r = rig.tool("change_instrument_patch", track_id="pad", params="table=choir, pos=0.8")
    check(r["ok"] and rig.song.tracks["pad"].patch.params.get("table") == "choir", "parameters as text (what Helium sends)", r["result"][:90])
    view = st.wire_song(rig.song)["tracks"]["pad"]["patch_view"]
    check(view.get("filter_mode") == "bp" and view.get("table") == "choir" and len(view) > 20, f"patch_view carries {len(view)} control values")
    before = rig.song.tracks["guitar"].patch.model_dump()
    r = rig.tool("change_instrument_patch", track_id="guitar", mutate=0.5)
    after = rig.song.tracks["guitar"].patch
    check(r["ok"] and after.model_dump() != before and after.preset == "steel_guitar", "mutate makes a variation of the same sound",
          f"{len(after.params)} controls moved")
    r = rig.tool("change_instrument_patch", track_id="guitar", reset=True)
    check(r["ok"] and not rig.song.tracks["guitar"].patch.params, "reset goes back to the preset")
    seen = set()
    for _ in range(6):
        rig.tool("change_instrument_patch", track_id="guitar_2", randomize=True)
        e = lib.entry(rig.song.tracks["guitar_2"].patch.engine, rig.song.tracks["guitar_2"].patch.preset)
        seen.add((e or {}).get("cat"))
    check(seen == {"Guitars"}, "surprise stays in the family", str(seen))
    r = rig.tool("change_instrument_patch", track_id="piano", preset="a warm analog pad")
    check(r["ok"] and rig.song.tracks["piano"].patch.preset == "warm_pad", "free-text sound request", r["result"][:80])
    sf2 = next((s for s in cat["sounds"] if s["engine"] == "sf2" and "violin" in s["preset"]), None)
    if sf2:
        r = rig.tool("change_instrument_patch", track_id="piano", engine="sf2", preset=sf2["preset"], sf2_file=sf2["sf2_file"],
                     sf2_bank=sf2["sf2_bank"], sf2_program=sf2["sf2_program"])
        pp = rig.song.tracks["piano"].patch
        check(r["ok"] and pp.engine == "sf2" and pp.sf2_program == sf2["sf2_program"], "sampled instrument by bank / program", r["result"][:80])
    else:
        print("  skip sampled instrument (no SoundFont installed)")
    r = rig.tool("set_track_fx", track_id="pad", filter_lfo_depth=0.7, filter_lfo_beats=0.5, lowpass_hz=900, tremolo_depth=0.5,
                 autopan_depth=0.6, bitcrush=0.3, eq_low_db=3, eq_high_db=-2, stereo_width=1.5, delay_feedback=0.7)
    check(r["ok"] and rig.song.tracks["pad"].fx.stereo_width == 1.5, "new effects accepted")
    audio = rig.render(4)
    check(np.isfinite(audio).all() and np.abs(audio).max() <= 1.0, "renders with every change applied", f"peak {np.abs(audio).max():.2f}")

    print("\n== changes in the middle of a held chord ==")
    from backend.audio.instruments import NOTE_ON
    from backend.audio.sequencer import NoteScheduler, compile_clip
    from backend.state.models import NoteEvent
    clip = compile_clip([NoteEvent(beat=0, duration=8, pitch=62, velocity=90), NoteEvent(beat=8, duration=4, pitch=65, velocity=90)], 4, 0.0)
    def ons(beat, chase):
        s = NoteScheduler(chase=chase)
        return [p for _, k, p, _ in s.events(clip, beat, beat + 0.02, 20000.0, 400) if k == NOTE_ON], s
    check(ons(4.0, True)[0] == [62] and ons(4.0, False)[0] == [], "a new sound picks up the chord that is being held")
    check(ons(8.0, True)[0] == [65] and ons(12.0, True)[0] == [], "notes that are over, or start on the bar, are not doubled")
    s = ons(4.0, True)[1]
    check([p for _, k, p, _ in s.events(clip, 7.99, 8.01, 20000.0, 400) if k != NOTE_ON] == [62], "and it ends where the chord ends")

    print("\n== hummed lines: each take its own slot, kept for re-reading ==")
    bpm = rig.song.bpm
    r = rig.tool("record_hummed_melody", bars=2)
    check(r["ok"] and "hum_1" in rig.song.tracks, "first hum arms slot hum_1", r["result"][:90])
    rig.take("hum_capture", sing([(0.07, 0.9, 57), (1.1, 0.8, 60), (2.05, 1.7, 64), (4.1, 0.9, 62), (5.0, 0.9, 60), (6.1, 1.6, 57)], bpm))
    h1 = rig.song.tracks["hum_1"]
    from backend.ai.music_theory import midi_to_name
    names = [midi_to_name(n.pitch)[:-1] for n in h1.notes]
    check(names == ["A", "C", "E", "D", "C", "A"] and h1.origin == "hum" and bool(h1.raw_clip_path), "hummed A C E D C A arrives as those notes",
          " ".join(f"{n.beat:g}:{midi_to_name(n.pitch)}" for n in h1.notes))
    r = rig.tool("record_hummed_melody", bars=2, target_preset="nylon_guitar")
    rig.take("hum_capture", sing([(0.0, 1.9, 45), (2.0, 1.9, 48), (4.0, 3.8, 52)], bpm))
    h2 = rig.song.tracks.get("hum_2")
    check(h2 is not None and h2.patch.preset == "nylon_guitar" and len(h2.notes) == 3 and h1.patch.preset != h2.patch.preset,
          "second hum gets its own slot and instrument", f"hum_1 = {h1.patch.preset}, hum_2 = {h2.patch.preset if h2 else None}")
    tight = [n.beat for n in rig.song.tracks["hum_1"].notes]
    r = rig.tool("reread_hum", track_id="hum_1", strength=0.0)
    loose = [n.beat for n in rig.song.tracks["hum_1"].notes]
    check(r["ok"] and tight == [0, 1, 2, 4, 5, 6] and loose != tight and all(abs(a - b) < 0.2 for a, b in zip(tight, loose)),
          "re-read without re-recording: tight grid vs. as performed", f"{tight} vs {[round(b, 2) for b in loose]}")
    r = rig.tool("reread_hum", track_id="hum_1", strength=1.0, quantize_grid=0.5, snap="chords")
    check(r["ok"] and rig.song.tracks["hum_1"].hum.snap == "chords", "re-read with chord snap", r["result"][:90])
    rig.tool("record_hummed_melody", bars=2, target_track_id="hum_1")
    rig.take("hum_capture", sing([(0.0, 1.8, 64), (2.0, 1.8, 67)], bpm))
    check(len(rig.song.tracks["hum_1"].notes) == 2 and "hum_3" not in rig.song.tracks, "re-recording into a slot replaces only that slot")

    print("\n== beatbox -> drums ==")
    r = rig.tool("record_beatbox", bars=2)
    rig.take("beatbox_capture", beatbox({0: "k", 1: "h", 2: "s", 3: "h", 3.5: "k", 4: "k", 5: "h", 6: "s", 7: "h"}, bpm))
    bt = rig.song.tracks.get("beat_1")
    got = {n.beat: n.pitch for n in bt.notes} if bt else {}
    want = {0: 36, 1: 42, 2: 38, 3: 42, 3.5: 36, 4: 36, 5: 42, 6: 38, 7: 42}
    hit = sum(1 for b, pch in want.items() if got.get(b) == pch or (pch == 42 and got.get(b) == 46))
    check(bt is not None and bt.origin == "beatbox" and hit == len(want), f"beatboxed kick / snare / hat pattern read ({hit}/{len(want)} hits right)")

    print("\n== sample my voice -> instrument ==")
    r = rig.tool("sample_voice")
    check(r["ok"] and "voice_1" in rig.song.tracks and rig.song.tracks["voice_1"].notes, "voice instrument track armed with a chord line", r["result"][:80])
    rig.take("sample_capture", sing([(0.3, 3.2, 57)], bpm, cents_off=-15))
    v1 = rig.song.tracks["voice_1"]
    check(bool(v1.sample_path) and abs((v1.sample_root or 0) - 56.85) < 0.15 and v1.patch.engine == "voice_sampler",
          "one sung note became the sample", f"root {v1.sample_root}")
    rig.tool("mix_and_arrange", action="solo", track_ids=["voice_1"])
    rig.render(1)
    solo = rig.render(4)
    check(float(np.sqrt((solo ** 2).mean())) > 0.01, "the sampled voice plays the chords", f"rms {float(np.sqrt((solo ** 2).mean())):.3f}")
    rig.tool("mix_and_arrange", action="unsolo")
    r = rig.tool("sample_voice", track_id="hum_2")
    rig.take("sample_capture", sing([(0.2, 3.4, 60)], bpm))
    check(rig.song.tracks["hum_2"].patch.engine == "voice_sampler" and rig.song.tracks["hum_2"].origin == "hum",
          "an existing line can be handed to the sampled voice")

    print("\n== sung vocals stay separate from hummed lines ==")
    r = rig.tool("record_vocal_loop", bars=2)
    check(r["ok"] and "vocal_1" in rig.song.tracks, "vocal slot vocal_1", r["result"])
    r = rig.tool("transform_vocal", track_id="vocal_1", vocal_preset="hard_tune", add_harmonies=["third"])
    vc = rig.song.tracks["vocal_1"].vocal
    check(r["ok"] and vc.vocal_preset == "hard_tune" and vc.retune_speed == 0.0 and vc.autotune_strength == 1.0 and vc.add_harmonies == ["third"],
          "vocal chain chosen before the take (applies when it arrives)")
    rig.take("vocal_record", sing([(0, 1.9, 57), (2, 1.9, 60), (4, 3.6, 64)], bpm, cents_off=30))
    vt = rig.song.tracks["vocal_1"]
    check(bool(vt.audio_clip_path) and bool(vt.raw_clip_path) and vt.patch.engine == "audio_loop", "vocal take rendered through the chain")
    clip, _ = vocal_recorder.load_mono(vt.audio_clip_path)
    check(np.isfinite(clip).all() and np.abs(clip).max() > 0.2, "styled loop on disk", f"{len(clip) / SR:.2f} s")
    r = rig.tool("record_vocal_loop", bars=2)
    check("vocal_2" in rig.song.tracks, "second vocal gets vocal_2")
    rig.recordings.clear()
    r = rig.tool("record_hummed_melody", bars=2, target_track_id="vocal_1")
    check(not r["ok"], "a hum cannot overwrite a vocal loop", r["result"][:70])
    r = rig.tool("mix_and_arrange", action="remove", track_ids=["vocal_2"])
    names = {}
    for t in rig.song.tracks.values():
        names.setdefault(t.origin or ("vocal" if t.role == "vocal" else "band"), []).append(t.id)
    print("       groups:", names)

    print("\n== takes and the bar grid ==")
    from backend.audio import exporter
    g = Rig()
    gs, ge = g.studio, g.studio.engine
    g.tool("set_session", bpm=120, key="A", mode="minor", playing=True)
    g.tool("generate_groove_track", new=True, preset="boom_bap")
    g.tool("generate_groove_track", new=True, engine="struck", preset="grand_piano")
    g.tool("generate_groove_track", track_id="piano", length_bars=8)
    lens = {t.id: t.length_bars for t in g.song.tracks.values()}
    al = gs._take_align
    got = (al("vocal_record", 8), al("vocal_record", 4), al("hum_capture", 2), al("beatbox_capture", 8), al("calibrate", 4))
    check(lens == {"drums": 4, "piano": 8} and got == (8, 4, 2, 8, 1), "a take lines up with the loop it is performed over",
          f"over an 8-bar piano: 8-bar take every {got[0]} bars, 4-bar every {got[1]}, 2-bar every {got[2]}")
    g.tool("mix_and_arrange", action="mute", track_ids=["piano"])
    muted = al("vocal_record", 8)
    g.tool("mix_and_arrange", action="unmute", track_ids=["piano"])
    g.tool("mix_and_arrange", action="solo", track_ids=["drums"])
    soloed = al("vocal_record", 8)
    g.tool("mix_and_arrange", action="unsolo", track_ids=["drums"])
    check(muted == 4 and soloed == 4 and al("vocal_record", 8, "piano") == 4 and al("vocal_record", 8) == 8,
          "tracks you cannot hear (muted, not soloed, the one being replaced) do not make you wait")

    spb = SR * 60.0 / 120.0

    def run_take(bars: int, align: int, standstill: bool = False) -> RecordJob:
        job = RecordJob(bars=bars, mode="vocal_record", track_id="", align_bars=align)
        if standstill:
            g.tool("set_session", playing=False)
            g.render(0.5)
            ge.play_from_bar((-job.count_in_bars) % align)
            ge.arm_recording(job)
            g.tool("set_session", playing=True)
        else:
            ge.arm_recording(job)
        for _ in range((align + bars + 3) * 4):
            g.render(0.25)
            if job.done.is_set():
                break
        return job

    g.render(2.4)                                           # arm somewhere inside bar 3
    rows = []
    for bars, standstill in ((8, False), (4, False), (2, False), (8, True), (4, True)):
        job = run_take(bars, bars, standstill)
        exact = abs((job.t_end - job.t_start) - bars * 4 * spb) <= 1.0
        rows.append((bars, standstill, job.phase, job.count_bar, job.start_bar, exact))
    ok = all(ph == "captured" and sb % b == 0 and cb == sb - 1 and ex for b, _, ph, cb, sb, ex in rows)
    check(ok and all(cb == b - 1 for b, st_, _, cb, _, _ in rows if st_), "every take starts on bar one of its loop and lasts exactly its bars",
          "; ".join(f"{b} bars{' from a standstill' if s_ else ''}: count-in on bar {cb + 1}, recording from bar {sb + 1}" for b, s_, _, cb, sb, _ in rows))

    n8 = int(round(32 * spb))
    pre, tail = int(0.09 * SR), int(0.30 * SR)
    early = int(0.03 * SR)
    take = np.zeros(pre + n8 + tail, dtype=np.float32)
    beats_at = [int(round(b * spb)) for b in range(32)]
    for a in beats_at:
        take[pre + a] = 0.8                                 # something exactly on every beat
    take[pre - early] = 0.8                                 # and something sung 30 ms before bar one
    loop = vocal_recorder.make_loop(take, n8, SR, pre)
    cut = vocal_recorder.make_loop(take[pre:], n8, SR)
    check(len(loop) == n8 and all(abs(loop[a] - 0.8) < 1e-6 for a in beats_at) and loop[n8 - early] > 0.5 and cut[n8 - early] == 0.0,
          "sung loop: every beat stays on its sample, and an early entrance is kept at the loop end instead of cut",
          f"30 ms early comes back at {loop[n8 - early] / 0.8:.0%} level, where it used to be dropped")
    tsec = np.arange(pre + n8 + tail) / SR
    hold = (0.3 * np.sin(2 * np.pi * 220.37 * tsec)).astype(np.float32)        # a note held across the loop point
    seam = vocal_recorder.make_loop(hold, n8, SR, pre)
    step = float(np.abs(np.diff(hold)).max())
    check(abs(float(seam[0]) - float(seam[-1])) <= 2.05 * step, "the loop point is continuous (no click) with the early entrance folded in",
          f"jump {abs(float(seam[0]) - float(seam[-1])):.4f} vs {step:.4f} per sample inside the note")

    P = [57, 60, 64, 62, 55, 53, 59, 69]                    # one note name per bar: A C E D G F B A

    def laid_out(y: np.ndarray, shift_ms: float) -> np.ndarray:
        out = np.random.default_rng(5).standard_normal(pre + n8 + tail).astype(np.float32) * 0.0015
        a = pre + int(shift_ms * SR / 1000.0)
        m = min(len(y), len(out) - a)
        out[a:a + m] += y[:m]
        return out

    def armed(tool: str, mode: str, **args) -> RecordJob:
        r = g.tool(tool, bars=8, **args)
        assert r["ok"], r
        _, _, tid, _ = g.recordings.pop()
        job = RecordJob(bars=8, mode=mode, track_id=tid)
        job.bpm, job.start_beat = 120.0, 32.0
        return job

    melody = sing([(4 * k + j, 0.9, P[k]) for k in range(8) for j in range(4)], 120.0, cents_off=15)
    rows = []
    for shift in (-40.0, 0.0, 45.0):
        job = armed("record_hummed_melody", "hum_capture")
        gs._finish_hum(job, laid_out(melody, shift), n8, pre)
        ht = g.song.tracks[job.track_id]
        good = sum(1 for k in range(8) for j in range(4)
                   if any(abs(nt.beat - (4 * k + j)) < 1e-6 and nt.pitch % 12 == P[k] % 12 for nt in ht.notes))
        rows.append((shift, good, len(ht.notes), ht.length_bars))
    check(all(good == 32 and total == 32 and lb == 8 for _, good, total, lb in rows), "8-bar hum: every note in its own bar, on its beat, sung early, on time or late",
          "; ".join(f"{sh:+.0f} ms: {good}/32" for sh, good, _, _ in rows))

    pattern = {0: "k", 1: "h", 2: "s", 3: "h", 3.5: "k", 4: "k", 5: "h", 6: "s", 7: "h"}
    drums8 = np.concatenate([beatbox(pattern, 120.0, seed=k)[: int(round(8 * spb))] for k in range(4)])
    want8 = {b + 8 * k: (36 if v == "k" else 38 if v == "s" else 42) for k in range(4) for b, v in pattern.items()}
    rows = []
    for shift in (-35.0, 0.0, 35.0):
        job = armed("record_beatbox", "beatbox_capture")
        gs._finish_beatbox(job, laid_out(drums8, shift), n8, pre)
        bt8 = g.song.tracks[job.track_id]
        got8 = {nt.beat: nt.pitch for nt in bt8.notes}
        good = sum(1 for b, pch in want8.items() if got8.get(b) == pch or (pch == 42 and got8.get(b) == 46))
        rows.append((shift, good, len(bt8.notes), bt8.length_bars))
    check(all(good >= 35 and lb == 8 for _, good, _, lb in rows), "8-bar beatbox: hits on the right drum and beat, early, on time or late",
          "; ".join(f"{sh:+.0f} ms: {good}/36 ({total} read)" for sh, good, total, _ in rows))

    job = armed("record_vocal_loop", "vocal_record")
    g.tool("transform_vocal", track_id=job.track_id, vocal_preset="dry_studio")      # just the voice: a choir comes in later on purpose
    phrase = sing([(4 * k, 3.4, P[k]) for k in range(8)], 120.0, cents_off=0)
    sung = laid_out(phrase, 0.0)
    brk = np.random.default_rng(9).standard_normal(int(0.02 * SR)).astype(np.float32) * 0.2
    sung[pre - int(0.045 * SR): pre - int(0.045 * SR) + len(brk)] += brk          # a consonant 45 ms ahead of bar one
    gs._finish_vocal(job, sung, n8, pre)
    vt8 = g.song.tracks[job.track_id]
    raw8, _ = vocal_recorder.load_mono(vt8.raw_clip_path)

    def lag_ms(ref: np.ndarray, x: np.ndarray, max_ms: float = 40.0) -> float:
        """How much later `x` is than `ref`, from the rises of their loudness curves."""
        hop = 8
        rise = []
        for y in (ref, x):
            e = np.abs(y[: len(y) // hop * hop]).reshape(-1, hop).mean(axis=1)
            rise.append(np.diff(np.convolve(e, np.ones(16) / 16, "same")).clip(0))
        m = int(max_ms * SR / 1000 / hop)
        best = max(range(-m, m + 1), key=lambda lag: float(np.dot(rise[0][m:-m], np.roll(rise[1], -lag)[m:-m])))
        return best * hop * 1000.0 / SR

    in_lag = lag_ms(sung[pre:pre + n8], raw8)
    lead_rms = float(np.sqrt(np.mean(raw8[n8 - int(0.045 * SR): n8 - int(0.025 * SR)] ** 2)))
    check(len(raw8) == n8 and vt8.length_bars == 8 and abs(in_lag) < 0.5 and lead_rms > 0.03,
          "8-bar sung loop: exact length, every bar where it was sung, early consonant kept",
          f"{n8 / SR:.2f} s, {in_lag:+.2f} ms against the performance")
    solo_song = g.song.model_copy(deep=True)
    for t in solo_song.tracks.values():
        t.muted = t.id != vt8.id
    _, stems8 = exporter.bounce(solo_song, passes=1, tail_s=0.5)
    styled8, _ = vocal_recorder.load_mono(vt8.audio_clip_path)
    out_lag = lag_ms(raw8, stems8[vt8.id].mean(axis=0)[:n8])
    check(len(styled8) == n8 and abs(lag_ms(raw8, styled8)) < 0.5 and abs(out_lag) < 1.0, "and the engine plays it back on the same bar lines",
          f"{out_lag:+.2f} ms through the vocal chain, the track effects and the mixer")

    print("\n== sing as long as the loop ==")
    def asked(**args) -> tuple[int, str, str]:
        r = g.tool("record_vocal_loop", **args)
        _, b, tid_, _ = g.recordings.pop()
        return b, tid_, r["result"]
    b8, v_id, said = asked(match_loop=True)
    g.tool("generate_groove_track", track_id="piano", length_bars=16)
    b16, _, _ = asked(match_loop=True, track_id=v_id)
    gs.hotkey("vocal", "loop")
    _, b_key, _, _ = g.recordings.pop()
    gs.hotkey("vocal", "8")
    _, b_num, _, _ = g.recordings.pop()
    check((b8, b16, b_key, b_num) == (8, 16, 16, 8), "a vocal can be armed for exactly the length of what is playing",
          f"8-bar piano: {b8} bars; 16-bar piano: {b16} bars; the key and the hotkey script: {b_key} bars | {said[:74]}")
    g.tool("transform_notes", track_id="drums", operation="set_length", amount=3)
    odd = tools.loop_bars(g.song)
    g.tool("generate_groove_track", track_id="piano", length_bars=4)
    g.tool("mix_and_arrange", action="solo", track_ids=["piano", "drums"])
    odd_fit = tools.loop_bars(g.song)
    g.tool("mix_and_arrange", action="unsolo", track_ids=["piano", "drums"])
    g.tool("mix_and_arrange", action="mute", track_ids=list(g.song.tracks))
    b_none, _, said_none = asked(match_loop=True)
    b_plain, _, _ = asked(bars=12)
    check(odd == 16 and odd_fit == 12 and b_none == 4 and "nothing is playing" in said_none and b_plain == 12,
          "odd lengths and silence are handled",
          f"3 against 16 bars: {odd}; 3 against 4 bars: {odd_fit}; nothing playing: {b_none} bars; asked for 12: {b_plain}")

    print("\n== scenes: sections of a song ==")
    r = rig.tool("scene", action="save", slot=1, name="verse")
    check(r["ok"], "saved scene 1", r["result"])
    rig.tool("mix_and_arrange", action="mute", track_ids=["drums", "bass"])
    rig.tool("generate_groove_track", track_id="guitar", style_pattern="guitar_fingerpick")
    r = rig.tool("scene", action="save", slot=2, name="breakdown")
    check(r["ok"] and rig.song.scene == "2", "saved scene 2", r["result"])
    r = rig.tool("scene", action="launch", slot=1)
    g = rig.song.tracks["guitar"]
    check(r["ok"] and not rig.song.tracks["drums"].muted and g.gen["style"] == "guitar_strum" and rig.song.scene == "1",
          "launching scene 1 brings back its lines and mutes")
    r = rig.tool("scene", action="launch", name="breakdown")
    check(r["ok"] and rig.song.tracks["drums"].muted and rig.song.tracks["guitar"].gen["style"] == "guitar_fingerpick", "launch by name")
    wire = st.wire_song(rig.song)
    check(wire["scenes"] == [{"slot": "1", "name": "verse", "tracks": wire["scenes"][0]["tracks"]}, {"slot": "2", "name": "breakdown", "tracks": wire["scenes"][1]["tracks"]}]
          and wire["scenes"][0]["tracks"] > wire["scenes"][1]["tracks"] and wire["scene"] == "2", "scenes on the wire as a short list", str(wire["scenes"]))
    r = rig.tool("mix_and_arrange", action="duplicate", track_ids=["pad"])
    check(r["ok"] and "pad_2" in rig.song.tracks, "duplicate a track", r["result"])
    audio = rig.render(4)
    check(np.isfinite(audio).all() and np.abs(audio).max() <= 1.0, "still renders", f"peak {np.abs(audio).max():.2f}")

    print("\n== history ==")
    hist = st.store.history()
    n = len(hist["entries"])
    check(n >= 25 and hist["index"] == n and all(e["label"] and e["source"] in ("ui", "take", "scene", "voice", "text", "system") for e in hist["entries"]),
          f"{n} history steps with labels and sources")
    takes = [e for e in hist["entries"] if e["source"] == "take"]
    scenes = [e for e in hist["entries"] if e["source"] == "scene"]
    check(len(takes) >= 6 and len(scenes) >= 4, f"{len(takes)} takes and {len(scenes)} scene steps are marked as such")
    print("       last five:")
    for e in hist["entries"][-5:]:
        print(f"         [{e['source']:5s}] {e['label']}  --  {e['detail']}")
    tracks_now = list(rig.song.tracks)
    st.history_jump(5)
    h = st.store.history()
    check(h["index"] == 5 and len(h["entries"]) == n and list(rig.song.tracks) == ["guitar", "piano", "bass", "drums"],
          "jump back to step 5 (four tracks existed then)", str(list(rig.song.tracks)))
    st.history_jump(n)
    check(list(rig.song.tracks) == tracks_now and st.store.history()["index"] == n, "jump forward again to the present")
    check(any(m.get("type") == "history" for m in rig.msgs), "history is broadcast to the UI")

    print("\n== auditioning while stopped ==")
    rig.tool("set_session", playing=False)
    rig.render(3)
    silent = rig.render(0.5)
    check(rig.song.tracks["bass"].muted, "(the bass is muted by the current scene)")
    st.ui_tool("change_instrument_patch", {"track_id": "bass", "preset": "pick_bass"}, quiet=True, now=True)
    st.preview("bass")
    heard = rig.render(2)
    check(float(np.abs(silent).max()) < 2e-3 and float(np.abs(heard).max()) > 0.02, "a sound change is heard at once when stopped, even on a muted track",
          f"silence {np.abs(silent).max():.4f} -> preview peak {np.abs(heard).max():.2f}")
    tail = rig.render(4)
    check(float(np.abs(tail[-BLOCK_SIZE * 8:]).max()) < 2e-3, "the preview ends by itself", f"{np.abs(tail[-BLOCK_SIZE * 8:]).max():.4f}")
    rig.tool("set_session", playing=True)
    rig.render(0.25)
    loop = rig.render(2)
    check(np.isfinite(loop).all() and float(np.abs(loop).max()) > 0.05, "playing again after auditioning")

    print("\n== Helium's view ==")
    summary = tools.summarize(rig.song, {})
    js = json.dumps(summary)
    check("scenes" in summary and any(t.get("from") == "hummed take" for t in summary["tracks"]), "state snapshot names takes and scenes", f"{len(js)} chars")
    from backend.ai import agent
    sp = agent.system_prompt()
    check(all(w in sp for w in ("steel_guitar", "grand_piano", "ENGINE CONTROLS", "hard_tune", "guitar_strum", "scene")), "system prompt knows the new library",
          f"~{len(sp) // 4} tokens")

    ms = np.array(rig.block_ms)
    budget = BLOCK_SIZE / SR * 1e3
    print(f"\nrendered {len(ms)} blocks: mean {ms.mean():.2f} ms, p99 {np.percentile(ms, 99):.2f} ms, max {ms.max():.2f} ms (budget {budget:.1f} ms)")
    in_time = float(np.percentile(ms, 99)) < budget
    if in_time or os.getenv("HELIUM_CHECK_SPEED") != "report":       # shared CI machines only report it
        check(in_time, "99% of blocks inside the real-time budget")
    st.stop()
    print(f"\n{'FEATURE CHECK: PASS' if not FAILS else 'FEATURE CHECK: FAIL (' + str(len(FAILS)) + '): ' + '; '.join(FAILS)}  ({time.time() - t_all:.1f} s)")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
