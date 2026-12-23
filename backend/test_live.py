"""Checks of what matters when you play the studio live, offline and without a key:

    python -m backend.test_live              # all groups, side by side on a big enough machine
    python -m backend.test_live scenes keys  # only these

Everything runs on the real engine, rendered faster than real time, in a throw-away data folder.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILS: list[str] = []


def check(ok, what: str, detail: str = "") -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(what)
    return bool(ok)


class Rig:
    """A studio without hardware whose bar jobs run in step with the rendered audio."""

    def __init__(self):
        import numpy as np

        from backend.config import BLOCK_SIZE, SAMPLE_RATE
        from backend.studio import Studio
        self.np, self.n, self.sr = np, BLOCK_SIZE, SAMPLE_RATE
        self.st = Studio(autosave=False, offline=True)
        self.st.mic_problem = lambda: None
        self.msgs: list[dict] = []
        self.st.outbox.append(self.msgs.append)
        self.eng = self.st.engine

    @property
    def song(self):
        return self.st.store.song

    def tool(self, _tool: str, **args) -> dict:
        return self.st.ui_tool(_tool, args, quiet=True)[0]

    def band(self, bpm: float = 120, **session) -> None:
        self.tool("set_session", **{**dict(bpm=bpm, key="A", mode="minor", playing=True, swing=0.0,
                                           progression=[{"chord": c} for c in ("Am", "F", "C", "G")]), **session})
        for tid, style in (("drums", "house_909"), ("bass", "root_eighths"), ("pad", "sustained_pad")):
            self.tool("generate_groove_track", track_id=tid, style_pattern=style)

    def blocks(self, n: int):
        out = []
        for _ in range(n):
            out.append(self.eng._render_block())
            self.st.bars.tick()
        return self.np.concatenate(out, axis=0).T

    def to_beat(self, beat: float):
        """Render up to (just past) this beat."""
        out = []
        while self.eng.transport.beat < beat:
            out.append(self.blocks(1))
        return self.np.concatenate(out, axis=1) if out else self.np.zeros((2, 0))

    def rt(self, tid: str):
        return next(rt for rt in self.eng._active if rt.id == tid)

    def muted(self) -> dict:
        return {rt.id: rt.muted for rt in self.eng._active}

    def rms(self, x) -> float:
        return float(self.np.sqrt(self.np.mean(self.np.square(x)))) if x.size else 0.0

    def toasts(self) -> list[str]:
        return [m["message"] for m in self.msgs if m.get("type") == "toast"]


# ------------------------------------------------------------------------------------------------
def edits() -> None:
    """Editing never costs the loop a block, and never changes a state that was committed."""
    from backend.ai import tools
    r = Rig()
    r.band()
    for i in range(3):
        for tid, style in (("arp", "arp_updown_16th"), ("keys", "house_piano_stabs"), ("perc", "conga_groove")):
            r.tool("generate_groove_track", track_id=f"{tid}_{i}", style_pattern=style)
    r.tool("set_loop_length", bars=16)
    for k in range(1, 9):
        r.tool("scene", action="save", slot=k)
    notes = sum(len(t.notes) for t in r.song.tracks.values())
    size = len(r.song.tracks)
    r.blocks(4)

    def cost(fn, n=15) -> float:
        ms = []
        for i in range(n):
            t0 = time.perf_counter()
            fn(i)
            ms.append((time.perf_counter() - t0) * 1e3)
            r.blocks(1)
        return sorted(ms)[len(ms) // 2]

    fader = cost(lambda i: r.st.set_mix("bass", gain=0.4 + 0.01 * i))
    r.tool("transform_notes", track_id="bass", operation="octave", amount=1)
    launch = cost(lambda i: r.tool("scene", action="launch", slot=1 + i % 8))
    # before notes were shared between states this took 317 and 262 ms on the same song
    check(fader < 60, f"a fader move on {size} tracks, {notes} notes and 8 scenes", f"{fader:.1f} ms")
    check(launch < 80, "launching a scene on that song", f"{launch:.1f} ms")

    text = json.loads(r.st.state_text())
    check(text == json.loads(json.dumps(r.st.state_msg())), "the state message built from cached notes is the full state")

    # every tool leaves the states before it alone, whatever it does to the notes it was given
    frozen = r.song
    before = frozen.model_dump_json()
    for name, a in (("transform_notes", dict(track_id="bass", operation="humanize", amount=0.8)),
                    ("transform_notes", dict(track_id="bass", operation="reverse")),
                    ("transform_notes", dict(track_id="drums", operation="thin", amount=0.5)),
                    ("transform_notes", dict(track_id="pad", operation="set_length", amount=8)),
                    ("set_session", dict(key="C")), ("set_loop_length", dict(bars=6)),
                    ("set_session", dict(progression=[{"chord": "Dm"}, {"chord": "G"}])),
                    ("compose_midi_notes", dict(track_id="bass", pattern="0:D2:1", mode="add")),
                    ("change_instrument_patch", dict(track_id="pad", params="cutoff=0.3", mutate=0.5)),
                    ("set_track_fx", dict(track_id="all", reverb_mix=0.4)), ("scene", dict(action="rename", slot=2, name="x")),
                    ("scene", dict(action="launch", slot=3)), ("mix_and_arrange", dict(action="duplicate", track_ids=["bass"])),
                    ("mix_and_arrange", dict(action="drop_to_bass_and_drums")), ("scene", dict(action="clear", slot=4))):
        res = r.tool(name, **a)
        check(res["ok"], f"{name} {a.get('operation') or a.get('action') or ''}".strip()) if not res["ok"] else None
    check(frozen.model_dump_json() == before, "fifteen edits later the state they started from is untouched")
    after = r.song.model_dump_json()
    n = len(r.st.store.history()["entries"])
    r.st.store.jump(0)
    check(not r.song.tracks, "back to the empty start of the history")
    r.st.store.jump(n)
    check(r.song.model_dump_json() == after, "and forward to exactly the same song")
    bad = r.st.store.get()
    bad.tracks["bass"].gain = 9.0
    bad.tracks["bass"].notes = [tools.NoteEvent.model_construct(beat=-3, duration=900, pitch=300, velocity=0)]
    r.st.store.commit(bad)
    t = r.song.tracks["bass"]
    check(t.gain == 1.5 and (t.notes[0].beat, t.notes[0].pitch, t.notes[0].velocity) == (0.0, 127, 1), "values out of range are still caught")


    print("  -- right after a start, while the drum kits are being built")
    import threading

    from backend.audio.instruments import drum_synth as ds
    names = list(dict.fromkeys(ds.PRESETS[p].get("kit", p) for p in ds.PRESETS))[-2:]
    kits, build, gate, begun = {n: ds._KITS.pop(n, None) for n in names}, ds._build_kit, threading.Event(), threading.Event()

    def slow(name: str) -> dict:
        if name == names[0]:
            begun.set()
            gate.wait(4)
        return kits[name] or build(name)
    ds._build_kit = slow
    busy = threading.Thread(target=ds.get_kit, args=(names[0],))
    busy.start()
    begun.wait(4)
    t0 = time.time()
    ds.get_kit(names[1])
    took = time.time() - t0
    gate.set()
    busy.join()
    ds._build_kit = build
    check(took < 2, "a sound that is needed now does not queue behind the ones being prepared", f"{took:.2f} s")


def scenes() -> None:
    np = __import__("numpy")
    r = Rig()
    r.band()
    r.tool("scene", action="save", slot=1, name="full")
    r.tool("mix_and_arrange", action="mute", track_ids=["drums", "pad"])
    r.tool("transform_notes", track_id="bass", operation="octave", amount=1)
    r.tool("scene", action="save", slot=2, name="break")
    r.to_beat(9.5)
    check(r.muted() == {"drums": True, "bass": False, "pad": True}, "the break: only the bass plays")
    r.tool("scene", action="launch", slot=1)
    old = r.rt("bass").clip
    r.to_beat(11.5)
    check(r.muted()["drums"] and r.rt("bass").clip is old and r.eng.pending, "launched mid-bar: neither notes nor mutes move yet")
    x = r.to_beat(12.4)
    check(not r.muted()["drums"] and r.rt("bass").clip is not old and not r.eng.pending, "on the bar line both change together")
    st = r.eng.stems = {}
    r.tool("mix_and_arrange", action="mute", track_ids=["drums"])
    r.to_beat(17)
    r.tool("mix_and_arrange", action="unmute", track_ids=["drums"])
    r.eng.stems = st = {}
    b0, t0 = r.eng.transport.beat, r.eng.timeline
    r.to_beat(21)
    r.eng.stems = None
    kick = np.concatenate(st["drums"], axis=1)[0]
    bar_at = int(round((20.0 - b0) * r.eng.transport.spb))
    check(float(np.abs(kick[:bar_at - 2]).max()) == 0.0 and float(np.abs(kick[bar_at:bar_at + 400]).max()) > 0.05,
          "drums that come back in start on the bar line, first kick included",
          f"peak {np.abs(kick[:bar_at - 2]).max():.3f} before, {np.abs(kick[bar_at:bar_at + 400]).max():.2f} in the 9 ms after")
    r.st.set_mix("drums", muted=True)
    r.blocks(1)
    check(r.muted()["drums"], "the M button is still heard at once")
    r.st.set_mix("drums", muted=False)
    r.tool("scene", action="launch", slot=2)
    r.st.set_mix("bass", gain=0.33)
    r.blocks(1)
    check(abs(r.rt("bass").gain - 0.33) < 1e-6 and not r.muted()["drums"], "a fader moved while a scene waits works at once, the scene still waits")
    r.to_beat(24.1)
    check(r.muted()["drums"] and abs(r.rt("bass").gain - 0.33) < 1e-6, "and the scene then lands with the fader where it was left")

    print("  -- a drop for a few bars")
    r.tool("scene", action="launch", slot=1)
    r.to_beat(29)
    r.tool("mix_and_arrange", action="drop_to_bass_and_drums", for_bars=2)
    r.to_beat(33)
    check(r.muted() == {"drums": False, "bass": False, "pad": True}, "dropped to bass and drums")
    r.to_beat(39.9)
    check(r.muted()["pad"], "it lasts two whole bars")
    r.to_beat(40.1)
    check(not r.muted()["pad"], "and ends on the bar line", f"beat {r.eng.transport.beat:.2f}")
    r.tool("mix_and_arrange", action="drop_to_bass_and_drums", for_bars=2)
    r.to_beat(45)
    r.tool("scene", action="launch", slot=2)
    r.to_beat(60)
    check(r.muted() == {"drums": True, "bass": False, "pad": True}, "a scene launched during a drop is left alone when the drop ends")
    r.tool("mix_and_arrange", action="bring_all_in")
    r.to_beat(65)
    r.tool("mix_and_arrange", action="drop_to_bass_and_drums", for_bars=8)
    r.tool("mix_and_arrange", action="mute", track_ids=["bass"], for_bars=2)
    r.to_beat(77)
    check(r.muted() == {"drums": False, "bass": False, "pad": True}, "a short mute inside a long drop ends on its own")
    r.st.transport("stop")
    r.blocks(4)
    check(not any(r.muted().values()), "stopping ends a drop, so the next start has the whole band")

    print("  -- waiting for the next 4 bars")
    r.tool("scene", action="launch", slot=1)
    r.st.transport("play")
    r.st.set_setting("launch_bars", 4)
    r.to_beat(5)
    res = r.tool("scene", action="launch", slot=2)
    q = r.st.telemetry()["queued"]
    check(res["ok"] and q == {"slot": "2", "bars": 3} and r.song.scene != "2", "with launch on 4 bars the scene waits", f"{res['result']}, {q}")
    r.st.set_mix("pad", gain=0.5)
    r.tool("set_track_fx", track_id="pad", reverb_mix=0.6)
    r.to_beat(15.8)
    check(not r.muted()["drums"], "still the old scene in bar 4")
    r.to_beat(16.1)
    check(r.muted()["drums"] and r.song.scene == "2" and r.st.telemetry()["queued"] is None, "it comes in on bar 5")
    r.tool("scene", action="launch", slot=1)
    r.tool("scene", action="launch", slot=1)
    check(r.st.telemetry()["queued"] is None, "pressing it again calls it off")
    r.tool("scene", action="launch", slot=1)
    r.st.undo()
    check(r.st.telemetry()["queued"] is None and r.song.scene == "2", "so does undo")
    r.tool("scene", action="launch", slot=1, every_bars=1)
    r.to_beat(20.1)
    check(r.song.scene == "1" and not r.muted()["drums"], "one launch can ask for the next bar anyway")
    r.st.set_setting("launch_bars", 1)


def keys() -> None:
    import numpy as np

    from backend.ai.music_theory import pitch_class
    from backend.audio import hum_to_midi, vocal_recorder
    from backend.audio.engine import RecordJob
    r = Rig()
    r.band()
    r.st.start_recording = lambda *a, **k: None
    r.tool("compose_midi_notes", track_id="lead", pattern="0:A4:1 4:C5:1 8:E5:1", length_bars=4)
    r.tool("record_vocal_loop", bars=2)
    job = RecordJob(bars=2, mode="vocal_record", track_id="vocal_1")
    job.bpm = 120.0
    n = int(2 * 4 * 0.5 * r.sr)
    t = np.arange(n + r.sr // 10) / r.sr
    voice = sum(a * np.sin(2 * np.pi * 220.0 * k * t) for k, a in ((1, .3), (2, .2), (3, .1), (4, .05))).astype(np.float32)
    r.st._finish_vocal(job, voice, n)
    r.tool("transform_vocal", track_id="vocal_1", vocal_preset="hard_tune")
    r.st.pool.submit(lambda: None).result()

    def settle() -> str:
        end = time.time() + 30
        t = r.song.tracks["vocal_1"]
        while time.time() < end:
            t = r.song.tracks["vocal_1"]
            if t.audio_clip_path == str(r.st.voice_path(t, r.song)):
                break
            time.sleep(0.02)
        return t.audio_clip_path

    def sung() -> float:
        y, sr = vocal_recorder.load_mono(settle())
        midi, _, _ = hum_to_midi.track_pitch(y, sr)
        return float(np.nanmedian(midi))

    home = settle()
    check(abs(sung() - 57) < 0.3, "the sung A is tuned in A minor", f"{sung():.2f}")
    r.tool("scene", action="save", slot=1)
    res = r.tool("set_session", key="C")
    s = r.song
    check([c.chord for c in s.progression] == ["Cm", "Ab", "Eb", "Bb"], "a new key moves the chords", " ".join(c.chord for c in s.progression))
    check([n.pitch for n in s.tracks["lead"].notes] == [72, 75, 79], "and the written line", res["result"])
    check(abs(sung() - 60) < 0.3 and settle() != home, "and the sung loop with it", f"MIDI {sung():.2f}, was 57")
    r.tool("scene", action="save", slot=2)
    r.tool("scene", action="launch", slot=1)
    s = r.song
    check((s.key, s.mode) == ("A", "minor") and [c.chord for c in s.progression] == ["Am", "F", "C", "G"]
          and s.tracks["vocal_1"].audio_clip_path == home, "scene 1 brings its own key back, sung loop included, in one step")
    r.tool("scene", action="launch", slot=2)
    check(r.song.key == "C" and abs(sung() - 60) < 0.3, "scene 2 its own")
    for k in ("D", "E", "A"):
        r.tool("set_session", key=k)
    check(r.song.tracks["vocal_1"].transpose == 0 and settle() == home, "round the keys and home again: the original loop, not a copy of a copy")
    r.tool("transform_vocal", track_id="vocal_1", vocal_preset="gospel_stack")
    stack = settle()
    r.tool("set_session", mode="major", progression=["A", "D", "E", "A"])
    check(settle() != stack, "harmonies are sung again when only the scale changes")
    old = r.st.store.get()
    old.scenes["1"].key = old.scenes["1"].mode = None
    r.st.store.commit(old)
    r.tool("scene", action="launch", slot=1)
    check(r.song.key == "A" and r.song.mode == "major", "a scene saved before scenes had keys leaves the key alone")
    check(all(pitch_class(c.chord) in (9, 5, 0, 7) for c in r.song.progression), "and still brings its chords")


def fades() -> None:
    import numpy as np
    r = Rig()
    r.band()
    r.to_beat(5)

    def level(tid: str, a: float, b: float) -> float:
        r.to_beat(a)
        r.eng.stems = {}
        r.to_beat(b)
        x = np.concatenate(r.eng.stems[tid], axis=1)
        r.eng.stems = None
        return r.rms(x)

    full = level("pad", 5, 7)
    res = r.tool("fade", action="fade_out", track_ids=["pad"], bars=4)
    check(res["ok"] and abs(level("pad", 7, 7.9) / full - 1) < 0.5, "a fade waits for the bar line", res["result"])
    a, b, c = level("pad", 10, 12), level("pad", 16, 18), level("pad", 22, 23.5)
    check(full > a > b > c, "fade out over 4 bars: quieter all the way", f"{full:.4f} {a:.4f} {b:.4f} {c:.5f}")
    check(r.st.telemetry()["fades"][0]["track"] == "pad", "the display hears about it", str(r.st.telemetry()["fades"]))
    r.to_beat(24.2)
    check(r.song.tracks["pad"].muted and r.muted()["pad"], "then the track is muted")
    r.to_beat(25)
    check(not r.eng.fades() and r.rt("pad").fade == 1.0, "and the fade has let go of it")
    r.tool("fade", action="fade_in", track_ids=["pad"], bars=2)
    check(r.muted()["pad"], "fade in: silent until the bar line")
    lo, hi = level("pad", 28.2, 30), level("pad", 34, 36)
    after = level("pad", 37, 39)
    check(not r.song.tracks["pad"].muted and 0 < lo < hi < after * 1.6 and not r.eng.fades(), "up over two bars", f"{lo:.4f} {hi:.4f} {after:.4f}")
    r.tool("fade", action="filter_sweep", track_ids=["pad"], bars=8)
    r.to_beat(41)
    moving = [f["track"] for f in r.eng.fades()]
    res = r.tool("fade", action="stop")
    r.blocks(2)
    check(moving == ["pad"] and res["ok"] and not r.eng.fades(), "stop calls off what is moving", res["result"])
    check(not r.tool("fade", action="stop")["ok"], "and says so when nothing moves")
    r.tool("fade", action="fade_out", track_ids=["bass"], bars=8)
    r.to_beat(50)
    r.st.undo()
    r.blocks(2)
    check(not r.eng.fades() and not r.song.tracks["bass"].muted and r.rt("bass").fade == 1.0 and "Stopped the fade" in r.toasts(),
          "undo stops a running fade and leaves the track as it was")
    r.to_beat(80)
    check(not r.song.tracks["bass"].muted, "and nothing mutes it later")

    def bright(a: float, b: float, tid: str = "drums") -> float:
        r.to_beat(a)
        r.eng.stems = {}
        r.to_beat(b)
        x = np.concatenate(r.eng.stems[tid], axis=1)[0]
        r.eng.stems = None
        spec = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / r.sr)
        return float(spec[f > 2000].sum() / spec.sum())

    base = bright(80, 84)
    r.tool("fade", action="close_filter", track_ids=["drums"], bars=2)
    shut = bright(90, 91.9)
    r.to_beat(93)
    stays = bright(93, 97)
    check(base > 5 * shut and r.song.tracks["drums"].fx.lowpass_hz == 220.0 and stays < base / 5 and not r.eng.fades(),
          "close the filter over two bars: it stays closed", f"highs {base:.4f} -> {shut:.5f} -> {stays:.5f}")
    r.tool("fade", action="open_filter", track_ids=["drums"], bars=2)
    r.to_beat(109)
    check(bright(109, 113) > base / 2 and r.song.tracks["drums"].fx.lowpass_hz == 18000.0, "and opens again")

    def lows(a: float, b: float) -> float:
        r.to_beat(a)
        x = r.to_beat(b)[0]
        spec = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / r.sr)
        return float(spec[f < 150].sum() / len(x))

    normal = lows(116, 120)
    r.tool("fade", action="build_up", bars=4)                # from the bar line at 124 to the one at 140
    top = lows(138, 139.9)
    slam = lows(140.1, 144)
    check(top < normal / 20 and slam > normal / 2, "a build-up drains the lows and slams them back on the bar", f"{normal:.3g} -> {top:.3g} -> {slam:.3g}")
    r.tool("fade", action="fade_out", bars=2)                # 148 to 156
    r.to_beat(154.5)
    mix = r.rms(r.blocks(20))
    for _ in range(400):
        r.blocks(1)
        if not r.eng.transport.playing:
            break
    check(not r.song.playing and not any(t.muted for t in r.song.tracks.values()) and mix < 0.02, "fading out everything ends the song and stops, nothing is left muted", f"level {mix:.4f}")
    tail = np.abs(r.blocks(300)).max()
    check(tail < 0.05, "no burst after the end", f"peak {tail:.4f}")
    r.tool("fade", action="fade_in", bars=2)
    r.blocks(4)
    first = r.rms(r.to_beat(1.0))
    r.to_beat(9)
    check(r.song.playing and first < r.rms(r.to_beat(12)) / 5, "fading in from silence starts the loop on its first bar", f"first beat {first:.4f}")
    check(not r.tool("fade", action="wobble")["ok"], "an unknown move is refused")


def loops() -> None:
    r = Rig()
    r.band()
    r.tool("compose_midi_notes", track_id="lead", pattern="0:A4:1 7:C5:3", length_bars=2)
    r.tool("set_loop_length", bars=12)
    s = r.song
    check({t.length_bars for t in s.tracks.values()} == {12}, "a 12-bar loop: every part is 12 bars", str({k: t.length_bars for k, t in s.tracks.items()}))
    check([n.beat for n in s.tracks["lead"].notes] == [0, 7, 8, 15, 16, 23, 24, 31, 32, 39, 40, 47], "a 2-bar line goes round six times")
    check(len(s.progression) == 4, "four chords fit into it as they are")
    r.tool("set_loop_length", bars=6)
    check([(c.chord, c.bars) for c in r.song.progression] == [("Am", 1), ("F", 1), ("C", 1), ("G", 1), ("Am", 1), ("F", 1)], "six bars: the chords start over in the middle")
    r.tool("set_session", progression=["Dm", "G", "C", "A"])
    check(all(t.length_bars == 6 for t in r.song.tracks.values()), "new chords keep the length that was asked for")
    r.tool("set_loop_length", bars=1)
    ok = all(n.beat < 4 and n.beat + n.duration <= 4.0001 for t in r.song.tracks.values() for n in t.notes)
    check(ok and [c.chord for c in r.song.progression] == ["Dm"], "one bar: everything is cut to fit")
    r.st.undo()
    r.st.undo()
    r.st.undo()
    check(all(t.length_bars == 12 for t in r.song.tracks.values()) or r.song.tracks["lead"].length_bars == 6, "undo brings the length back")


def performance() -> None:
    import numpy as np
    import soundfile as sf
    r = Rig()
    r.band()
    r.eng.metronome = True
    r.to_beat(6)
    r.st.hotkey("record")
    check(r.st.performing and r.st.telemetry()["live_rec"] == {"on": False, "seconds": 0.0}, "armed: it begins on the bar line")
    heard = r.to_beat(8)
    r.st.engine.set_duck(True)                       # talking to Helium during the show
    r.to_beat(12)
    r.st.engine.set_duck(False)
    r.tool("mix_and_arrange", action="mute", track_ids=["bass"])
    r.to_beat(24)
    p = r.st._performance
    r.st.transport("stop")
    r.blocks(int(4 * r.sr / r.n))
    p.wait()
    r.st.pool.submit(lambda: None).result()
    files = [m for m in r.msgs if m.get("type") == "export"][-1]["files"]
    x, sr = sf.read(str(p.path), always_2d=True)
    secs = 16 * 0.5 + 2.5
    check(files[0]["kind"] == "live" and sf.info(str(p.path)).subtype == "PCM_24" and abs(len(x) / sr - secs) < 0.05,
          "from bar 3 to the stop, plus the tail", f"{len(x) / sr:.2f} s, expected {secs:.2f}")
    kick = np.abs(x[:600]).max()
    check(kick > 0.05, "the file starts on the kick", f"peak {kick:.2f} in the first 14 ms")
    spb = int(sr * 0.5)
    ducked, plain = r.rms(x[spb:3 * spb]), r.rms(x[8 * spb:10 * spb])
    check(ducked > plain * 0.7, "talking over it is not on the recording", f"{ducked:.3f} while talking, {plain:.3f} after")
    r.blocks(1)                                      # it lets go between two blocks
    check(not r.st.performing and r.eng.tap is None, "the recorder has let go of the engine")
    r.eng.metronome = False
    r.st.record_performance(True)
    p = r.st._performance
    r.st.record_performance(False)
    p.wait()
    check("Nothing was played, so nothing was recorded" in r.toasts(), "an empty recording leaves no file")


def sessions() -> None:
    import logging
    from backend.state.store import AUTOSAVE, StateStore
    logging.getLogger("helium.store").setLevel(logging.ERROR)
    r = Rig()
    r.band()
    folder = Path(tempfile.mkdtemp(prefix="helium-store-"))
    s = StateStore(folder, autosave=True)
    s.commit(r.song)
    s._write_autosave()
    auto = folder / f"{AUTOSAVE}.json"
    s2 = StateStore(folder)
    check(s2.restore_autosave() and list(s2.song.tracks) == list(r.song.tracks) and not s2.song.playing and s2.notice is None, "the last loop comes back")
    auto.write_text(auto.read_text(encoding="utf-8")[:3000], encoding="utf-8")       # what a crash in mid-write used to leave
    s3 = StateStore(folder)
    ok = s3.restore_autosave()
    kept = list(folder.glob("*.damaged-*"))
    check(ok and list(s3.song.tracks) == list(r.song.tracks) and s3.notice and len(kept) == 1, "a broken autosave falls back to the run before and is kept", s3.notice or "")
    check(s3.list_sessions() == [], "none of these files shows up as a session")
    import backend.state.store as store_mod
    real = store_mod.write_atomic
    try:
        import backend.files as files
        old = files.os.replace
        s3.save("song")
        good = (folder / "song.json").read_text(encoding="utf-8")

        def crash(*a):
            raise OSError("disk full")
        files.os.replace = crash
        try:
            s3.save("song")
        except OSError:
            pass
        finally:
            files.os.replace = old
        check((folder / "song.json").read_text(encoding="utf-8") == good and not list(folder.glob(".*tmp")), "a save that fails half-way leaves the old session whole")
    finally:
        store_mod.write_atomic = real

    print("  -- where the data lives")
    from backend.files import pick_data_dir
    app, home = folder / "app", folder / "home"
    (app / "data" / "sessions").mkdir(parents=True)
    keep = {k: os.environ.pop(k, None) for k in ("HELIUM_DATA_DIR", "XDG_DATA_HOME", "LOCALAPPDATA", "HOME")}
    os.environ.update(XDG_DATA_HOME=str(home), LOCALAPPDATA=str(home), HOME=str(home))
    try:
        fresh = pick_data_dir(app)
        check(home in fresh.parents, "a new download uses the folder of the user, not its own", fresh.name)
        (app / "data" / "sessions" / "mine.json").write_text("{}", encoding="utf-8")
        check(pick_data_dir(app) == app / "data", "a folder that already holds work stays where it is")
        os.environ["HELIUM_DATA_DIR"] = str(folder / "chosen")
        check(pick_data_dir(app) == folder / "chosen", "HELIUM_DATA_DIR decides over both")
    finally:
        for k, v in keep.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    from backend import config
    song = r.st.store.get()
    here = config.RECORDINGS_DIR / "moved-take.wav"
    here.write_bytes(b"x")
    song.tracks["pad"].raw_clip_path = "/an/old/download/data/recordings/moved-take.wav"
    song.tracks["bass"].raw_clip_path = "C:\\old\\data\\recordings\\moved-take.wav"
    song.tracks["drums"].raw_clip_path = "/gone/other.wav"
    s3.commit(song)
    s3.save("moved")
    s3.load("moved")
    got = {k: t.raw_clip_path for k, t in s3.song.tracks.items()}
    check(got["pad"] == got["bass"] == str(here) and got["drums"] == "/gone/other.wav", "takes are found again after the data folder moved")


def commands() -> None:
    """Commands that need no model, and replies that arrive piece by piece (from a pretend OpenRouter)."""
    from backend.ai.quick import quick_command
    r = Rig()
    r.band()
    for tid, style in (("guitar", "guitar_strum"), ("guitar_2", "guitar_arpeggio")):
        r.tool("generate_groove_track", track_id=tid, style_pattern=style)
    r.tool("scene", action="save", slot=1, name="Verse")
    r.tool("scene", action="save", slot=2, name="the drop")
    q = lambda text: quick_command(text, r.song)                                             # noqa: E731
    mix = lambda action, *ids, **kw: [("mix_and_arrange", {"action": action, "track_ids": list(ids), **kw})]   # noqa: E731
    known = {
        "Can you please make it eight bars?": [("set_loop_length", {"bars": 8})], "Twelve bars, please.": [("set_loop_length", {"bars": 12})],
        "make it a 12-bar loop": [("set_loop_length", {"bars": 12})], "Make it eight bars, huh?": [("set_loop_length", {"bars": 8})],
        "Mute the bass.": mix("mute", "bass"), "mute the bass and the pad for two bars": mix("mute", "bass", "pad", for_bars=2),
        "Bring the drums back in": mix("unmute", "drums"), "bring everything back": [("mix_and_arrange", {"action": "bring_all_in"})],
        "go to the verse": [("scene", {"action": "launch", "slot": 1})], "Go to the drop!": [("scene", {"action": "launch", "slot": 2})],
        "scene two": [("scene", {"action": "launch", "slot": 2})], "set the tempo to one twenty four": [("set_session", {"bpm": 124})],
        "change the key to F sharp": [("set_session", {"key": "F#"})], "undo that": [("undo_last_change", {})],
        "fade out the pad over 8 bars": [("fade", {"action": "fade_out", "bars": 8, "track_ids": ["pad"]})],
        "build up over four bars": [("fade", {"action": "build_up", "bars": 4})],
        "chords Am7 D/F# G C": [("set_session", {"progression": [{"chord": c, "bars": 1} for c in ("Am7", "D/F#", "G", "C")]})],
        "mute the drums and then go to scene 1": mix("mute", "drums") + [("scene", {"action": "launch", "slot": 1})],
    }
    wrong = {t: q(t) for t, want in known.items() if q(t) != want}
    check(not wrong, f"{len(known)} plain commands are understood without a model", str(wrong or ""))
    unsure = ("Mute the flute.", "mute the snare", "Where's the kick, man?", "Bring in a bassline.", "Now fade in a solo.", "make it darker",
              "make the bass louder and funkier", "don't mute the bass", "change the key to A major", "Remove what's running.", "drop",
              "So is it 12 bars and I can sing later with 12 bars?", "make the first four bars quieter", "stop the bass", "play some nice chords",
              "Make it a slower, more nervous system reset handpan beat.", "go to the bridge", "mute the guitars", "louder", "remove everything",
              "chords that are more jazzy", "make it more like a scene 2 vibe", "record 4 bars")
    taken = {t: q(t) for t in unsure if q(t)}
    check(not taken, f"{len(unsure)} phrases that need an ear are left to Helium", str(taken or ""))

    print("  -- replies that arrive in pieces")
    import http.server
    import threading

    from backend import config
    from backend.ai import agent as agent_mod
    seen: list[dict] = []
    ports: list[int] = []
    script: list = []
    cut = threading.Event()

    class Router(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            ports.append(self.client_address[1])
            what = script.pop(0)
            if isinstance(what, tuple):
                raw = json.dumps(what[1]).encode()
                self.send_response(what[0])
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def send(text: str):
                raw = text.encode()
                self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
                self.wfile.flush()
            try:
                send(": OPENROUTER PROCESSING\n\n")
                for item in what:
                    if isinstance(item, (int, float)):
                        time.sleep(item)
                        continue
                    send("data: " + (item if isinstance(item, str) else json.dumps(item)) + "\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                cut.set()
                self.close_connection = True

    def d(**delta) -> dict:
        return {"choices": [{"index": 0, "delta": delta}]}

    def tool(i, args, name=None, tid=None) -> dict:
        return d(tool_calls=[{"index": i, **({"id": tid, "type": "function"} if tid else {}),
                              "function": {**({"name": name} if name else {}), "arguments": args}}])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Router)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    config.OPENROUTER_URL = f"http://127.0.0.1:{server.server_port}/api/v1/chat/completions"
    os.environ.update(HELIUM_PROVIDER="openrouter", OPENROUTER_API_KEY="sk-or-test")
    wav = b"RIFF" + b"\0" * 60
    try:
        ag = r.st.agent
        ag.warm()
        end = [{"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 5, "cost": 0.001}}, "[DONE]"]
        script.append([d(role="assistant", reasoning_details=[{"type": "reasoning.text", "text": "The pro", "index": 0}]),
                       d(reasoning_details=[{"type": "reasoning.text", "text": "ducer wants", "index": 0, "signature": "S1"}]),
                       d(reasoning_details=[{"type": "reasoning.encrypted", "data": "XYZ", "index": 1}]),
                       d(content="HEARD: make the "), d(content="bass funkier\nSlap's"), d(content=" in."),
                       tool(0, '{"track_id": "ba', "transform_notes", "call_1"), tool(0, 'ss", "operation": "octave", "amount": 1}'),
                       tool(1, '{"track_id":"pad","reverb_mix":0.5}', "set_track_fx", "call_2")] + end)
        updates: list[dict] = []
        low = [n.pitch for n in r.song.tracks["bass"].notes]
        res = ag.run(wav=wav, on_update=lambda **k: updates.append(k))
        check(res["transcript"] == "make the bass funkier" and res["reply"] == "Slap's in." and [t["ok"] for t in res["tool_calls"]] == [True, True]
              and [n.pitch for n in r.song.tracks["bass"].notes] == [p + 12 for p in low], "a reply in pieces is put together and carried out", str(res["error"] or ""))
        check(updates and updates[0].get("transcript") == "make the bass funkier" and not updates[0].get("tool_calls"), "what was heard shows before the rest is there")
        n_undo = r.st.store.history()["index"]
        script.append([d(content="HEARD: mute the bass\n"), 1.0, d(content="Bass is out.")] + [x for _ in range(30) for x in (d(content="."), 0.05)] + end)
        t0 = time.time()
        res = ag.run(wav=wav)
        took = time.time() - t0
        check(took < 0.8 and r.song.tracks["bass"].muted and res["reply"] == "Muted bass." and res["transcript"] == "mute the bass",
              "a plain command is done as soon as it was heard, not when the reply is through", f"{took * 1000:.0f} ms of a 2.5 s reply")
        check(cut.wait(5), "and the rest of the reply is called off")
        check(r.st.store.history()["index"] == n_undo + 1, "it is one step in the history")
        script.append([d(content="On it."), tool(0, "{}", "undo_last_change", "call_3")] + end)
        ag.run(text="hmm, that was not it, take the bass thing back")
        msgs = seen[-1]["messages"]
        check(any("reasoning_details" in m and m["reasoning_details"] == [{"type": "reasoning.text", "text": "The producer wants", "index": 0, "signature": "S1"},
                                                                          {"type": "reasoning.encrypted", "data": "XYZ", "index": 1}] for m in msgs),
              "thoughts go back to the model unbroken")
        roles = [m["role"] for m in msgs]
        check(roles == ["system", "user", "assistant", "tool", "tool", "user"] and "mute the bass" in json.dumps(msgs[-1]), "the conversation has no hole, and Helium is told what happened without it", str(roles))
        script.append([d(content="Nice."), *end])
        ag.run(text="how does it sound to you")
        check(ports[-1] == ports[-2] and ports[1] == ports[0], "the connection is kept between commands", str(ports))
        script.append((402, {"error": {"message": "Insufficient credits", "code": 402}}))
        check("out of credit" in (ag.run(text="something new")["error"] or ""), "an account without credit is explained")
        script.append([d(content="On "), {"error": {"code": 502, "message": "Provider disconnected"}, "choices": [{"delta": {}, "finish_reason": "error"}]}])
        res = ag.run(text="something else")
        check(res["error"] and not res["tool_calls"], "a reply that breaks off is an error, not half a command", res["error"])
        r.st.prompt("twelve bars please")
        time.sleep(0.3)
        check({t.length_bars for t in r.song.tracks.values()} == {12} and len(seen) == 6, "typed plain commands never leave the computer")
        server.shutdown()
        server.server_close()
        res = ag.run(text="anyone there")
        check("reach" in (res["error"] or ""), "without a connection it says so", res["error"] or "")
    finally:
        os.environ["HELIUM_PROVIDER"] = "none"

    print("  -- the key typed into the settings")
    os.environ.pop("HELIUM_PROVIDER")
    for k in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        os.environ[k] = ""
    import backend.studio as studio_mod
    asked: list[tuple] = []
    studio_mod.check_key = lambda service, key: (asked.append((service, key)), (not key.endswith("bad"), "checked"))[1]
    check(not r.st.config()["has_api_key"], "no key to begin with")
    r.msgs.clear()
    r.st.set_api_key("hello")
    r.st.set_api_key("sk-or-v1-bad")
    check(not config.saved_key() and [m["ok"] for m in r.msgs if m["type"] == "key_result"] == [False, False], "nonsense and refused keys are not kept")
    r.st.set_api_key("  sk-or-v1-good\n")
    check(config.openrouter_key() == "sk-or-v1-good" and r.st.config()["has_api_key"] and r.st.config()["key_source"] == "app" and config.provider() == "openrouter",
          "a good one works at once, without a restart")
    config._saved_key = None
    check(config.openrouter_key() == "sk-or-v1-good" and (os.name == "nt" or (config.KEY_PATH.stat().st_mode & 0o777) == 0o600), "it is there after a restart, readable by its owner only")
    check("sk-or-v1" not in json.dumps(r.msgs) + json.dumps(r.st.hello()), "and never sent to the browser")
    os.environ["GEMINI_API_KEY"] = "AIzaEnv"
    check(config.provider() == "openrouter", "it wins over the one in backend/.env")
    r.st.set_api_key("")
    check(config.provider() == "gemini" and not config.KEY_PATH.exists() and r.st.config()["key_source"] == "env", "forgetting it brings that one back")
    os.environ.update(GEMINI_API_KEY="", HELIUM_PROVIDER="none")
    assert agent_mod.NO_KEY


def midi() -> None:
    import mido

    from backend.config import settings
    r = Rig()
    r.band()
    r.tool("generate_groove_track", track_id="lead", style_pattern="bell_ostinato")
    r.tool("scene", action="save", slot=1)
    r.tool("mix_and_arrange", action="mute", track_ids=["drums"])
    r.tool("scene", action="save", slot=2)
    r.to_beat(5)
    m, st = r.st.midi, r.st
    send = lambda kind, **k: m.message(mido.Message(kind, **k))                             # noqa: E731

    def settle(n: int = 40) -> None:
        for _ in range(n):
            r.blocks(1)
            time.sleep(0.002)

    hum = r.song.tracks["lead"].model_copy(update={"id": "hum_1", "origin": "hum"})
    song = st.store.get()
    song.tracks = {"hum_1": hum, **song.tracks}
    st.commit(song, label="a hummed part, made first")
    check(st._strip(1).id == "drums" and st._strip(len(song.tracks)).id == "hum_1", "strips are numbered as on screen: the band first", str([st._strip(i + 1).id for i in range(len(song.tracks))]))
    st.undo(quiet=True)
    st.midi_command("learn", "fader:2")
    check(st.midi_msg()["learning"] == "fader:2", "a control waits to be taught")
    send("control_change", channel=0, control=21, value=5)
    st.midi_command("learn", "scene:1")
    send("note_on", channel=9, note=36, velocity=100)
    st.midi_command("learn", "nonsense:1")
    check(st.midi_msg()["learning"] is None and st.midi_msg()["map"] == {"cc:0:21": "fader:2", "note:9:36": "scene:1"}, "a knob and a pad are taught", str(st.midi_msg()["map"]))
    gain = r.song.tracks["bass"].gain
    send("control_change", channel=0, control=21, value=10)
    m.ride()
    check(r.song.tracks["bass"].gain == gain, "a fader that stands elsewhere does not make the level jump")
    for v in range(12, 128, 4):
        send("control_change", channel=0, control=21, value=v)
        m.ride()
    check(abs(r.song.tracks["bass"].gain - 124 / 127 * 1.2) < 0.02, "once it meets the level it takes it along", f"{gain:.2f} -> {r.song.tracks['bass'].gain:.2f}")
    st.set_mix("bass", gain=0.3)
    send("control_change", channel=0, control=21, value=122)
    m.ride()
    check(r.song.tracks["bass"].gain == 0.3, "moved on screen since: it has to meet the level again")
    send("note_on", channel=9, note=36, velocity=100)
    settle()
    check(r.song.scene == "1", "the pad launches its scene")
    check(not r.st.played.notes, "a taught pad plays no note")
    st.midi_command("forget", "scene:1")
    settings.flush()
    check(json.loads((Path(os.environ["HELIUM_DATA_DIR"]) / "settings.json").read_text())["midi_map"] == {"cc:0:21": "fader:2"}, "the map is kept for next time")

    print("  -- a keyboard")
    r.tool("compose_midi_notes", track_id="keys", pattern="0:C2:0.1:1", preset="grand_piano", length_bars=2)
    r.to_beat(24.01)
    r.eng.stems = {}
    r.blocks(20)
    send("note_on", channel=0, note=60, velocity=110)
    r.blocks(2)
    k = len(r.eng.stems["keys"])
    r.blocks(20)
    x = r.np.concatenate(r.eng.stems["keys"], axis=1)[0]
    r.eng.stems = None
    onset = int(r.np.argmax(r.np.abs(x[18 * r.n:]) > 0.003)) - 2 * r.n
    check(st.armed == "keys" and 0 <= onset < 2 * r.n, "it plays the newest part, heard within a block", f"{onset / r.sr * 1000:.1f} ms after the key, {k} blocks in")
    send("control_change", channel=0, control=64, value=127)
    send("note_off", channel=0, note=60)
    check(m._ringing == {60}, "the pedal holds a released key")
    send("control_change", channel=0, control=64, value=0)
    check(not m._ringing, "until it is let go")
    st.midi_command("arm", "bass")
    check(st.armed == "bass", "another track can be armed")
    st.midi_command("arm", "keys")
    seen: list[float] = []
    fader = r.eng._fader
    r.eng._fader = lambda *a: (seen.append(st.audible_beat()), fader(*a))[1]
    before = st.audible_beat()
    r.blocks(1)
    r.eng._fader = fader
    check(bool(seen) and set(seen) == {before} and st.audible_beat() > before, "the beat others are told does not run ahead inside a block", f"{before:.3f} {sorted(set(seen))}")
    st.played.clear()
    tune = {32.0: 60, 33.0: 64, 34.52: 67, 36.0: 72, 39.98: 60}                              # the last one a hair before the loop comes round
    for beat, pitch in tune.items():
        r.to_beat(beat)
        send("note_on", channel=0, note=pitch, velocity=90)
        r.to_beat(beat + 0.4)
        send("note_off", channel=0, note=pitch)
    res = r.tool("keep_played", mode="replace")
    got = [(n.beat, n.pitch) for n in r.song.tracks["keys"].notes]
    check(res["ok"] and got == [(0.0, 60), (1.0, 64), (2.5, 67), (4.0, 72)], "what was played is kept as notes, on the grid", str(got))
    r.tool("transform_notes", track_id="keys", operation="clear_range", from_beat=0, to_beat=2)
    r.tool("keep_played")
    check(len(r.song.tracks["keys"].notes) == 4, "or added to the line that is there")
    st.midi_command("arm", "pad")
    check(not r.tool("keep_played", track_id="pad")["ok"], "nothing played on a track, nothing to keep")

    print("  -- the system")
    from backend.audio import midi_system
    from backend.audio.instruments import midi_out
    answers = [-304, -304, 0]                                # what a Mac says when its MIDI service is down, then up
    down = midi_system.Service(lambda: answers.pop(0), lambda: time.sleep(1), retry_s=0.3)
    real, get_names = midi_system.ready, mido.get_input_names
    asked: list[int] = []
    midi_system.ready, mido.get_input_names = down.ready, lambda: asked.append(1) or []
    tried, midi_out._tried = midi_out._tried, False
    try:
        m.scan()
        stopped = False
    except RuntimeError:
        stopped = True
    check(stopped and not asked and not midi_out.available() and not midi_out._tried, "without a MIDI service the MIDI library is left alone", str(midi_out.port_error()))
    t0 = time.time()
    while not down.ready() and time.time() - t0 < 5:
        time.sleep(0.02)
    m.scan()
    check(bool(asked), "and used as soon as the service answers", f"{time.time() - t0:.1f} s later")
    mido.get_input_names = lambda: [None]                    # a Mac lists a box like this while it is being pulled out
    try:
        m.scan()
        passed = True
    except Exception as e:
        passed = False
        print(f"  --   {type(e).__name__}: {e}")
    check(passed, "a port that has lost its name is passed over")
    midi_system.ready, mido.get_input_names, midi_out._tried = real, get_names, tried

    if sys.platform.startswith("linux") or sys.platform == "darwin":
        def until(test, seconds: float = 10) -> bool:
            end = time.time() + seconds
            while time.time() < end:
                m.scan()
                if test():
                    return True
                time.sleep(0.2)
            return False

        try:
            t0 = time.time()
            while not midi_system.ready() and time.time() - t0 < 30:
                time.sleep(0.2)
            m.scan()
        except Exception as e:
            print(f"  --   no MIDI on this machine ({e})")
            return
        box = subprocess.Popen([sys.executable, "-c", BOX], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            if not check(box.stdout.readline().strip() == "plugged in", "another program can offer a MIDI port"):
                return
            here = lambda: [n for n in m.inputs if "Helium test box" in n or "RtMidi" in n]     # noqa: E731
            if not check(until(lambda: bool(here())), "a box that is plugged in is found while running", str(m.inputs)):
                print(f"  --   ports: {mido.get_input_names()}")
            st.midi_command("learn", "scene:2")
            box.stdin.write("hit\n")
            box.stdin.flush()
            check(until(lambda: st.midi.learning is None, 5), "and what is played on it arrives", str(m.map))
        finally:
            box.stdin.close()
            box.wait(10)
        check(until(lambda: not here()), "and dropped when it is pulled out", str(m.inputs))


BOX = """
import sys, time, mido
from backend.audio import midi_system
while not midi_system.ready():
    time.sleep(0.2)
port = mido.open_output("Helium test box", virtual=True)
print("plugged in", flush=True)
for line in sys.stdin:
    port.send(mido.Message("note_on", channel=9, note=40, velocity=100))
port.close()
"""


GROUPS = {f.__name__: f for f in (edits, scenes, keys, fades, loops, performance, sessions, commands, midi)}


def main() -> int:
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    if "--here" in sys.argv:                                 # one group, in this process
        t0 = time.time()
        print(f"\n== {names[0]} ==")
        GROUPS[names[0]]()
        print(f"{names[0]}: {'pass' if not FAILS else 'FAIL: ' + '; '.join(FAILS)}  ({time.time() - t0:.1f} s)", flush=True)
        os._exit(1 if FAILS else 0)
    names = names or list(GROUPS)
    from concurrent.futures import ThreadPoolExecutor

    def one(name: str) -> int:
        with tempfile.TemporaryDirectory(prefix="helium-live-", ignore_cleanup_errors=True) as data:
            env = dict(os.environ, HELIUM_DATA_DIR=data, HELIUM_PROVIDER="none", AUDIO_OUTPUT_DEVICE="none", PYTHONUTF8="1")
            p = subprocess.run([sys.executable, "-m", "backend.test_live", name, "--here"], cwd=ROOT, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(p.stdout.decode("utf-8", "replace"), flush=True)
        return p.returncode

    with ThreadPoolExecutor(min(len(names), max(1, (os.cpu_count() or 2) // 2))) as pool:
        codes = list(pool.map(one, names))
    bad = [n for n, c in zip(names, codes) if c]
    print(f"\nLIVE CHECK: {'PASS' if not bad else 'FAIL in ' + ', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
