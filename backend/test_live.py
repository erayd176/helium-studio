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
    check(not r.st.performing and r.eng.tap is None, "the recorder has let go of the engine")
    r.eng.metronome = False
    r.st.record_performance(True)
    r.st.record_performance(False)
    time.sleep(0.2)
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


GROUPS = {f.__name__: f for f in (edits, scenes, keys, fades, loops, performance, sessions)}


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
