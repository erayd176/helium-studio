"""End-to-end check of the real server.

    python -m scripts.e2e_check            # starts its own server on a free port, then stops it
    python -m scripts.e2e_check --takes    # only the take-timing matrix: hum, beatbox and singing
                                           # at 2, 4 and 8 bars, from a standstill and while playing

Both run in real time, so they are made of parts that do not depend on each other, each with a
server of its own. With 8 or more processor cores the parts run side by side (--jobs N decides
otherwise); --part NAME runs a single one.

It never touches your sessions or settings: the server it starts uses a throw-away data
folder, a silent audio output and the browser-microphone path. A WebSocket client then
does what the UI does: reads the catalog, builds a band, changes sounds, auditions, saves
and launches scenes, walks the history, and "hums" and "beatboxes" by streaming synthetic
microphone audio in time with the server's count-in.

No model key is used: the Helium agent is switched off for this run (HELIUM_PROVIDER=none),
so nothing is sent to any outside service.
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR = 44100
FAILS: list[str] = []


def check(ok: bool, what: str, detail: str = "") -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {what}" + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(what)
    return bool(ok)


def check_speed(ok: bool, what: str, detail: str = "") -> bool:
    """Real-time speed. HELIUM_CHECK_SPEED=report only reports it: shared CI machines stall at random."""
    if not ok and os.getenv("HELIUM_CHECK_SPEED") == "report":
        print(f"  slow {what}" + (f"  [{detail}]" if detail else ""), flush=True)
        return False
    return check(ok, what, detail)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.hello: dict = {}
        self.song: dict = {}
        self.rev = -1
        self.tele: dict = {}
        self.tele_at = 0.0
        self._pulse: collections.deque = collections.deque()    # (heard at, beat at second zero) of the last messages
        self.late: list[float] = []             # how late each of them was, in ms
        self.history: dict = {}
        self.countdown: dict = {}
        self.toasts: list[dict] = []
        self.rec_beat: float | None = None
        self.rec_at = 0.0
        self.armed_left = 0.0
        self.actions: list[dict] = []
        self.last: dict[str, dict] = {}         # newest message of the kinds that are only looked up
        self.mic_fn = None                      # beat -> midi pitch (None = silence) / ("hit", kind)
        self._phase = 0.0
        self._task = None
        self._mic = None

    async def start(self):
        self._task = asyncio.create_task(self._reader())
        await self.wait(lambda: self.hello and self.song, 10, "hello + state")
        await self.send(type="mic_format", sample_rate=SR)
        self._mic = asyncio.create_task(self._mic_loop())

    async def stop(self):
        if self.late:                                        # tells a busy machine from a fault
            print(f"       (position messages came up to {max(self.late):.0f} ms late, {sum(x > 40 for x in self.late)} of {len(self.late)} by more than 40 ms)")
        for t in (self._task, self._mic):
            if t:
                t.cancel()

    async def _reader(self):
        async for raw in self.ws:
            m = json.loads(raw)
            k = m.get("type")
            if k == "hello":
                self.hello = m
                self.history = m.get("history") or {}
            elif k == "state":
                self.song, self.rev = m["song"], m["rev"]
            elif k == "telemetry":
                self._feel(m, time.perf_counter())
            elif k == "history":
                self.history = m
            elif k == "countdown":
                if m.get("phase") == "recording" and self.rec_beat is None:
                    self.rec_beat, self.rec_at = self.beat_now(), time.perf_counter()
                if m.get("phase") == "armed":
                    self.armed_left = max(self.armed_left, float(m.get("beats_left") or 0))
                self.countdown = m
            elif k == "toast":
                self.toasts.append(m)
            elif k == "ai_action":
                self.actions.append(m)
            elif k in ("config", "midi", "key_result", "export"):
                self.last[k] = m

    async def send(self, **msg):
        await self.ws.send(json.dumps(msg))

    async def wait(self, cond, timeout: float, what: str) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if cond():
                return True
            await asyncio.sleep(0.02)
        print(f"       (timed out waiting for {what})")
        return False

    async def tool(self, name: str, args: dict, **extra) -> bool:
        rev = self.rev
        await self.send(type="tool", name=name, args=args, quiet=True, **extra)
        return await self.wait(lambda: self.rev > rev, 6, f"{name} to apply")

    def _feel(self, m: dict, at: float) -> None:
        """Somebody who listens hears an even beat. Messages can only come late, never early, so the
        one that puts the beat furthest ahead is the most punctual of the last seconds."""
        was, self.tele, self.tele_at = self.tele, m, at
        if not m.get("playing") or not was.get("playing") or m["bpm"] != was["bpm"] or m["pos"] < was["pos"]:
            self._pulse.clear()                              # started again, or at another tempo
        self._pulse.append((at, m["pos"] - at * m["bpm"] / 60.0))
        while at - self._pulse[0][0] > 3.0:
            self._pulse.popleft()
        if m.get("playing"):
            self.late.append((max(b for _, b in self._pulse) - self._pulse[-1][1]) * 60000.0 / m["bpm"])

    def beat_now(self, at: float | None = None) -> float | None:
        t = self.tele
        if not t or not t.get("playing"):
            return None
        return max(b for _, b in self._pulse) + (time.perf_counter() if at is None else at) * t["bpm"] / 60.0

    async def _mic_loop(self):
        """A fake browser microphone: 20 ms chunks of float32, synthesised from the beat the
        server says it is at, so it 'performs' in time like a person listening to the loop."""
        from scipy import signal
        snare_band = signal.butter(2, [700, 3500], "bandpass", fs=SR)
        hat_band = signal.butter(2, 6500, "highpass", fs=SR)
        rng = np.random.default_rng(1)
        n = SR // 50
        nxt = time.perf_counter()
        last_hit = -1.0
        hit_buf = np.zeros(0, dtype=np.float32)
        while True:
            x = rng.standard_normal(n).astype(np.float32) * 0.0015
            # what a microphone heard does not move because the program woke up late to send it
            beat = self.beat_now(at=nxt)
            want = self.mic_fn(beat) if (self.mic_fn and beat is not None) else None
            if isinstance(want, (int, float)):
                f = 440.0 * 2 ** ((want - 69) / 12)
                ph = self._phase + 2 * np.pi * f * np.arange(1, n + 1) / SR
                self._phase = float(ph[-1] % (2 * np.pi))
                x += (np.sin(ph) + 0.6 * np.sin(2 * ph) + 0.4 * np.sin(3 * ph) + 0.2 * np.sin(4 * ph)).astype(np.float32) * 0.12
            elif isinstance(want, tuple) and want[1] != last_hit:
                last_hit = want[1]
                m = int(0.11 * SR)
                t = np.arange(m) / SR
                if want[0] == "k":
                    h = np.sin(2 * np.pi * (90 + 120 * np.exp(-t * 35)) * t) * np.exp(-t * 26) * 0.8
                elif want[0] == "s":                       # same synthetic mouth sounds as backend.test_features
                    h = signal.lfilter(*snare_band, rng.standard_normal(m)) * np.exp(-t * 30) * 0.95
                else:
                    h = signal.lfilter(*hat_band, rng.standard_normal(m)) * np.exp(-t * 90) * 0.5
                hit_buf = h.astype(np.float32)
            if hit_buf.size:
                k = min(n, hit_buf.size)
                x[:k] += hit_buf[:k]
                hit_buf = hit_buf[k:]
            nxt += n / SR
            early = nxt - time.perf_counter()
            if early > 0:                                    # a sound can only be handed over once it is over;
                await asyncio.to_thread(time.sleep, early)   # asyncio's own timers fire up to 16 ms early on Windows
            try:
                await self.ws.send(x.astype("<f4").tobytes())
            except Exception:
                return

    async def take(self, action: str, bars, perform, track_id: str | None = None, timeout: float = 40.0, trigger=None) -> dict:
        """Press the take key (or call `trigger` instead), perform during the recording, wait for the result."""
        self.countdown = {}
        self.rec_beat, self.rec_at, self.armed_left = None, 0.0, 0.0
        t0 = time.perf_counter()
        self.mic_fn = perform
        msg = dict(type="hotkey", action=action, bars=bars)
        if track_id:
            msg["track_id"] = track_id
        if trigger is not None:
            await trigger()
        else:
            await self.send(**msg)
        await self.wait(lambda: self.countdown.get("phase") in ("done", "error"), timeout, f"{action} take")
        self.mic_fn = None
        return dict(self.countdown, rec_beat=self.rec_beat, rec_after=self.rec_at - t0, armed_left=self.armed_left)


NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


async def run(port: int) -> None:
    import websockets
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=8 * 1024 * 1024) as ws:
        c = Client(ws)
        await c.start()

        print("\n== connect ==")
        cat = c.hello["catalog"]
        check(c.hello["version"].startswith("2."), f"server {c.hello['version']}")
        check(len(cat["sounds"]) >= 200 and len(cat["engine_info"]) >= 9 and len(cat["vocal_library"]) >= 26,
              f"catalog: {len(cat['sounds'])} sounds, {len(cat['style_info'])} styles, {len(cat['vocal_library'])} vocal chains")
        check(c.song["tracks"] == {} and c.song["scenes"] == [], "sandbox session starts empty")
        check(c.hello["config"]["audio_ok"] is False, "audio output is the silent sink (nothing plays on your speakers)")

        print("\n== build a band ==")
        await c.tool("set_session", dict(bpm=100, key="A", mode="minor", playing=True,
                                         progression=[{"chord": "Am"}, {"chord": "F"}, {"chord": "C"}, {"chord": "G"}]))
        for args in (dict(new=True, engine="drum_synth", preset="live_drums"), dict(new=True, engine="plucked", preset="electric_bass"),
                     dict(new=True, engine="struck", preset="grand_piano"), dict(new=True, engine="plucked", preset="nylon_guitar")):
            await c.tool("generate_groove_track", args)
        check(list(c.song["tracks"]) == ["drums", "bass", "piano", "guitar"], "four tracks", str(list(c.song["tracks"])))
        check(all("patch_view" in c.song["tracks"][t] for t in ("bass", "piano", "guitar")), "tracks carry their control values (patch_view)")
        await c.send(type="setting", key="latency_ms", value=0)          # the simulated microphone has no acoustic delay
        await c.wait(lambda: c.tele.get("playing") and c.tele.get("pos", 0) > 6, 10, "the second bar")
        # right after a start the sounds are still being loaded, so they may come in some bars later
        up = lambda: c.tele.get("playing") and all(c.tele.get("levels", {}).get(t, 0) > 0.01 for t in ("drums", "bass", "piano", "guitar"))    # noqa: E731
        check(await c.wait(up, 15, "all four tracks"), "all four are sounding",
              f"beat {c.tele.get('pos', 0):.1f}: " + " ".join(f"{k}={v:.2f}" for k, v in c.tele.get("levels", {}).items()))

        print("\n== sound browsing (applies at once) ==")
        t0 = time.perf_counter()
        await c.tool("change_instrument_patch", dict(track_id="piano", engine="struck", preset="felt_piano"), now=True, coalesce="browse:piano")
        await c.tool("change_instrument_patch", dict(track_id="piano", engine="wavetable", preset="crystal_bell"), now=True, coalesce="browse:piano")
        await c.tool("change_instrument_patch", dict(track_id="piano", engine="struck", preset="vibraphone"), now=True, coalesce="browse:piano")
        check(c.song["tracks"]["piano"]["patch"]["preset"] == "vibraphone", "three sounds auditioned", f"{(time.perf_counter() - t0) * 1000:.0f} ms for all three")
        browse_steps = [e for e in c.history["entries"] if "piano" in e["label"].lower() and e["label"].startswith("Sound")]
        check(len(browse_steps) == 1, "browsing is one history step, not three", str([e["label"] for e in browse_steps]))
        await c.tool("change_instrument_patch", dict(track_id="guitar", params={"amp": "crunch", "gain": 0.5, "damp": 0.4}))
        check(c.song["tracks"]["guitar"]["patch_view"].get("amp") == "crunch", "guitar through an amp via parameters")

        print("\n== hum a line through the (simulated) browser microphone ==")
        line = {0: 69, 1: 72, 2: 76, 3: 74, 4: 72, 5: 69, 6: 67, 7: 69}      # A C E D C A G A, one note per beat

        def hum(beat):                                       # 30 ms behind the beat, as people are
            b = (beat - 0.05) % 8
            return line[int(b)] if (b % 1.0) < 0.8 else None
        cd = await c.take("hum", 2, hum)
        t = c.song["tracks"].get("hum_1")
        got = [(n["beat"], NAMES[n["pitch"] % 12]) for n in (t or {}).get("notes", [])]
        want = [(float(b), NAMES[p % 12]) for b, p in line.items()]
        right = sum(1 for g in got if g in want)
        check(cd.get("phase") == "done" and t is not None and t["origin"] == "hum", "take captured", cd.get("message", ""))
        check(right >= 7 and len(got) <= 9, f"{right}/8 hummed notes landed on the right beat with the right pitch", " ".join(f"{b:g}:{n}" for b, n in got))
        cd = await c.take("hum", 2, lambda beat: 45 + [0, 0, 3, 7][int(beat % 8) // 2] if (beat % 2) < 1.7 else None)
        check("hum_2" in c.song["tracks"] and c.song["tracks"]["hum_2"]["patch"]["preset"] != c.song["tracks"]["hum_1"]["patch"]["preset"],
              "second hum: its own slot and its own instrument",
              f"hum_1 = {c.song['tracks']['hum_1']['patch']['preset']}, hum_2 = {c.song['tracks'].get('hum_2', {}).get('patch', {}).get('preset')}")
        n_before = len(c.song["tracks"]["hum_1"]["notes"])
        await c.tool("reread_hum", dict(track_id="hum_1", quantize_grid=0.25, snap="scale", strength=0.0))
        loose = [n["beat"] for n in c.song["tracks"]["hum_1"]["notes"]]
        # 0.05 beats late, and up to 0.033 more: the microphone sends 20 ms at a time, and a note starts with a chunk
        check(len(loose) == n_before and all(0.02 < b - round(b) < 0.12 for b in loose), "re-read with the original timing (no new recording)",
              " ".join(f"{b:.2f}" for b in loose))

        print("\n== beatbox ==")
        pat = {0: "k", 1: "h", 2: "s", 3: "h", 4: "k", 4.5: "k", 5: "h", 6: "s", 7: "h"}

        def bbox(beat):
            b = beat % 8
            for pos, kind in pat.items():
                if 0 <= b - pos < 0.12:
                    return (kind, pos + 8 * int(beat // 8))
            return None
        cd = await c.take("beatbox", 2, bbox)
        t = c.song["tracks"].get("beat_1")
        got = {n["beat"]: n["pitch"] for n in (t or {}).get("notes", [])}
        want = {b: {"k": 36, "s": 38, "h": 42}[k] for b, k in pat.items()}
        right = sum(1 for b, p in want.items() if got.get(b) == p or (p == 42 and got.get(b) == 46))
        check(cd.get("phase") == "done" and t is not None and t["origin"] == "beatbox", "take captured", cd.get("message", ""))
        check(right >= 8, f"{right}/9 beatboxed hits became the right drum on the right beat", str(sorted(got.items())))

        print("\n== sample the voice, record a vocal ==")
        cd = await c.take("sample", 1, lambda beat: 57)
        v = c.song["tracks"].get("voice_1")
        check(cd.get("phase") == "done" and v and v["sample_path"] and abs(v["sample_root"] - 57) < 0.3, "sung A3 became an instrument",
              f"{cd.get('message', '')} (root {v and v['sample_root']})")
        cd = await c.take("vocal", 2, lambda beat: [57, 60, 64, 62][int(beat % 8) // 2])
        v = c.song["tracks"].get("vocal_1")
        check(cd.get("phase") == "done" and v and v["audio_clip_path"] and v["role"] == "vocal", "vocal loop recorded into vocal_1", cd.get("message", ""))
        rev = c.rev
        await c.send(type="tool", name="transform_vocal", args=dict(track_id="vocal_1", vocal_preset="gospel_stack"), quiet=True)
        clip0 = v["audio_clip_path"]
        ok = await c.wait(lambda: c.song["tracks"]["vocal_1"]["audio_clip_path"] != clip0, 30, "vocal render")
        vc = c.song["tracks"]["vocal_1"]["vocal"]
        check(ok and vc["vocal_preset"] == "gospel_stack" and len(vc["add_harmonies"]) == 3, "vocal restyled as a harmony stack (new clip rendered)")
        kinds = {tid: (t["origin"] or ("vocal" if t["role"] == "vocal" else "band")) for tid, t in c.song["tracks"].items()}
        check(sorted(set(kinds.values())) == ["band", "beatbox", "hum", "sample", "vocal"], "humming, beatbox, sampled voice and singing are separate kinds of track", str(kinds))

        print("\n== scenes ==")
        await c.tool("scene", dict(action="save", slot=1, name="full"))
        await c.send(type="mix", track_id="drums", muted=True)
        await c.send(type="mix", track_id="bass", muted=True)
        await c.wait(lambda: c.song["tracks"]["bass"]["muted"], 4, "mutes")
        await c.tool("scene", dict(action="save", slot=2, name="break"))
        await c.tool("scene", dict(action="launch", slot=1))
        check(not c.song["tracks"]["drums"]["muted"] and c.song["scene"] == "1" and [s["name"] for s in c.song["scenes"]] == ["full", "break"],
              "two scenes saved, scene 1 launched", str(c.song["scenes"]))
        bar0 = c.tele.get("bar", 0)
        await c.tool("scene", dict(action="launch", slot=2))
        # launched on the very end of a bar it lands on the line after the next: listen for a beat from there
        await c.wait(lambda: c.tele.get("pos", 0) >= (bar0 + 2) * 4 + 1, 10, "two bars")
        heard = {"drums": 0.0, "piano": 0.0}

        def listen() -> bool:
            for tid in heard:
                heard[tid] = max(heard[tid], c.tele.get("levels", {}).get(tid, 1.0 if tid == "drums" else 0.0))
            return c.tele.get("pos", 0) >= (bar0 + 2) * 4 + 2
        await c.wait(listen, 4, "a beat")
        check(heard["drums"] < 0.01 and heard["piano"] > 0.01, "after launching the break the drums are silent, the rest plays",
              " ".join(f"{k}={v:.3f}" for k, v in heard.items()))

        print("\n== history ==")
        h = c.history
        n = len(h["entries"])
        srcs = {e["source"] for e in h["entries"]}
        check(n >= 15 and h["index"] == n and {"ui", "take", "scene"} <= srcs, f"{n} steps, sources {sorted(srcs)}")
        for e in h["entries"][-4:]:
            print(f"         [{e['source']:5s}] {e['label']}  --  {e['detail']}")
        tracks_now = list(c.song["tracks"])
        await c.send(type="history_jump", index=5)
        await c.wait(lambda: c.history.get("index") == 5, 5, "jump back")
        check(list(c.song["tracks"]) == ["drums", "bass", "piano", "guitar"], "jumped back to step 5: only the first four tracks exist")
        await c.send(type="history_jump", index=n)
        await c.wait(lambda: c.history.get("index") == n, 5, "jump forward")
        check(list(c.song["tracks"]) == tracks_now, "jumped forward: everything is back")

        print("\n== stop, audition, typed command without a key ==")
        await c.send(type="transport", action="stop")
        await c.wait(lambda: c.tele.get("playing") is False, 4, "stop")
        await asyncio.sleep(2.5)
        quiet = c.tele.get("levels", {}).get("guitar", 0)
        await c.tool("change_instrument_patch", dict(track_id="guitar", engine="plucked", preset="steel_guitar"), now=True)
        await c.send(type="preview", track_id="guitar")
        peak = 0.0
        end = time.perf_counter() + 2.0
        while time.perf_counter() < end:
            peak = max(peak, c.tele.get("levels", {}).get("guitar", 0))
            await asyncio.sleep(0.03)
        check(quiet < 0.01 and peak > 0.02, "preview is heard while stopped", f"level {quiet:.3f} -> {peak:.2f}")
        n_act = len(c.actions)
        await c.send(type="prompt", text="add a vibraphone")
        await c.wait(lambda: len(c.actions) > n_act and c.actions[-1]["status"] in ("done", "error"), 8, "typed command")
        a = c.actions[-1] if c.actions else {}
        check(a.get("status") == "done" and any("vibraphone" in t for t in c.song["tracks"].values().__iter__().__next__().keys()) or
              any(t["patch"]["preset"] == "vibraphone" for t in c.song["tracks"].values()), "typed command works in the keyless fallback", a.get("reply", ""))
        cpu = c.tele.get("cpu", 0)
        check_speed(c.tele.get("underruns", 0) == 0, f"no audio underruns (engine load {cpu:.0%})", str(c.tele.get("underruns", 0)))
        await c.stop()

    print("\n== a second browser joins ==")
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=8 * 1024 * 1024) as ws:
        hello = json.loads(await ws.recv())
        state = json.loads(await ws.recv())
        check(len(hello.get("actions") or []) >= 1 and len((hello.get("history") or {}).get("entries") or []) >= 15,
              "it gets the command feed and the history at once", f"{len(hello['actions'])} commands, {len(hello['history']['entries'])} history steps")
        check(len(state["song"]["tracks"]) >= 8, "and the full session")


async def run_top(port: int) -> None:
    import websockets
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=8 * 1024 * 1024) as ws:
        c = Client(ws)
        await c.start()
        print("\n== takes start at the top of the loop ==")
        await c.tool("set_session", dict(bpm=100, key="A", mode="minor", playing=True,
                                         progression=[{"chord": "Am"}, {"chord": "F"}, {"chord": "C"}, {"chord": "G"}]))
        await c.tool("generate_groove_track", dict(new=True, engine="drum_synth", preset="live_drums"))
        await c.tool("generate_groove_track", dict(new=True, engine="struck", preset="grand_piano"))
        await c.send(type="setting", key="latency_ms", value=0)          # the simulated microphone has no acoustic delay
        await c.wait(lambda: c.tele.get("playing") and c.tele.get("pos", 0) > 2, 10, "the loop")
        await c.send(type="transport", action="stop")
        await c.wait(lambda: c.tele.get("playing") is False, 4, "stop")
        phrase = lambda beat: 57 + [0, 3, 7, 5][int(beat % 16) // 4] if (beat % 1.0) < 0.8 else None   # A C E D, a bar each

        def top(cd: dict) -> float:
            b = (cd.get("rec_beat") or 99.0) % 16
            return min(b, 16 - b)

        def bars_ok(tid: str) -> str:
            notes = c.song["tracks"].get(tid, {}).get("notes", [])
            got = ["".join(sorted({NAMES[n["pitch"] % 12] for n in notes if k * 4 <= n["beat"] < k * 4 + 4})) for k in range(4)]
            return " ".join(got)

        before = set(c.song["tracks"])
        cd = await c.take("hum", 4, phrase, timeout=60)
        new = next(iter(set(c.song["tracks"]) - before), "")
        check(cd.get("phase") == "done" and top(cd) < 1.0 and cd["rec_after"] < 5.5, "from a standstill: one bar of count-in, then the take starts on bar one of the loop",
              f"recording began {cd['rec_after']:.1f} s after the key, at loop beat {(cd.get('rec_beat') or 0) % 16:.2f}")
        check(bars_ok(new) == "A C E D", "a four-bar phrase sung from the top lands bar for bar", bars_ok(new))
        # in bar three the count-in would start at once and there would be nothing to wait for
        await c.wait(lambda: c.tele.get("playing") and 2.5 < (c.beat_now() or 0) % 16 < 5.5, 15, "a spot early in the loop")
        cd = await c.take("hum", 4, phrase, track_id=new, timeout=60)
        check(cd.get("phase") == "done" and top(cd) < 1.0 and cd["armed_left"] > 4.5, "while playing: it waits for the loop to come round, with a bar countdown",
              f"waited {cd['armed_left'] / 4:.1f} bars, began at loop beat {(cd.get('rec_beat') or 0) % 16:.2f}")
        check(bars_ok(new) == "A C E D", "and the retake lands bar for bar too", bars_ok(new))
        cpu = c.tele.get("cpu", 0)
        check_speed(c.tele.get("underruns", 0) == 0, f"no audio underruns (engine load {cpu:.0%})", str(c.tele.get("underruns", 0)))
        await c.stop()


async def run_live(port: int) -> None:
    """What a set needs: scenes on the next four bars, build-ups, recording it, MIDI, the key form."""
    import urllib.request

    import websockets
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=8 * 1024 * 1024) as ws:
        c = Client(ws)
        await c.start()
        config = lambda: c.last.get("config", {"config": c.hello["config"]})["config"]        # noqa: E731
        print("\n== a set ==")
        await c.send(type="starter", id="house")
        await c.wait(lambda: len(c.song["tracks"]) > 2 and c.tele.get("playing"), 15, "the starter")
        tid = next(iter(c.song["tracks"]))
        await c.tool("scene", dict(action="save", slot=1))
        await c.send(type="mix", track_id=tid, muted=True)
        await c.wait(lambda: c.song["tracks"][tid]["muted"], 4, "a mute")
        await c.tool("scene", dict(action="save", slot=2))
        await c.send(type="setting", key="launch_bars", value=4)
        await c.wait(lambda: config()["launch_bars"] == 4, 4, "the setting")
        await c.wait(lambda: c.tele["bar"] % 4 == 1 and c.tele["beat"] < 2, 12, "bar two")
        await c.send(type="hotkey", action="record")
        await c.send(type="tool", name="scene", args=dict(action="launch", slot=1), quiet=True)
        ok = await c.wait(lambda: c.tele.get("queued"), 3, "the queue")
        check(ok and c.tele["queued"]["bars"] == 3 and c.song["scene"] == "2", "a scene launched in bar two waits for bar five", str(c.tele.get("queued")))
        await c.wait(lambda: c.song["scene"] == "1", 12, "the scene")
        check(c.tele["bar"] % 4 in (0, 3) and not c.song["tracks"][tid]["muted"], "and comes in there", f"bar {c.tele['bar'] + 1}")
        await c.send(type="tool", name="fade", args=dict(action="build_up", bars=2), quiet=True)
        check(await c.wait(lambda: any(f["kind"] == "build" and f["progress"] > 0.1 for f in c.tele.get("fades") or []), 5, "the build-up"), "a build-up over two bars")
        rec = c.tele.get("live_rec")
        check(bool(rec and rec["on"] and rec["seconds"] > 1), "the set is being recorded", str(rec))
        await c.send(type="hotkey", action="record")
        await c.wait(lambda: "export" in c.last, 10, "the recording")
        files = [f for f in c.last.get("export", {}).get("files", []) if f["kind"] == "live"]
        wav = b""
        if files:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{files[0]['url']}", timeout=5) as r:
                wav = r.read()
        check(wav[:4] == b"RIFF" and len(wav) > 400_000, "and can be downloaded", f"{len(wav) / 1e6:.1f} MB")
        await c.send(type="midi", action="learn", target="fader:1")
        check(await c.wait(lambda: c.last.get("midi", {}).get("learning") == "fader:1", 3, "midi"), "MIDI learn waits for a control")
        await c.send(type="midi", action="learn", target=None)
        await c.send(type="api_key", key="hello")
        check(await c.wait(lambda: c.last.get("key_result", {}).get("ok") is False, 3, "the answer"), "something that is not a key is refused without asking anyone")
        await c.send(type="setting", key="low_delay", value=True)
        await c.wait(lambda: config()["low_delay"], 3, "low delay")
        late = c.tele.get("underruns", 0)
        await asyncio.sleep(3)
        check_speed(c.tele.get("underruns", 0) == late, "low delay without dropouts", str(c.tele.get("underruns", 0) - late))
        await c.stop()


async def run_talk(port: int) -> None:
    """The talk button as an instrument: hum over the loop while it is held, no key needed."""
    import websockets
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=8 * 1024 * 1024) as ws:
        c = Client(ws)
        await c.start()
        config = lambda: c.last.get("config", {"config": c.hello["config"]})["config"]        # noqa: E731
        print("\n== the talk button ==")
        await c.send(type="mic_format", sample_rate=SR, device="Desk microphone", latency_ms=12.5)
        await c.send(type="setting", key="latency_ms", value=0)          # the simulated microphone has no acoustic delay
        await c.wait(lambda: config()["latency_ms"] == 0 and config()["calibrated"], 4, "the setting")
        check(config()["calibrated"], "the delay is kept for this microphone")
        await c.tool("set_session", dict(bpm=120, key="C", mode="major", playing=True, swing=0.0,
                                         progression=[{"chord": x} for x in ("C", "Am", "F", "G")]))
        await c.tool("generate_groove_track", dict(track_id="pad", style_pattern="sustained_pad"))
        await c.wait(lambda: c.tele.get("playing"), 5, "the loop")

        async def hold(first: float, last: float, perform) -> dict:
            """Hold the button between two beats and perform -> the last word about it."""
            n = len(c.actions)
            await c.wait(lambda: (c.beat_now() or 0) >= first, 40, f"beat {first:g}")
            c.mic_fn = perform
            await c.send(type="ptt", action="start")
            await c.wait(lambda: c.beat_now() >= last, 40, f"beat {last:g}")
            await c.send(type="ptt", action="stop")
            await c.wait(lambda: any(a["status"] in ("done", "error") for a in c.actions[n:]), 15, "the answer")
            c.mic_fn = None
            return next((a for a in c.actions[n:] if a["status"] in ("done", "error")), {})

        base = (int(c.beat_now() // 16) + 1) * 16.0
        line = [(0.0, 60), (1.0, 64), (2.0, 67), (3.0, 69), (4.0, 65), (5.5, 64), (6.0, 62)]
        seen: list[float] = []

        def hum(beat: float):
            v = c.tele.get("voice") or {}
            if v.get("midi"):
                seen.append(v["midi"])
            return next((p for b, p in line if b <= beat - base < b + (0.4 if b == 5.5 else 0.85)), None)

        a = await hold(base - 0.6, base + 7.3, hum)
        t = c.song["tracks"].get("hum_1") or {"notes": [], "length_bars": 0}
        got = [(n["beat"], n["pitch"] % 12) for n in t["notes"]]
        check(a.get("status") == "done" and got == [(b, p % 12) for b, p in line], "a line hummed while holding the button is on its beats", str(got))
        check(t["length_bars"] == 2, "and repeats every two bars")
        check(len(seen) > 20 and all(any(abs(m - p) < 0.6 for _, p in line) for m in seen[4:-2:7]), "the note is shown while you sing", f"{len(seen)} looks")
        rev = c.rev
        a = await hold(c.beat_now() + 1, c.beat_now() + 4, lambda beat: None)
        check(a.get("status") == "error" and c.rev == rev, "holding it in silence changes nothing", str(a.get("error")))
        await c.send(type="tool", name="keep_sung_vocal", args={}, quiet=True)
        ok = await c.wait(lambda: (c.song["tracks"].get("vocal_1") or {}).get("audio_clip_path"), 25, "the vocal")
        v = c.song["tracks"].get("vocal_1") or {}
        check(ok and v["vocal"]["harmony"] == "lush" and v["length_bars"] == 4, "the same recording kept as a vocal with a choir")
        late = c.tele.get("underruns", 0)
        old = v.get("audio_clip_path")
        await c.send(type="tool", name="transform_vocal", args=dict(track_id="vocal_1", voice="female"), quiet=True)
        ok = await c.wait(lambda: c.song["tracks"]["vocal_1"]["audio_clip_path"] != old, 25, "another singer")
        check(ok, "make it female")
        check_speed(c.tele.get("underruns", 0) == late, "without a dropout while it is baked", str(c.tele.get("underruns", 0) - late))
        await c.stop()


async def run_takes(port: int, only: str) -> None:
    """Hum, beatbox and sing over an 8-bar loop. Every bar of the loop gets its own note, so
    the result shows where in the loop each take started and whether each bar landed in place."""
    import math

    import soundfile as sf
    import websockets
    bpm = 132.0
    spb = SR * 60.0 / bpm
    P = [57, 60, 64, 62, 55, 53, 59, 69]                    # A C E D G F B A: one note per bar of the loop
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=8 * 1024 * 1024) as ws:
        c = Client(ws)
        await c.start()
        print("\n== an 8-bar loop to perform over ==")
        await c.tool("set_session", dict(bpm=bpm, key="A", mode="minor", playing=False,
                                         progression=[{"chord": "Am"}, {"chord": "F"}, {"chord": "C"}, {"chord": "G"}]))
        await c.tool("generate_groove_track", dict(new=True, engine="drum_synth", preset="live_drums"))
        await c.tool("generate_groove_track", dict(new=True, engine="struck", preset="grand_piano"))
        await c.tool("generate_groove_track", dict(track_id="piano", length_bars=8))
        await c.send(type="setting", key="latency_ms", value=0)          # the simulated microphone has no acoustic delay
        lens = {k: t["length_bars"] for k, t in c.song["tracks"].items()}
        check(lens.get("piano") == 8, "the piano plays an 8-bar part", str(lens))

        def voice(beat):
            return P[int(beat % 32) // 4] if (beat % 1.0) < 0.8 else None

        def mouth(beat):
            b = beat % 32
            step = math.floor(b * 2) / 2
            if b - step > 0.12:
                return None
            kind = {0.0: "k", 1.0: "h", 2.0: "s", 3.0: "h"}.get(step % 4)
            if step == 3.5:
                kind = "k"                                  # an extra kick that only bar one of the loop has
            return (kind, step + 32 * int(beat // 32)) if kind else None

        def pitch_of(x: np.ndarray) -> int:
            spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
            f = np.fft.rfftfreq(len(x), 1.0 / SR)
            ok = (f > 90) & (f < 1000)
            return int(round(69 + 12 * np.log2(f[ok][int(np.argmax(spec[ok]))] / 440.0)))

        rows = []

        async def one(action: str, bars: int, playing: bool, track_id: str | None = None, trigger=None, note: str = "") -> None:
            what = f"{bars}-bar {'vocal loop' if action == 'vocal' else action}" + (" (again, same track)" if track_id else "") + note
            state = "while playing" if playing else "from a standstill"
            if playing:
                if not c.tele.get("playing"):
                    await c.send(type="transport", action="play")
                await c.wait(lambda: c.tele.get("playing") and 9.0 < (c.beat_now() or 0) % 32 < 10.5, 40, "bar 3 of the loop")
            else:
                await c.send(type="transport", action="stop")
                await c.wait(lambda: c.tele.get("playing") is False, 4, "stop")
                await asyncio.sleep(0.4)
            before = set(c.song["tracks"])
            old_clip = c.song["tracks"].get(track_id or "", {}).get("raw_clip_path")
            cd = await c.take(action, bars, mouth if action == "beatbox" else voice, track_id=track_id, timeout=120, trigger=trigger)
            tid = track_id or next(iter(set(c.song["tracks"]) - before), "")
            if action == "vocal":
                await c.wait(lambda: c.song["tracks"].get(tid, {}).get("raw_clip_path") not in (None, old_clip), 20, "the new loop")
            t = c.song["tracks"].get(tid, {})
            if cd.get("phase") != "done" or cd.get("rec_beat") is None or not t:
                check(False, f"{what} {state}", cd.get("message", "no take"))
                return
            start = int(round((cd["rec_beat"] % 32) / 4.0)) % 8          # bar of the loop the recording began on
            align = min(bars, 8)
            wait_bars = cd["rec_after"] / (4 * 60.0 / bpm)
            detail = ""
            if action == "hum":
                notes = t.get("notes", [])
                good = sum(1 for n in notes if n["pitch"] % 12 == P[(start + int(n["beat"] // 4)) % 8] % 12 and abs(n["beat"] - round(n["beat"])) < 1e-6)
                right = good >= bars * 4 - 1 and len(notes) <= bars * 4 + 1
                detail = f"{good}/{bars * 4} notes in their bar and on their beat"
            elif action == "beatbox":
                got = {n["beat"]: n["pitch"] for n in t.get("notes", [])}
                want = {}
                for j in range(bars):
                    want.update({4.0 * j: 36, 4.0 * j + 1: 42, 4.0 * j + 2: 38, 4.0 * j + 3: 42})
                    if (start + j) % 8 == 0:
                        want[4.0 * j + 3.5] = 36
                good = sum(1 for b, pch in want.items() if got.get(b) == pch or (pch == 42 and got.get(b) == 46))
                stray = [b for b in got if b % 4 == 3.5 and b not in want]
                right = good >= len(want) - max(1, bars // 4) and not stray
                detail = f"{good}/{len(want)} hits on the right drum and beat" + (f", stray marker at {stray}" if stray else "")
            else:
                x, sr = sf.read(t["raw_clip_path"], dtype="float32", always_2d=True)
                x = x.mean(axis=1)
                bar = int(round(4 * spb))
                heard = [pitch_of(x[j * bar + bar // 8: (j + 1) * bar - bar // 8]) for j in range(bars)]
                want = [P[(start + j) % 8] for j in range(bars)]
                env = np.convolve(np.abs(x), np.ones(64) / 64, "same")
                thr = 0.3 * float(np.percentile(env, 95))
                offs = []
                for k in range(bars * 4):
                    a = int(round(k * spb))
                    lo = max(0, a - int(0.15 * spb))
                    idx = np.nonzero(env[lo: a + int(0.4 * spb)] > thr)[0]
                    if idx.size:
                        offs.append((lo + int(idx[0]) - a) * 1000.0 / SR)
                first, last = float(np.median(offs[:4])), float(np.median(offs[-4:]))
                right = heard == want and abs(len(x) - bars * 4 * spb) < 8 and len(offs) == bars * 4 and abs(last - first) < 25 and max(abs(o) for o in offs) < 70
                detail = (f"{sum(h == w for h, w in zip(heard, want))}/{bars} bars in place, notes start {min(offs):+.0f} to {max(offs):+.0f} ms from the beat"
                          f" (first bar {first:+.0f}, last bar {last:+.0f})") if offs else "silent loop"
            ok = right and start % align == 0 and t.get("length_bars") == bars and (playing or wait_bars < 1.6)
            check(ok, f"{what} {state}: recording began on bar {start + 1} of the loop, {wait_bars:.1f} bars after the key", detail)
            rows.append((what, state, start + 1, wait_bars, detail))
            return tid

        if only == "singing":
            print("\n== singing ==")
            v = await one("vocal", 8, False)
            if v:
                await one("vocal", 8, True, track_id=v)
        elif only == "singing-along":
            print("\n== singing while it plays ==")
            await one("vocal", 8, True)
            await one("vocal", 4, True)
        elif only == "humming":
            print("\n== humming ==")
            await one("hum", 8, False)
            await one("hum", 8, True)
            await one("hum", 2, True)
        elif only == "beatboxing":
            print("\n== beatboxing ==")
            await one("beatbox", 8, False)
            await one("beatbox", 8, True)
            await one("beatbox", 4, True)

        async def script():                                 # the desktop hotkey script, against this sandbox
            tool = [sys.executable, "-m", "scripts.hotkeys"] if sys.platform == "win32" else ["bash", str(ROOT / "scripts" / "hotkeys.sh")]
            await asyncio.to_thread(subprocess.run, [*tool, "vocal", "loop"], cwd=ROOT,
                                    env=dict(os.environ, PORT=str(port)), check=False)
        if only == "whole-loop":
            print("\n== singing as long as the loop ==")
            await c.tool("generate_groove_track", dict(track_id="piano", length_bars=16))
            await one("vocal", 16, False, trigger=script, note=" asked for as 'the whole loop' over a 16-bar piano")
        cpu = c.tele.get("cpu", 0)
        check_speed(c.tele.get("underruns", 0) == 0, f"no audio underruns (engine load {cpu:.0%})", str(c.tele.get("underruns", 0)))
        await c.stop()


async def check_local_only(port: int) -> None:
    """A page on some other site must not be able to drive the studio through the browser."""
    import urllib.error
    import urllib.request

    import websockets

    def post(**headers: str) -> int:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/hotkey/cancel", method="POST", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=3) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    print("\n== only this machine may drive it ==")
    own = [post(), post(Origin=f"http://127.0.0.1:{port}"), post(Origin="http://localhost:5173")]
    check(own == [200, 200, 200], "the hotkey script, the page itself and the dev server are answered", str(own))
    check(post(Origin="https://example.org") == 403, "a POST sent by a page on another site is refused")
    check(post(Host=f"example.org:{port}") == 403, "a request under a foreign host name is refused (DNS rebinding)")
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws", origin="https://example.org"):
            refused = False
    except Exception:
        refused = True
    check(refused, "a WebSocket opened by a page on another site is refused")


PARTS = {"studio": run, "top-of-loop": run_top, "live": run_live, "talk": run_talk}
TAKE_PARTS = ("singing", "singing-along", "humming", "beatboxing", "whole-loop")


def main() -> int:
    args = sys.argv[1:]
    if "--part" in args:
        return run_part(args[args.index("--part") + 1])
    parts = list(TAKE_PARTS if "--takes" in args else PARTS)
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else len(parts) if (os.cpu_count() or 1) >= 8 else 1
    from concurrent.futures import ThreadPoolExecutor

    def one(name: str) -> int:
        if jobs == 1:                                        # nothing to mix up: show it as it happens
            return subprocess.run([sys.executable, "-m", "scripts.e2e_check", "--part", name], cwd=ROOT).returncode
        r = subprocess.run([sys.executable, "-m", "scripts.e2e_check", "--part", name], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"))
        print(r.stdout.decode("utf-8", "replace"), flush=True)
        return r.returncode

    with ThreadPoolExecutor(max(1, jobs)) as pool:
        codes = list(pool.map(one, parts))
    bad = [p for p, code in zip(parts, codes) if code]
    print(f"\n{'END-TO-END CHECK: PASS' if not bad else 'END-TO-END CHECK: FAIL in ' + ', '.join(bad)}  ({', '.join(parts)})")
    return 1 if bad else 0


def run_part(name: str) -> int:
    if name not in PARTS and name not in TAKE_PARTS:
        print(f"no part '{name}'. Parts: {', '.join([*PARTS, *TAKE_PARTS])}")
        return 2
    t0 = time.perf_counter()
    port = free_port()
    data = Path(tempfile.mkdtemp(prefix="helium-e2e-"))
    env = dict(os.environ, PYTHONUTF8="1", HELIUM_DATA_DIR=str(data), PORT=str(port), HOST="127.0.0.1", AUDIO_OUTPUT_DEVICE="none",
               MIC_SOURCE="browser", HELIUM_PROVIDER="none", GEMINI_API_KEY="", GOOGLE_API_KEY="", OPENROUTER_API_KEY="")
    log = open(data / "server.log", "w", encoding="utf-8")
    print(f"starting a sandboxed server on port {port} (data in {data})")
    proc = subprocess.Popen([sys.executable, "-m", "backend.main"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        import urllib.request
        end = time.perf_counter() + 60
        up = False
        while time.perf_counter() < end and proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                    up = json.loads(r.read()).get("ok", False)
                    if up:
                        break
            except Exception:
                time.sleep(0.3)
        if not check(up, "server is up"):
            print((data / "server.log").read_text(encoding="utf-8", errors="replace")[-3000:])
            return 1
        time.sleep(1.0)
        if name == "studio":
            asyncio.run(check_local_only(port))
        asyncio.run(PARTS[name](port) if name in PARTS else run_takes(port, name))
    finally:
        if sys.platform == "win32":
            proc.terminate()
        else:
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        text = (data / "server.log").read_text(encoding="utf-8", errors="replace")
        errors = [l for l in text.splitlines() if " E " in l or "Traceback" in l]
        check(not errors, "no errors in the server log", f"{len(errors)} error lines" if errors else "")
        for l in errors[:12]:
            print("        ", l[:200])
        if FAILS:
            print(f"(server log kept at {data / 'server.log'})")
        else:
            shutil.rmtree(data, ignore_errors=True)
    print(f"\n{name}: {'pass' if not FAILS else 'FAIL (' + str(len(FAILS)) + '): ' + '; '.join(FAILS)}  ({time.perf_counter() - t0:.0f} s)")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
