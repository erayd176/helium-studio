"""The studio: owns the song state, the audio engine, the microphone and the Helium agent,
and turns UI / voice / hotkey intents into bar-quantized changes.

Everything slow (model calls, pitch tracking, vocal rendering, bounces) runs on a small
worker pool; the audio thread only ever sees finished plans.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from backend import config
from backend.ai import grooves, tools
from backend.ai.agent import HeliumAgent, local_brain
from backend.ai.music_theory import ChordTimeline
from backend.audio import exporter, hum_to_midi, instruments, sampling, vocal_fx, vocal_recorder
from backend.audio.engine import AudioEngine, RecordJob
from backend.audio.instruments import midi_out, sf2_engine
from backend.audio.mic import MicHub, list_devices
from backend.config import BEATS_PER_BAR, SAMPLE_RATE, settings
from backend.state.history import describe_change
from backend.state.models import HumConfig, SongState, VocalConfig
from backend.state.store import StateStore

log = logging.getLogger("helium.studio")
VERSION = "2.0.0"
ACTIVITY_LOG = config.DATA_DIR / "activity.jsonl"
KEEP_ACTIONS = 60
TAKE_PRE_S = 0.09            # hummed / beatboxed takes keep this much audio from before beat one

STARTERS = [
    {"id": "disco", "label": "Midnight disco", "hint": "118 BPM, D minor, strings and slap bass",
     "calls": [("set_session", {"bpm": 118, "key": "D", "mode": "minor", "playing": True, "swing": 0.0,
                                "progression": [{"chord": "Dm7", "bars": 1}, {"chord": "G7", "bars": 1},
                                                {"chord": "Cmaj7", "bars": 1}, {"chord": "A7", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "disco_drums"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "funk_slap_bass"}),
               ("generate_groove_track", {"track_id": "chords", "style_pattern": "disco_pad"}),
               ("generate_groove_track", {"track_id": "perc", "style_pattern": "tambourine_16th"})]},
    {"id": "house", "label": "Piano house", "hint": "124 BPM, A minor, 909 and M1 piano",
     "calls": [("set_session", {"bpm": 124, "key": "A", "mode": "minor", "playing": True, "swing": 0.0,
                                "progression": [{"chord": "Am7", "bars": 1}, {"chord": "Fmaj7", "bars": 1},
                                                {"chord": "C", "bars": 1}, {"chord": "G", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "house_909"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "house_offbeat_bass"}),
               ("generate_groove_track", {"track_id": "piano", "style_pattern": "house_piano_stabs"}),
               ("set_track_fx", {"track_id": "piano", "sidechain_duck": 0.45, "reverb_mix": 0.22})]},
    {"id": "lofi", "label": "Lo-fi afternoon", "hint": "78 BPM, F major, Rhodes and dusty drums",
     "calls": [("set_session", {"bpm": 78, "key": "F", "mode": "major", "playing": True, "swing": 0.18,
                                "progression": [{"chord": "Fmaj7", "bars": 1}, {"chord": "Em7b5", "bars": 0.5},
                                                {"chord": "A7", "bars": 0.5}, {"chord": "Dm9", "bars": 1},
                                                {"chord": "Bbmaj7", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "lofi_beat"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "boom_bap_bass"}),
               ("generate_groove_track", {"track_id": "keys", "style_pattern": "rhodes_comp"}),
               ("set_track_fx", {"track_id": "keys", "lowpass_hz": 4200, "chorus_mix": 0.3, "reverb_mix": 0.3})]},
    {"id": "funk", "label": "Pocket funk", "hint": "102 BPM, E dorian, clav chops and a break",
     "calls": [("set_session", {"bpm": 102, "key": "E", "mode": "dorian", "playing": True, "swing": 0.1,
                                "progression": [{"chord": "Em9", "bars": 2}, {"chord": "A13", "bars": 2}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "funk_break"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "funk_fingered"}),
               ("generate_groove_track", {"track_id": "chords", "style_pattern": "funk_chops"}),
               ("generate_groove_track", {"track_id": "perc", "style_pattern": "conga_groove"})]},
    {"id": "synthwave", "label": "Neon drive", "hint": "96 BPM, C minor, supersaw and arps",
     "calls": [("set_session", {"bpm": 96, "key": "C", "mode": "minor", "playing": True, "swing": 0.0,
                                "progression": [{"chord": "Cm", "bars": 1}, {"chord": "Ab", "bars": 1},
                                                {"chord": "Eb", "bars": 1}, {"chord": "Bb", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "synthwave_drums"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "root_eighths"}),
               ("generate_groove_track", {"track_id": "chords", "style_pattern": "sustained_pad", "preset": "supersaw"}),
               ("generate_groove_track", {"track_id": "arp", "style_pattern": "arp_updown_16th"}),
               ("set_track_fx", {"track_id": "arp", "delay_mix": 0.3, "delay_beats": 0.75, "reverb_mix": 0.3})]},
    {"id": "acoustic", "label": "Porch session", "hint": "92 BPM, G major, strummed guitar, piano and upright bass",
     "calls": [("set_session", {"bpm": 92, "key": "G", "mode": "major", "playing": True, "swing": 0.08,
                                "progression": [{"chord": "G", "bars": 1}, {"chord": "Em7", "bars": 1},
                                                {"chord": "Cadd9", "bars": 1}, {"chord": "D", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "guitar", "style_pattern": "guitar_strum"}),
               ("generate_groove_track", {"track_id": "piano", "style_pattern": "piano_broken_chords", "preset": "felt_piano"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "walking_bass", "density": 0.3}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "half_time", "preset": "live_drums", "density": 0.3}),
               ("mix_and_arrange", {"action": "set_gain", "track_ids": ["drums"], "gain": 0.6})]},
    {"id": "trap", "label": "Night drive trap", "hint": "140 BPM, F minor, 808, bells and a dark pad",
     "calls": [("set_session", {"bpm": 140, "key": "F", "mode": "minor", "playing": True, "swing": 0.0,
                                "progression": [{"chord": "Fm", "bars": 2}, {"chord": "Db", "bars": 1},
                                                {"chord": "Eb", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "trap_808"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "trap_808_bass", "preset": "long_808"}),
               ("generate_groove_track", {"track_id": "bells", "style_pattern": "bell_ostinato", "preset": "crystal_bell"}),
               ("generate_groove_track", {"track_id": "pad", "style_pattern": "sustained_pad", "preset": "dark_pad"}),
               ("set_track_fx", {"track_id": "bells", "delay_mix": 0.3, "delay_beats": 0.75, "reverb_mix": 0.35})]},
    {"id": "rock", "label": "Garage rock", "hint": "132 BPM, E minor, power chords and a riff",
     "calls": [("set_session", {"bpm": 132, "key": "E", "mode": "minor", "playing": True, "swing": 0.0,
                                "progression": [{"chord": "Em", "bars": 1}, {"chord": "G", "bars": 1},
                                                {"chord": "D", "bars": 1}, {"chord": "A", "bars": 1}]}),
               ("generate_groove_track", {"track_id": "drums", "style_pattern": "rock_basic"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "picked_eighths"}),
               ("generate_groove_track", {"track_id": "guitar", "style_pattern": "power_chords"}),
               ("generate_groove_track", {"track_id": "lead", "style_pattern": "guitar_riff"}),
               ("mix_and_arrange", {"action": "set_pan", "track_ids": ["guitar"], "pan": -0.3})]},
    {"id": "ambient", "label": "Slow tide", "hint": "72 BPM, D lydian, no drums",
     "calls": [("set_session", {"bpm": 72, "key": "D", "mode": "lydian", "playing": True, "swing": 0.0,
                                "progression": [{"chord": "Dmaj9", "bars": 2}, {"chord": "E/D", "bars": 2},
                                                {"chord": "Bm9", "bars": 2}, {"chord": "Gmaj7", "bars": 2}]}),
               ("generate_groove_track", {"track_id": "pad", "style_pattern": "string_swells"}),
               ("generate_groove_track", {"track_id": "bells", "style_pattern": "bell_ostinato"}),
               ("generate_groove_track", {"track_id": "bass", "style_pattern": "sub_long"}),
               ("set_track_fx", {"track_id": "pad", "reverb_mix": 0.55, "reverb_room": 0.9, "chorus_mix": 0.4}),
               ("set_track_fx", {"track_id": "bells", "delay_mix": 0.4, "reverb_mix": 0.5, "reverb_room": 0.85})]},
]


class Studio:
    def __init__(self, autosave: bool = True, offline: bool = False):
        self.store = StateStore(autosave=autosave, describe=describe_change)
        self.engine = AudioEngine(offline=offline)
        self.mic = MicHub(self.engine)
        self.agent = HeliumAgent(self)
        self.edit_lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="helium-work")
        self.loop: asyncio.AbstractEventLoop | None = None
        self.outbox: list = []                       # callbacks: fn(msg_dict)
        self._ptt: dict | None = None
        self._ptt_lock = threading.Lock()
        self._rec_job: RecordJob | None = None
        self._rec_sent: tuple = ()
        self._timeline: ChordTimeline | None = None
        self._timeline_rev = -1
        self._mix_timer = 0
        self._devices: dict | None = None
        self._mic_source = "browser"
        self._sync_now = False                       # apply the next change at once, not on the bar
        self._hist_sig: tuple = ()
        self._takes: dict[str, tuple] = {}           # raw take path -> analysis (so re-reads are instant)
        self._actions: list[dict] = []               # finished commands of this run
        self._old_actions: list[dict] = self._load_activity() if autosave else []
        self._log_actions = autosave
        self._catalog: dict | None = None
        self.store.subscribe(self._on_state)

    # ================================================================== lifecycle
    def start(self) -> None:
        self.store.restore_autosave()
        self.engine.start()
        self.engine.sync(self.store.song)
        self.refresh_mic()
        self.pool.submit(self._warm_up)

    def stop(self) -> None:
        try:
            self.store._write_autosave()
        except Exception:  # pragma: no cover
            pass
        self.mic.close_studio()
        self.engine.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _warm_up(self) -> None:
        t0 = time.monotonic()
        hum_to_midi.warm_up()
        try:
            from backend.audio import kernels
            from backend.audio.instruments import drum_synth, wavetable
            kernels.ensure_compiled()
            instruments.sounds()
            for kit in drum_synth.PRESETS:
                drum_synth.get_kit(kit)
            for table in ("classic", "vowels", "choir", "fm_soft", "sync", "saw_stack"):
                wavetable.get_table(table)
        except Exception:  # pragma: no cover
            log.exception("sound warm-up failed")
        log.info("warm-up done in %.1fs", time.monotonic() - t0)

    # ================================================================== outbound messages
    def broadcast(self, msg: dict) -> None:
        for fn in list(self.outbox):
            try:
                fn(msg)
            except Exception:  # pragma: no cover
                log.exception("broadcast failed")

    def toast(self, level: str, message: str) -> None:
        self.broadcast({"type": "toast", "level": level, "message": message})

    def _on_state(self, song: SongState) -> None:
        self.engine.sync(song, immediate=self._sync_now)
        self.broadcast(self.state_msg())
        hist = self.store.history()
        last = hist["entries"][hist["index"] - 1] if hist["index"] else None
        sig = (len(hist["entries"]), hist["index"], last["t"] if last else 0)
        if sig != self._hist_sig:
            self._hist_sig = sig
            self.broadcast(hist)

    def wire_song(self, song: SongState) -> dict:
        """The song as the UI gets it: scenes as a short list (their notes stay here) and, per
        track, the effective value of every sound control."""
        data = song.model_dump()
        for tid, t in song.tracks.items():
            view = instruments.patch_view(t.patch)
            if view:
                data["tracks"][tid]["patch_view"] = view
        data["scenes"] = [{"slot": k, "name": sc.name, "tracks": sum(1 for c in sc.clips.values() if not c.muted)}
                          for k, sc in sorted(song.scenes.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 99)]
        return data

    def state_msg(self) -> dict:
        return {"type": "state", "song": self.wire_song(self.store.song), "rev": self.store.rev,
                "can_undo": self.store.can_undo, "can_redo": self.store.can_redo}

    def devices(self, refresh: bool = False) -> dict:
        if self._devices is None or refresh:
            self._devices = list_devices()
        return self._devices

    def refresh_mic(self) -> None:
        """Apply the mic_source setting: keep the studio input open when it is the source."""
        self._mic_source = self.mic.effective_source()
        if self._mic_source == "studio":
            if not self.mic.open_studio():
                self._mic_source = "browser"
        else:
            self.mic.close_studio()

    def config(self) -> dict:
        sf2 = sf2_engine.available()
        dev_in, dev_out = settings.get("input_device"), settings.get("output_device")
        return {
            "sample_rate": SAMPLE_RATE, "block_size": config.BLOCK_SIZE, "model": config.model_name(),
            "provider": config.provider() or None,
            "has_api_key": self.agent.available, "audio_ok": self.engine.audio_ok,
            "output_device": None if dev_out in ("", None) else str(dev_out),
            "input_device": None if dev_in in ("", None) else str(dev_in),
            "output_name": self.engine.output_name,
            "has_studio_mic": bool(self.devices()["inputs"]),
            "mic_source": self._mic_source, "mic_source_setting": settings.get("mic_source") or "auto",
            "latency_ms": float(settings.get("latency_ms") or 0.0),
            "sf2": getattr(sf2, "name", None) if sf2 else None,
            "midi_out": bool(midi_out.available()),
            "master_gain": float(settings.get("master_gain") or 0.9),
        }

    def catalog(self) -> dict:
        if self._catalog is None:
            self._catalog = {
                "engines": instruments.catalog(), "sounds": instruments.sounds(), "categories": list(instruments.CATEGORIES),
                "engine_info": instruments.engine_info(), "styles": grooves.STYLES, "style_info": grooves.style_list(),
                "vocal_presets": list(vocal_fx.PRESETS), "vocal_library": vocal_fx.LIBRARY,
                "starters": [{k: s[k] for k in ("id", "label", "hint")} for s in STARTERS]}
        return self._catalog

    def hello(self) -> dict:
        return {
            "type": "hello", "version": VERSION, "config": self.config(), "catalog": self.catalog(),
            "devices": self.devices(refresh=True), "sessions": self.store.list_sessions(),
            "actions": self._old_actions + self._actions, "history": self.store.history(),
        }

    def audible_beat(self) -> float:
        """The beat the listener hears right now (the render thread runs a few blocks ahead)."""
        eng = self.engine
        tr = eng.transport
        if not tr.playing:
            return 0.0
        lag = max(0.0, eng.timeline - eng.device_timeline_now()) + eng.output_latency() * eng.sr
        return max(0.0, tr.beat - lag / tr.spb)

    def telemetry(self) -> dict:
        eng = self.engine
        playing = eng.transport.playing
        pos = self.audible_beat()
        if self._timeline_rev != self.store.rev:
            self._timeline_rev = self.store.rev
            song = self.store.song
            self._timeline = ChordTimeline.from_song(song) if song.progression else None
        chord = self._timeline.chord_at(pos).symbol if (self._timeline is not None and playing) else None
        self._countdown_tick()
        return {
            "type": "telemetry", "playing": playing, "bpm": round(eng.transport.bpm, 2),
            "bar": int(pos // BEATS_PER_BAR), "beat": round(pos % BEATS_PER_BAR, 3), "pos": round(pos, 3),
            "chord": chord, "levels": {k: round(v, 3) for k, v in eng.levels().items()},
            "master": round(min(1.0, eng.master_level), 3), "bands": [round(float(b), 3) for b in eng.bands],
            "triggers": [{"track": t, "role": r, "pitch": int(p), "vel": int(v)} for t, r, p, v in eng.drain_triggers()[-48:]],
            "duck": round(float(eng.master.duck), 3), "mic": round(min(1.0, self.mic.level if self.mic.alive() else 0.0), 3),
            "cpu": round(eng.cpu, 3), "underruns": eng.underruns, "pending": bool(eng.pending),
            "talking": self._ptt is not None,
        }

    def context_for_model(self) -> dict:
        return {"mic_ready": self.mic_problem() is None, "can_undo": self.store.can_undo,
                "bar_now": int(self.engine.transport.beat // BEATS_PER_BAR) + 1}

    # ================================================================== AI actions
    def emit_action(self, aid: str, status: str, source: str, transcript: str = "", tool_calls: list | None = None,
                    reply: str = "", error: str | None = None, latency_ms: float | None = None) -> None:
        msg = {"type": "ai_action", "id": aid, "status": status, "source": source, "transcript": transcript,
               "tool_calls": [{"name": c["name"], "args": c["args"], "ok": bool(c["ok"]), "result": str(c["result"])}
                              for c in (tool_calls or [])],
               "reply": reply, "error": error,
               "latency_ms": None if latency_ms is None else int(latency_ms), "t": round(time.time(), 1)}
        self.broadcast(msg)
        if status in ("done", "error") and (transcript or msg["tool_calls"]):
            self._remember(msg)

    def _remember(self, msg: dict) -> None:
        """Keep finished commands for late-joining browsers and for the next run."""
        self._actions.append(msg)
        del self._actions[:-KEEP_ACTIONS]
        if not self._log_actions:
            return
        try:
            ACTIVITY_LOG.parent.mkdir(parents=True, exist_ok=True)
            with ACTIVITY_LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(msg, separators=(",", ":")) + "\n")
            if ACTIVITY_LOG.stat().st_size > 2_000_000:       # keep the file small: the newest 500 lines
                lines = ACTIVITY_LOG.read_text(encoding="utf-8").splitlines()[-500:]
                ACTIVITY_LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:  # pragma: no cover
            log.warning("could not write the activity log")

    @staticmethod
    def _load_activity(limit: int = 40) -> list[dict]:
        try:
            lines = ACTIVITY_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if isinstance(m, dict) and m.get("type") == "ai_action":
                m["old"] = True
                out.append(m)
        return out

    def prompt(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        aid = uuid.uuid4().hex[:10]
        self.emit_action(aid, "thinking", "text", transcript=text)
        self.pool.submit(self._agent_turn, aid, "text", text, None)

    def _agent_turn(self, aid: str, source: str, text: str | None, wav: bytes | None) -> None:
        t0 = time.monotonic()
        try:
            if not self.agent.available:
                calls = local_brain(text, self.store.song) if text else []
                if not calls:
                    self.emit_action(aid, "error", source, transcript=text or "",
                                     error="Helium needs a key: put GEMINI_API_KEY or OPENROUTER_API_KEY in backend/.env and restart. "
                                           "Until then, starters and simple typed commands (\"house 909 drums\", "
                                           "\"mute bass\", \"120 bpm\") still work.")
                    return
                res = tools.execute(self, calls, label=text or "", source=source)
                self.emit_action(aid, "done", source, transcript=text or "", tool_calls=res,
                                 reply="Done (basic offline mode, no Helium key).",
                                 latency_ms=(time.monotonic() - t0) * 1000)
                return

            def update(status="acting", transcript="", reply="", tool_calls=None):
                self.emit_action(aid, status, source, transcript=transcript or (text or ""), reply=reply, tool_calls=tool_calls)

            res = self.agent.run(text=text, wav=wav, on_update=update)
            self.emit_action(aid, "error" if res["error"] else "done", source, transcript=res["transcript"],
                             tool_calls=res["tool_calls"], reply=res["reply"], error=res["error"],
                             latency_ms=(time.monotonic() - t0) * 1000)
        except Exception as e:  # pragma: no cover
            log.exception("agent turn failed")
            self.emit_action(aid, "error", source, transcript=text or "", error=f"Something broke: {e}")

    def ui_tool(self, name: str, args: dict, label: str | None = None, quiet: bool = False,
                coalesce: str | None = None, now: bool = False) -> list[dict]:
        """A tool call made from the UI or a hotkey: same path as the model's calls.
        `now` applies it at once instead of on the next bar line (auditioning sounds)."""
        args = args or {}
        label = label or self.ui_label(name, args)
        with self.edit_lock:
            self._sync_now = bool(now)
            try:
                res = tools.execute(self, [(name, args)], label=label, coalesce=coalesce,
                                    source="take" if name in tools.TAKE_TOOLS else "ui")
            finally:
                self._sync_now = False
        ok = all(r["ok"] for r in res)
        if not quiet:
            aid = uuid.uuid4().hex[:10]
            self.emit_action(aid, "done" if ok else "error", "ui", transcript=label, tool_calls=res,
                             error=None if ok else res[0]["result"], latency_ms=0)
        elif not ok:
            self.toast("warn", res[0]["result"])
        return res

    def ui_label(self, name: str, a: dict) -> str:
        """A line for the history when something was done by hand."""
        tid = str(a.get("track_id") or a.get("target_track_id") or "")
        on = f" on {tid}" if tid else ""
        if name == "change_instrument_patch":
            if a.get("randomize"):
                return f"Surprise sound{on}"
            if a.get("mutate"):
                return f"Variation{on}"
            if a.get("preset") or a.get("sf2_program") is not None:
                eng, pre = str(a.get("engine") or ""), str(a.get("preset") or "")
                e = instruments.entry(eng, pre) if eng and pre else None
                return f"Sound: {e['name'] if e else instruments.display_name(pre or 'sampled')}{on}"
            if a.get("reset"):
                return f"Sound reset{on}"
            return f"Sound shaping{on}"
        if name == "set_track_fx":
            return f"Effects{on}"
        if name == "generate_groove_track":
            style = str(a.get("style_pattern") or "").replace("_", " ")
            if a.get("new") or tid not in self.store.song.tracks:
                e = instruments.entry(str(a.get("engine") or ""), str(a.get("preset") or ""))
                return f"New track: {e['name'] if e else style or 'pattern'}"
            return f"Line: {style or 'new pattern'}{on}"
        if name == "transform_notes":
            return f"{str(a.get('operation') or 'edit').replace('_', ' ').capitalize()}{on}"
        if name == "reread_hum":
            return f"Take read again{on}"
        if name == "transform_vocal":
            pre = str(a.get("vocal_preset") or "")
            return f"Voice: {pre.replace('_', ' ')}{on}" if pre else f"Voice style{on}"
        if name == "scene":
            return f"{str(a.get('action') or 'launch').capitalize()} scene {a.get('slot') or a.get('name') or ''}".strip()
        if name == "mix_and_arrange":
            ids = a.get("track_ids") or []
            ids = ids if isinstance(ids, list) else [ids]
            return f"{str(a.get('action') or '').replace('_', ' ').capitalize()} {', '.join(map(str, ids))}".strip()
        if name == "set_session":
            bits = [f"{a['bpm']:g} BPM" if isinstance(a.get("bpm"), (int, float)) else "",
                    f"{a.get('key', '')} {a.get('mode', '')}".strip(), "chords" if a.get("progression") else "",
                    f"swing {a['swing']:g}" if isinstance(a.get("swing"), (int, float)) else ""]
            return "Session: " + (", ".join(b for b in bits if b) or "transport")
        return name.replace("_", " ").capitalize()

    def history_jump(self, index: int) -> None:
        with self.edit_lock:
            self.store.jump(index)

    def preview(self, track_id: str) -> None:
        """Play a short phrase on a track's current sound (only while the loop is stopped)."""
        song = self.store.song
        t = song.tracks.get(track_id)
        if t is None or t.patch.engine == "audio_loop" or self.engine.transport.playing:
            return
        notes = [(n.beat, min(n.duration, 3.0), n.pitch, n.velocity) for n in t.notes if n.beat < 8.0 - 1e-6][:64]
        if not notes:
            tl = ChordTimeline.from_song(song)
            ch = tl.chord_at(0.0)
            if t.role in ("drums", "percussion"):
                notes = [(0, .2, 36, 112), (.5, .2, 42, 88), (1, .2, 38, 112), (1.5, .2, 42, 88), (2, .2, 36, 108),
                         (2.5, .2, 46, 90), (3, .2, 38, 114)]
            elif t.role == "bass":
                from backend.ai.music_theory import bass_note
                r = bass_note(ch, 36)
                notes = [(0, .9, r, 108), (1, .45, r, 96), (1.5, .45, r + 12, 100), (2, .9, r + 7, 100), (3, .9, r, 104)]
            else:
                from backend.ai.music_theory import voice_chord
                v = voice_chord(ch, 60 if t.role == "chords" else 72, None, 4)
                notes = ([(0, 2.0, pitch, 92) for pitch in v] + [(2.0 + i * 0.5, 0.6, pitch, 96) for i, pitch in enumerate(v)]
                         if t.role == "chords" else [(i * 0.5, 0.6, pitch, 98) for i, pitch in enumerate(v + v[-2::-1])])
        self.engine.preview(track_id, notes, song.bpm)

    def starter(self, sid: str) -> None:
        s = next((s for s in STARTERS if s["id"] == sid), None)
        if s is None:
            return
        aid = uuid.uuid4().hex[:10]
        self.emit_action(aid, "acting", "ui", transcript=s["label"])
        with self.edit_lock:
            if self.store.song.tracks:                      # starters replace what is there
                res = tools.execute(self, [("mix_and_arrange", {"action": "clear_all"})] + s["calls"],
                                    label=f"Starter: {s['label']}", source="ui")[1:]
            else:
                res = tools.execute(self, s["calls"], label=f"Starter: {s['label']}", source="ui")
        self.emit_action(aid, "done", "ui", transcript=s["label"], tool_calls=res, reply=s["hint"], latency_ms=0)

    # ================================================================== push-to-talk
    def mic_problem(self) -> str | None:
        if self._mic_source == "studio":
            if self.mic._stream is None and not self.mic.open_studio():
                return f"The studio microphone could not be opened ({self.mic.error}). Switch the mic source to Browser in settings."
            return None
        if not self.mic.alive():
            return "The browser microphone is off. Click the talk button (or press space) in the studio tab to turn it on."
        return None

    def _recording_active(self) -> bool:
        job = self._rec_job
        return job is not None and job.phase in ("armed", "count_in", "recording")

    def ptt_start(self, hands_free: bool = False) -> bool:
        with self._ptt_lock:
            if self._ptt is not None:
                return False
            problem = None
            if self._recording_active():
                problem = "Talk is paused while a take is recording."
            elif not self.agent.available:
                problem = "Voice needs a key: put GEMINI_API_KEY or OPENROUTER_API_KEY in backend/.env and restart."
            else:
                problem = self.mic_problem()
            if problem:
                self.toast("warn", problem)
                self.broadcast({"type": "ptt_state", "on": False, "hands_free": False})
                return False
            aid = uuid.uuid4().hex[:10]
            self._ptt = {"id": aid, "mark": self.mic.mark(), "t0": time.monotonic(), "hands_free": hands_free}
        self.engine.set_duck(True)
        self.emit_action(aid, "listening", "voice")
        self.broadcast({"type": "ptt_state", "on": True, "hands_free": hands_free})
        if hands_free:
            self.pool.submit(self._auto_stop, aid)
        return True

    def ptt_stop(self) -> None:
        with self._ptt_lock:
            p, self._ptt = self._ptt, None
        if p is None:
            return
        self.engine.set_duck(False)
        self.broadcast({"type": "ptt_state", "on": False, "hands_free": False})
        self.emit_action(p["id"], "thinking", "voice")
        self.pool.submit(self._voice_turn, p)

    def ptt_cancel(self, reason: str | None = None) -> None:
        with self._ptt_lock:
            p, self._ptt = self._ptt, None
        if p is None:
            return
        self.engine.set_duck(False)
        self.broadcast({"type": "ptt_state", "on": False, "hands_free": False})
        self.broadcast({"type": "ai_cancel", "id": p["id"]})
        if reason:
            self.toast("info", reason)

    def ptt_toggle(self) -> str:
        """Tap-to-talk for hotkeys: first tap listens, it sends by itself when you stop
        talking (or on a second tap)."""
        if self._ptt is not None:
            self.ptt_stop()
            return "sent"
        return "listening" if self.ptt_start(hands_free=True) else "unavailable"

    def _auto_stop(self, aid: str) -> None:
        sr = self.mic.sr
        win = int(0.05 * sr)
        mark = self._ptt["mark"] if self._ptt else self.mic.mark()
        pre = self.mic.read(max(0, mark - int(0.4 * sr)), int(0.4 * sr))
        noise = float(np.sqrt(np.mean(pre ** 2))) if pre.size else 0.0
        thr = max(0.012, noise * 3.0)
        start = time.monotonic()
        spoke_at = last_voice = None
        while True:
            time.sleep(0.05)
            p = self._ptt
            if p is None or p["id"] != aid:
                return
            chunk = self.mic.read(self.mic.written - win, win)
            rms = float(np.sqrt(np.mean(chunk ** 2))) if chunk.size else 0.0
            now = time.monotonic()
            if rms > thr:
                last_voice = now
                spoke_at = spoke_at or now
            if spoke_at and now - last_voice > 1.2 and now - spoke_at > 0.6:
                return self.ptt_stop()
            if not spoke_at and now - start > 7.0:
                return self.ptt_cancel("Didn't hear anything. Tap the hotkey and talk.")
            if now - start > 30.0:
                return self.ptt_stop()

    def _voice_turn(self, p: dict) -> None:
        time.sleep(0.18)                                   # let the last syllable arrive from the mic
        sr = self.mic.sr
        audio = self.mic.since(p["mark"], pre_roll=int(0.25 * sr))
        if audio.shape[0] > 45 * sr:
            audio = audio[-45 * sr:]
        dur = audio.shape[0] / sr
        level = float(np.max(np.abs(audio))) if audio.size else 0.0
        if dur < 0.4 or level < 0.003:
            self.emit_action(p["id"], "error", "voice",
                             error="Didn't hear anything. Check the microphone level in settings." if dur >= 0.4
                             else "Too short. Hold the key while you talk.")
            return
        wav = vocal_recorder.wav_bytes_16k(audio, sr, config.PTT_SAMPLE_RATE)
        self._agent_turn(p["id"], "voice", None, wav)

    # ================================================================== recording
    def countdown(self, mode: str, phase: str, bars: int = 0, track_id: str = "", beats_left: float = 0.0,
                  progress: float = 0.0, message: str | None = None) -> None:
        msg = {"type": "countdown", "mode": mode, "phase": phase, "beats_left": round(beats_left, 2), "bars": bars,
               "track_id": track_id, "progress": round(progress, 3)}
        if message:
            msg["message"] = message
        self.broadcast(msg)

    def _take_align(self, mode: str, bars: int, track_id: str = "") -> int:
        """Takes start at the top of the loop they are performed over, so a whole phrase can be
        covered: an 8-bar take over an 8-bar melody starts on the melody's first bar. Counts
        only what is heard (not muted, soloed if anything is) and not the track being replaced."""
        if mode in ("calibrate", "sample_capture"):
            return 1
        cycle = 1
        for t in tools.heard_tracks(self.store.song, track_id):
            cycle = math.lcm(cycle, max(1, int(t.length_bars)))
            if cycle >= bars:
                break
        return max(1, min(int(bars), cycle))

    def _countdown_tick(self) -> None:
        job = self._rec_job
        if job is None or job.phase not in ("armed", "count_in", "recording"):
            return
        beat = self.audible_beat()
        total = job.bars * BEATS_PER_BAR
        if job.phase == "armed":                            # waiting for the loop to come round
            if job.count_bar < 0:
                return
            left = (job.count_bar + job.count_in_bars) * BEATS_PER_BAR - beat
            # what you hear runs a little behind the engine: do not flash one bar too many
            bars_left = math.ceil(left / BEATS_PER_BAR - 0.06)
            key = ("armed", bars_left)
            if key != self._rec_sent:
                self._rec_sent = key
                self.countdown(job.mode, "armed", job.bars, job.track_id, max(0.0, min(left, bars_left * BEATS_PER_BAR)), 0.0)
            return
        if job.phase == "count_in":
            # what you hear runs a little behind the engine: never show more beats than the count-in has
            left = min(float(job.count_in_bars * BEATS_PER_BAR), (job.count_bar + job.count_in_bars) * BEATS_PER_BAR - beat)
            key = ("count_in", math.ceil(left))
            prog = 0.0
        else:
            done = beat - job.start_beat
            if done < 0:                                    # still hearing the count-in
                left, prog, key = -done, 0.0, ("count_in", math.ceil(-done))
                if key != self._rec_sent:
                    self._rec_sent = key
                    self.countdown(job.mode, "count_in", job.bars, job.track_id, left, 0.0)
                return
            left = total - done
            prog = max(0.0, min(1.0, done / total))
            key = ("recording", int(done * 4))             # every sixteenth: the bar number flips on the bar line
        if key != self._rec_sent:
            self._rec_sent = key
            self.countdown(job.mode, job.phase, job.bars, job.track_id, max(0.0, left), prog)

    def start_recording(self, mode: str, bars: int, track_id: str, sample_preset: str | None = None) -> None:
        if self._recording_active():
            self.toast("warn", "A recording is already running.")
            return
        job = RecordJob(bars=int(bars), mode=mode, track_id=track_id,
                        count_in_bars=int(settings.get("count_in_bars") or 1), click_during=(mode == "calibrate"),
                        align_bars=self._take_align(mode, int(bars), track_id))
        self._rec_job = job
        self._rec_sent = ()
        self.pool.submit(self._record, job, sample_preset)

    def cancel_recording(self) -> None:
        if self._recording_active():
            self.engine.cancel_recording()

    def _record(self, job: RecordJob, sample_preset: str | None = None) -> None:
        mode, bars, tid = job.mode, job.bars, job.track_id
        try:
            problem = self.mic_problem()
            if problem:
                job.phase = "cancelled"
                self.countdown(mode, "error", bars, tid, message=problem)
                return
            if self._ptt is not None:
                self.ptt_cancel()
            self.countdown(mode, "armed", bars, tid, beats_left=job.count_in_bars * BEATS_PER_BAR)
            if not self.store.song.playing:
                # from a standstill: start on the bar before the top of the loop, so the count-in
                # runs over the end of the phrase and the take begins on its first bar
                self.engine.play_from_bar((-job.count_in_bars) % job.align_bars)
                self.engine.arm_recording(job)
                with self.edit_lock:
                    s = self.store.get()
                    s.playing = True
                    self.store.commit(s, undoable=False)
            else:
                self.engine.arm_recording(job)
            bar_s = BEATS_PER_BAR * 60.0 / max(40.0, self.store.song.bpm)
            job.done.wait(timeout=(job.align_bars + job.count_in_bars + bars + 2) * bar_s + 6.0)
            if job.phase != "captured":
                self.engine.cancel_recording()
                self.countdown(mode, "error", bars, tid, message="Recording cancelled.")
                return
            self.countdown(mode, "processing", bars, tid, progress=1.0)
            latency = float(settings.get("latency_ms") or 0.0)
            pre_s = TAKE_PRE_S if mode in ("hum_capture", "beatbox_capture", "vocal_record") else 0.0
            take = vocal_recorder.wait_and_capture(self.mic, job, 0.0 if mode == "calibrate" else latency, pre_s=pre_s)
            n = int(job.t_end - job.t_start)
            pre = int(pre_s * self.mic.sr)
            if take is None or take.shape[0] < n + pre or float(np.max(np.abs(take))) < 0.002:
                self.countdown(mode, "error", bars, tid,
                               message="No signal from the microphone. Check the input in settings and try again.")
                return
            if mode == "calibrate":
                self._finish_calibration(job, take)
            elif mode == "hum_capture":
                self._finish_hum(job, take, n, pre)
            elif mode == "beatbox_capture":
                self._finish_beatbox(job, take, n, pre)
            elif mode == "sample_capture":
                self._finish_sample(job, take, n, sample_preset or "my_voice")
            else:
                self._finish_vocal(job, take, n, pre)
        except Exception as e:
            log.exception("recording failed")
            self.countdown(mode, "error", bars, tid, message=f"Recording failed: {e}")
        finally:
            if self._rec_job is job:
                self._rec_job = None

    # ---- hummed lines and beatboxed drums: the take is kept, so it can be read again ---------
    _CENTERS = {"bass": 40, "chords": 60, "arp": 72, "melody": 72}

    def _stamp(self) -> str:
        return time.strftime("%H%M%S") + f"-{uuid.uuid4().hex[:4]}"

    def _take(self, path: str) -> tuple:
        """(kind-specific analysis, seconds) of a stored take, cached."""
        hit = self._takes.get(path)
        if hit is None:
            y, sr = vocal_recorder.load_mono(path)
            hit = (hum_to_midi.analyse(y, sr), y.shape[0] / sr, y, sr)
            self._takes[path] = hit
            for old in list(self._takes)[:-12]:
                del self._takes[old]
        return hit

    def read_take(self, track, song: SongState) -> list:
        """Notes from a track's stored take with its current reading settings (track.hum).
        Sets the track length to the take's length."""
        cfg = track.hum or HumConfig()
        bpm = float(track.clip_bpm or song.bpm)
        segs, seconds, y, sr = self._take(track.raw_clip_path)
        bars = max(1, min(32, int(round(seconds * bpm / 60.0 / BEATS_PER_BAR))))
        total = bars * float(BEATS_PER_BAR)
        track.length_bars = bars
        if track.origin == "beatbox":
            return sampling.beatbox_to_notes(y, sr, bpm, cfg.grid, total, cfg.start_beat, cfg.strength)
        tl = ChordTimeline.from_song(song)
        return hum_to_midi.segments_to_notes(segs, bpm, song.key, song.mode, cfg.grid, total, cfg.start_beat,
                                             self._CENTERS.get(track.role, 67), cfg.snap, cfg.strength, tl.chord_at)

    def _finish_notes_take(self, job: RecordJob, take: np.ndarray, n: int, origin: str, pre: int = 0) -> None:
        """`take` = `pre` samples from before the take started, then the n samples of the take."""
        tid = job.track_id
        sr = self.mic.sr
        total = job.bars * float(BEATS_PER_BAR)
        what = "hummed line" if origin == "hum" else "beatbox"
        start_beat = (job.start_beat - pre / sr * job.bpm / 60.0) % total
        raw_path = str(vocal_recorder.save_wav(f"{tid}-{self._stamp()}-{origin}.wav", np.ascontiguousarray(take[:pre + n]), sr))
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(tid)
            if t is None:
                self.countdown(job.mode, "error", job.bars, tid, message="The target track is gone.")
                return
            cfg = t.hum or HumConfig()
            probe = t.model_copy(update={"raw_clip_path": raw_path, "clip_bpm": job.bpm, "origin": origin,
                                         "hum": HumConfig(**{**cfg.model_dump(), "start_beat": start_beat})})
        notes = self.read_take(probe, s)                    # slow part (pitch tracking) outside the lock
        if not notes:
            self.countdown(job.mode, "error", job.bars, tid,
                           message="Couldn't find a melody in that take. Hum a bit louder, closer to the mic."
                           if origin == "hum" else "Couldn't find any hits in that take. Beatbox closer to the mic.")
            return
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(tid)
            if t is None:
                self.countdown(job.mode, "error", job.bars, tid, message="The target track is gone.")
                return
            t.notes, t.length_bars, t.gen = notes, job.bars, None
            t.origin, t.hum = origin, probe.hum
            t.raw_clip_path, t.clip_bpm = raw_path, job.bpm
            t.muted = False
            self.store.commit(s, label=f"{'Hummed a line' if origin == 'hum' else 'Beatboxed a pattern'} on {tid}", source="take")
        self.countdown(job.mode, "done", job.bars, tid, progress=1.0,
                       message=f"{len(notes)} {'notes' if origin == 'hum' else 'hits'} on {tid}")
        log.info("%s on %s: %d notes", what, tid, len(notes))

    def _finish_hum(self, job: RecordJob, take: np.ndarray, n: int, pre: int = 0) -> None:
        self._finish_notes_take(job, take, n, "hum", pre)

    def _finish_beatbox(self, job: RecordJob, take: np.ndarray, n: int, pre: int = 0) -> None:
        self._finish_notes_take(job, take, n, "beatbox", pre)

    def _finish_sample(self, job: RecordJob, take: np.ndarray, n: int, preset: str) -> None:
        """One sung note becomes a playable instrument."""
        tid = job.track_id
        sr = self.mic.sr
        smp = sampling.build_voice_sample(vocal_recorder.remove_dc_and_rumble(take[:n], sr), sr)
        if smp is None:
            self.countdown(job.mode, "error", job.bars, tid,
                           message="Couldn't find a steady note. Sing one long “aaah” at a comfortable pitch.")
            return
        path = config.RECORDINGS_DIR / f"{tid}-{self._stamp()}-sample.wav"
        sampling.save_voice_sample(smp, path, sr)
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(tid)
            if t is None:
                self.countdown(job.mode, "error", job.bars, tid, message="The target track is gone.")
                return
            t.sample_path, t.sample_root = str(path), float(smp["root"])
            if t.patch.engine != "voice_sampler":
                tools._set_sound(t, {"engine": "voice_sampler", "preset": preset})
            t.muted = False
            self.store.commit(s, label=f"Sampled my voice on {tid}", source="take")
        from backend.ai.music_theory import midi_to_name
        self.countdown(job.mode, "done", job.bars, tid, progress=1.0,
                       message=f"Your voice ({midi_to_name(int(round(smp['root'])))}) now plays {tid}")

    def _finish_vocal(self, job: RecordJob, take: np.ndarray, n: int, pre: int = 0) -> None:
        """`take` = `pre` samples from before the take started, the n samples of the take, a tail."""
        tid = job.track_id
        sr = self.mic.sr
        total = job.bars * float(BEATS_PER_BAR)
        spb = sr * 60.0 / job.bpm
        loop = vocal_recorder.make_loop(vocal_recorder.remove_dc_and_rumble(take, sr), n, sr, pre)
        loop = vocal_recorder.rotate_to_grid(loop, job.start_beat, total, spb)
        stamp = self._stamp()
        raw_path = vocal_recorder.save_wav(f"{tid}-{stamp}-raw.wav", loop, sr)
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(tid)
            if t is None:
                self.countdown(job.mode, "error", job.bars, tid, message="The vocal track is gone.")
                return
            cfg = t.vocal
            song_for_fx = s.model_copy(update={"bpm": job.bpm})
        out = vocal_fx.render_vocal(loop, cfg or VocalConfig(), song_for_fx, total, sr)
        path = vocal_recorder.save_wav(f"{tid}-{stamp}.wav", out, sr)
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(tid)
            if t is None:
                return
            t.raw_clip_path, t.audio_clip_path, t.clip_bpm = str(raw_path), str(path), job.bpm
            t.length_bars = job.bars
            t.vocal = cfg or VocalConfig()
            t.muted = False
            self.store.commit(s, label=f"Vocal take on {tid}", source="take")
        self.countdown(job.mode, "done", job.bars, tid, progress=1.0, message="Loop is in")

    def render_vocal(self, track_id: str) -> None:
        self.pool.submit(self._render_vocal, track_id)

    def _render_vocal(self, tid: str) -> None:
        try:
            song = self.store.song
            t = song.tracks.get(tid)
            if t is None or not t.raw_clip_path:
                return
            cfg = t.vocal
            self.toast("info", f"Styling {tid}…")
            raw, sr = vocal_recorder.load_mono(t.raw_clip_path)
            bpm = t.clip_bpm or song.bpm
            out = vocal_fx.render_vocal(raw, cfg, song.model_copy(update={"bpm": bpm}), t.length_bars * float(BEATS_PER_BAR), sr)
            path = vocal_recorder.save_wav(f"{tid}-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}.wav", out, sr)
            with self.edit_lock:
                s = self.store.get()
                tt = s.tracks.get(tid)
                if tt is None or tt.raw_clip_path != t.raw_clip_path or tt.vocal != cfg:
                    return                                   # superseded by a newer take or style
                tt.audio_clip_path = str(path)
                self.store.commit(s, undoable=False)
            self.toast("success", f"{tid}: {cfg.vocal_preset.replace('_', ' ')} is in")
        except Exception as e:
            log.exception("vocal render failed")
            self.toast("error", f"Vocal styling failed: {e}")

    # ------------------------------------------------------------------ latency calibration
    def calibrate(self) -> None:
        if self.mic_problem():
            self.toast("warn", self.mic_problem())
            return
        self.start_recording("calibrate", 2, "")

    def _finish_calibration(self, job: RecordJob, take: np.ndarray) -> None:
        """Find the delay between the clicks we played and the clicks (or claps) the mic heard."""
        sr = self.mic.sr
        hop = 32
        env = np.abs(take[: (take.shape[0] // hop) * hop]).reshape(-1, hop).max(axis=1)
        onset = np.maximum(0.0, np.diff(env, prepend=env[0]))
        spb = sr * 60.0 / job.bpm
        n_beats = job.bars * BEATS_PER_BAR
        max_lag = int(0.45 * sr / hop)
        idx = (np.arange(n_beats) * spb / hop).astype(int)
        score = np.array([onset[np.minimum(idx + lag, len(onset) - 1)].sum() for lag in range(max_lag)])
        if len(score) > 6:
            score = np.convolve(score, np.ones(3) / 3, mode="same")
        best = int(np.argmax(score))
        floor = float(np.median(score)) + 1e-9
        if score[best] < 4.0 * floor or score[best] < 0.02 * n_beats:
            self.countdown("calibrate", "error", job.bars, "",
                           message="Couldn't hear the clicks. Play through speakers (or hold a headphone to the mic) and retry.")
            return
        ms = round(best * hop / sr * 1000.0)
        settings.set("latency_ms", float(ms))
        self.broadcast({"type": "config", "config": self.config()})
        self.countdown("calibrate", "done", job.bars, "", progress=1.0, message=f"Latency set to {ms} ms")

    # ================================================================== mixer / transport / misc
    def restore_mix_after(self, bars: int, restore: dict[str, tuple[bool, bool]]) -> None:
        self._mix_timer += 1
        token = self._mix_timer
        tr = self.engine.transport
        target = (math.floor(tr.beat / BEATS_PER_BAR + 1e-6) + 1 + bars) * BEATS_PER_BAR

        def wait():
            lead = 1.5 * config.BLOCK_SIZE / tr.spb          # commit a block early: it lands on the bar
            deadline = time.monotonic() + (bars + 2) * BEATS_PER_BAR * 60.0 / max(40.0, tr.bpm) + 5
            while tr.beat < target - lead and time.monotonic() < deadline:
                if not tr.playing or token != self._mix_timer:
                    return
                time.sleep(0.004)
            with self.edit_lock:
                s = self.store.get()
                for tid, (muted, solo) in restore.items():
                    if tid in s.tracks:
                        s.tracks[tid].muted, s.tracks[tid].solo = muted, solo
                self.store.commit(s, undoable=False)
        self.pool.submit(wait)

    def set_mix(self, track_id: str, gain=None, pan=None, muted=None, solo=None) -> None:
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(track_id)
            if t is None:
                return
            kind = []
            if isinstance(gain, (int, float)):
                t.gain = max(0.0, min(1.5, float(gain)))
                kind.append("gain")
            if isinstance(pan, (int, float)):
                t.pan = max(-1.0, min(1.0, float(pan)))
                kind.append("pan")
            if isinstance(muted, bool):
                t.muted = muted
                kind.append("mute")
            if isinstance(solo, bool):
                t.solo = solo
                kind.append("solo")
            if kind:
                self.store.commit(s, label=f"{' / '.join(kind).capitalize()} {track_id}",
                                  coalesce=f"mix:{track_id}:{'/'.join(kind)}")

    def track_action(self, action: str, track_id: str, value=None) -> None:
        with self.edit_lock:
            s = self.store.get()
            if track_id not in s.tracks:
                return
            if action == "remove":
                del s.tracks[track_id]
                self.store.commit(s, label=f"Removed {track_id}")
            elif action == "midi_out":
                if value and not midi_out.available():
                    self.toast("warn", f"No virtual MIDI port: {midi_out.port_error() or 'unavailable'}")
                    return
                s.tracks[track_id].midi_out = bool(value)
                self.store.commit(s, label=f"MIDI out {track_id}")

    def transport(self, action: str) -> None:
        with self.edit_lock:
            s = self.store.get()
            want = {"play": True, "stop": False}.get(action, not s.playing)
            if want != s.playing:
                s.playing = want
                self.store.commit(s, undoable=False)

    def undo(self) -> None:
        with self.edit_lock:
            label = self.store.undo()
        self.toast("info", f"Undid: {label}" if label else "Nothing to undo")

    def redo(self) -> None:
        with self.edit_lock:
            label = self.store.redo()
        self.toast("info", f"Redid: {label}" if label else "Nothing to redo")

    def start_export(self, fmt: str) -> None:
        def work():
            try:
                self.toast("info", "Bouncing…")
                files = exporter.export_session(self.store.get(), fmt)
                self.broadcast({"type": "export", "files": files})
                self.toast("success", f"Exported {len(files)} file{'s' if len(files) != 1 else ''} to data/exports")
            except Exception as e:
                log.exception("export failed")
                self.toast("error", f"Export failed: {e}")
        self.pool.submit(work)

    def set_setting(self, key: str, value: Any) -> None:
        if key == "latency_ms":
            try:
                settings.set("latency_ms", max(0.0, min(500.0, float(value))))
            except (TypeError, ValueError):
                return
        elif key == "master_gain":
            try:
                g = max(0.0, min(1.5, float(value)))
            except (TypeError, ValueError):
                return
            settings.set("master_gain", g)
            self.engine.set_master_gain(g)
        elif key == "mic_source":
            if value not in ("auto", "studio", "browser"):
                return
            settings.set("mic_source", value)
            self.refresh_mic()
        elif key == "input_device":
            settings.set("input_device", None if value in ("", None) else value)
            self.mic.close_studio()
            self.refresh_mic()
            if self._mic_source != "studio" and (settings.get("mic_source") or "auto") != "browser":
                self.toast("warn", f"Could not open that input: {self.mic.error}")
        elif key == "output_device":
            settings.set("output_device", None if value in ("", None) else value)
            if not self.engine.open_stream():
                self.toast("error", f"Could not open that output: {self.engine.audio_error}")
        else:
            return
        self.broadcast({"type": "config", "config": self.config()})

    def session(self, action: str, name: str | None = None) -> None:
        if action == "new":
            with self.edit_lock:
                self.store.new_session()
            self.agent.reset()
            self.toast("info", "Fresh session")
        elif action == "save":
            saved = self.store.save(name)
            self.toast("success", f"Saved “{saved}”")
        elif action == "load" and name:
            with self.edit_lock:
                ok = self.store.load(name)
            if ok:
                self.agent.reset()
            self.toast("success" if ok else "error", f"Loaded “{name}”" if ok else f"Could not load “{name}”")
        self.broadcast({"type": "sessions", "names": self.store.list_sessions()})

    def hotkey(self, action: str, bars: int | str | None = None, track_id: str | None = None) -> dict:
        """Entry point for global hotkeys (HTTP) and in-app keys. hum / vocal / beatbox / sample
        record into `track_id` when given, else into a new slot. For a vocal, bars = "loop"
        records as many bars as the loop that is playing."""
        if action == "talk":
            return {"ok": True, "state": self.ptt_toggle()}
        if action == "cancel":
            self.ptt_cancel()
            self.cancel_recording()
            return {"ok": True}
        tid = tools.norm_id(track_id) if track_id else ""
        if tid and tid not in self.store.song.tracks:
            tid = ""
        takes = {"hum": ("record_hummed_melody", 2, "target_track_id", "Hum a line"),
                 "vocal": ("record_vocal_loop", 4, "track_id", "Record a vocal loop"),
                 "beatbox": ("record_beatbox", 2, "track_id", "Beatbox a pattern"),
                 "sample": ("sample_voice", 1, "track_id", "Sample my voice")}
        if action in takes:
            name, default_bars, key, text = takes[action]
            match = isinstance(bars, str) and bars.strip().lower() == "loop"
            try:
                n = default_bars if match else int(float(bars or default_bars))
            except (TypeError, ValueError):
                n = default_bars
            args: dict = {"bars": n}
            how = ""
            if match and action == "vocal":
                n = tools.loop_bars(self.store.song, tid) or n
                args, how = {"bars": n, "match_loop": True}, ", as long as the loop"
            res = self.ui_tool(name, {**args, **({key: tid} if tid else {})},
                               label=f"{text}, {n} bar{'s' if n != 1 else ''}{how}" + (f" (into {tid})" if tid else ""))
            return {"ok": all(r["ok"] for r in res)}
        if action in ("play", "stop", "toggle"):
            self.transport(action)
            return {"ok": True}
        if action == "undo":
            self.undo()
            return {"ok": True}
        if action == "redo":
            self.redo()
            return {"ok": True}
        return {"ok": False, "error": f"unknown action '{action}'"}
