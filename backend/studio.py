"""The studio: owns the song state, the audio engine, the microphone and the Helium agent,
and turns UI / voice / hotkey intents into bar-quantized changes.

Everything slow (model calls, pitch tracking, vocal rendering, bounces) runs on a small
worker pool; the audio thread only ever sees finished plans.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from backend import config
from backend.ai import grooves, tools
from backend.ai.agent import NO_KEY, HeliumAgent, local_brain
from backend.ai.music_theory import ChordTimeline
from backend.ai.quick import quick_command
from backend.audio import exporter, hum_to_midi, instruments, sampling, vocal_fx, vocal_recorder
from backend.audio.engine import AudioEngine, RecordJob
from backend.audio.fx_rack import FADE_CLOSED_HZ, chirp_sound
from backend.audio.instruments import midi_out, sf2_engine
from backend.audio.mic import MicHub, list_devices
from backend.audio.midi_in import FADER_TOP, MidiIn, Played
from backend.audio.performance import Performance
from backend.audio.voice import analysis, bleed
from backend.bars import BarJobs
from backend.config import BEATS_PER_BAR, SAMPLE_RATE, settings
from backend.state.history import describe_change
from backend.state.models import HumConfig, SongState, TakePiece, VocalConfig, VoiceTake
from backend.state.store import StateStore
from backend.voice_desk import VoiceDesk

log = logging.getLogger("helium.studio")
VERSION = "2.1.0"
ACTIVITY_LOG = config.DATA_DIR / "activity.jsonl"
KEEP_ACTIONS = 60
VOICE_RENDER = 2             # raise it when a vocal chain changes, so old renders are not reused
LISTEN_S = 4.0               # how much from before a take is used to learn what the speakers sound like
TAKE_PRE_S = 0.09            # hummed / beatboxed takes keep this much audio from before beat one

TEXT = "_json"               # a message that brings its JSON along (see state_text)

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


def check_key(service: str, key: str) -> tuple[bool, str]:
    """Ask the service whether it knows a key. Costs nothing; a dead line does not refuse the key."""
    import urllib.error
    import urllib.request
    name = "OpenRouter" if service == "openrouter" else "Google"
    if service == "openrouter":
        req = urllib.request.Request(config.OPENROUTER_URL.replace("/chat/completions", "/key"), headers={"Authorization": f"Bearer {key}"})
    else:
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1", headers={"x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            r.read()
        return True, f"{name} accepted the key. Helium is ready"
    except urllib.error.HTTPError as e:
        if e.code in (400, 401, 403):
            return False, f"{name} does not accept this key. Copy it again, all of it."
    except OSError:
        pass
    return True, f"The key is saved, but {name} could not be reached to check it"


class Studio:
    def __init__(self, autosave: bool = True, offline: bool = False):
        self.store = StateStore(autosave=autosave, describe=describe_change)
        self.engine = AudioEngine(offline=offline)
        self.mic = MicHub(self.engine)
        self.agent = HeliumAgent(self)
        self.desk = VoiceDesk(self)
        self._glance: tuple[float, dict | None] = (0.0, None)      # the note being sung, and when it was looked at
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
        self.bars = BarJobs(self.engine.transport)
        self._drops: dict[str, tuple] = {}           # track -> (muted, solo) before and during a drop, bar it ends on
        self._queued: tuple[int, int] | None = None  # (scene slot, bar line it waits for)
        self._fade_mark = (-1, False)                # newest undo step when the last fade began, and whether it is the fade's
        self._performance: Performance | None = None
        self._live_files: list[dict] = []            # performances recorded in this run
        self._exported: list[dict] = []              # files of the last export
        self.midi = MidiIn(self._midi_act, self._midi_note, self._midi_changed, self._midi_value)
        self.played = Played()
        self.armed: str | None = None                # the track a keyboard plays
        self._voice_lock = threading.Lock()
        self._rendering: set = set()                 # sung loops being rendered now
        self._asked: set = set()                     # and every one asked for since the start
        self._devices: dict | None = None
        self._mic_source = "browser"
        self._sync_now = False                       # apply the next change at once, not on the bar
        self._sync_bar = False                       # hold its mix back to the bar line as well
        self._sync_fades: list | None = None
        self._wire: dict[int, tuple] = {}            # id(note list) -> (the list, its JSON)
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
        self.bars.start()
        self.midi.start()
        self.refresh_mic()
        self.pool.submit(self._warm_up)

    def stop(self) -> None:
        try:
            self.store._write_autosave()
        except Exception:  # pragma: no cover
            pass
        self.bars.stop()
        self.midi.stop()
        self.mic.close_studio()
        if self._performance is not None:            # closing the studio must not cost the recording
            self._performance.finish()
            self._performance.wait()
        self.engine.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _warm_up(self) -> None:
        t0 = time.monotonic()
        try:
            analysis.warm_up()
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
        self.engine.sync(song, immediate=self._sync_now, mix_on_bar=self._sync_bar, fades=self._sync_fades)
        if self.outbox:
            self.broadcast({"type": "state", TEXT: self.state_text()})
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

    def state_text(self) -> str:
        """state_msg() as JSON. The notes of a song are nearly all of it and rarely change, so each
        note list is written once and reused: a fader move costs the same on any song."""
        song, wire = self.store.song, {}
        lists = {tid: t.notes for tid, t in song.tracks.items()}
        light = song.model_copy(update={"tracks": {tid: t.model_copy(update={"notes": []}) for tid, t in song.tracks.items()}})
        data = {"type": "state", "song": self.wire_song(light), "rev": self.store.rev,
                "can_undo": self.store.can_undo, "can_redo": self.store.can_redo}
        parts = []
        for tid, notes in lists.items():
            hit = self._wire.get(id(notes))
            if hit is None:
                hit = (notes, json.dumps([n.model_dump() for n in notes], separators=(",", ":")))
            wire[id(notes)] = hit
            head = json.dumps({k: v for k, v in data["song"]["tracks"][tid].items() if k != "notes"}, separators=(",", ":"))
            parts.append(f'{json.dumps(tid)}:{head[:-1]},"notes":{hit[1]}}}')
        for k, v in list(self._wire.items())[-64:]:          # scenes come back to lists seen before
            wire.setdefault(k, v)
        self._wire = wire
        data["song"]["tracks"] = "@"
        return json.dumps(data, separators=(",", ":")).replace('"tracks":"@"', '"tracks":{' + ",".join(parts) + "}", 1)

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
            "latency_ms": self.latency_ms(),
            "sf2": getattr(sf2, "name", None) if sf2 else None,
            "midi_out": bool(midi_out.available()),
            "master_gain": float(settings.get("master_gain") or 0.9),
            "launch_bars": int(settings.get("launch_bars") or 1),
            "low_delay": bool(settings.get("low_delay")),
            "metronome": bool(self.engine.metronome),
            "key_source": config.key_source(),
            "calibrated": self._audio_path() in (settings.get("latencies") or {})
            or settings.get("calibrated_for") in (self._audio_path(), self._old_path()),
            "data_dir": str(config.DATA_DIR),
        }

    def _audio_path(self) -> str:
        """The way sound takes from the speakers to the takes: another device has another delay."""
        mic = self.mic.browser_device if self._mic_source == "browser" else ""
        return f"{self._mic_source}|{mic or settings.get('input_device') or ''}|{self.engine.output_name or ''}"

    def _old_path(self) -> str:
        """The same while the browser has not said which microphone it uses, and up to version 2.1."""
        return f"{self._mic_source}|{settings.get('input_device') or ''}|{self.engine.output_name or ''}"

    def latency_ms(self) -> float:
        """How late the microphone is against the loop with the devices in use: measured or set by
        hand if somebody did, else what the devices say themselves."""
        path, anyhow = self._audio_path(), self._old_path()
        known = settings.get("latencies") or {}
        for p in (path, anyhow):                 # set before the browser said which microphone: good for all of them
            if p in known:
                return float(known[p])
        own, whose = float(settings.get("latency_ms") or 0.0), settings.get("calibrated_for")
        chosen = own != config.LATENCY_DEFAULT_MS
        if own and (whose in (path, anyhow) or whose is None and chosen):         # from an earlier version
            return own
        guess = self.mic.round_trip_ms()
        return own if guess is None else float(round(guess))

    def _set_latency(self, ms: float) -> None:
        path = self._audio_path()
        settings.set("latencies", {**(settings.get("latencies") or {}), path: float(ms)})
        settings.set("latency_ms", float(ms))
        settings.set("calibrated_for", path)

    def _sung_now(self) -> dict | None:
        """The note that goes into the microphone at this moment, looked at every 60 ms while it counts."""
        if self._ptt is None and not self._recording_active():
            return None
        t, last = self._glance
        now = time.monotonic()
        if now - t >= 0.055:
            n = int(0.05 * self.mic.sr)
            midi, clarity, rms = analysis.glance(self.mic.read(self.mic.written - n, n), self.mic.sr)
            last = {"midi": midi, "clarity": clarity, "rms": round(rms, 4)}
            self._glance = (now, last)
        return last

    def catalog(self) -> dict:
        if self._catalog is None:
            self._catalog = {
                "engines": instruments.catalog(), "sounds": instruments.sounds(), "categories": list(instruments.CATEGORIES),
                "engine_info": instruments.engine_info(), "styles": grooves.STYLES, "style_info": grooves.style_list(),
                "vocal_presets": list(vocal_fx.PRESETS), "vocal_library": vocal_fx.LIBRARY, "harmonies": vocal_fx.HARMONIES,
                "starters": [{k: s[k] for k in ("id", "label", "hint")} for s in STARTERS]}
        return self._catalog

    def hello(self) -> dict:
        return {
            "type": "hello", "version": VERSION, "config": self.config(), "catalog": self.catalog(),
            "devices": self.devices(refresh=True), "sessions": self.store.list_sessions(),
            "midi": self.midi_msg(), "files": self._exported + self._live_files,
            "actions": self._old_actions + self._actions, "history": self.store.history(),
        }

    def audible_beat(self) -> float:
        """The beat the listener hears right now (the render thread runs a few blocks ahead)."""
        eng = self.engine
        tr = eng.transport
        if not tr.playing:
            return 0.0
        rendered, beat = eng.clock
        lag = max(0.0, rendered - eng.device_timeline_now()) + eng.output_latency() * eng.sr
        return max(0.0, beat - lag / tr.spb)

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
            "queued": self._queued_msg(), "fades": eng.fades(),
            "live_rec": None if self._performance is None else
            {"on": self._performance.state != "waiting", "seconds": round(self._performance.seconds, 1)},
            "talking": self._ptt is not None, "voice": self._sung_now(),
        }

    def _queued_msg(self) -> dict | None:
        q = self._queued
        if q is None or not self.engine.transport.playing:
            return None
        return {"slot": str(q[0]), "bars": max(1, q[1] - int(self.engine.transport.beat // BEATS_PER_BAR))}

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

    def _agent_turn(self, aid: str, source: str, text: str | None, wav: bytes | None, take=None) -> None:
        t0 = time.monotonic()
        try:
            calls = quick_command(text, self.store.song) if text else None
            if calls:                                        # one meaning only: no need to ask Helium
                res = tools.execute(self, calls, label=text[:80], source=source)
                self.emit_action(aid, "done", source, transcript=text, tool_calls=res,
                                 reply=self.agent.done_locally(text, res), latency_ms=(time.monotonic() - t0) * 1000)
                return
            if not self.agent.available:
                calls = local_brain(text, self.store.song) if text else []
                if not calls:
                    self.emit_action(aid, "error", source, transcript=text or "",
                                     error=NO_KEY + " Until then, starters and simple typed commands (\"house 909 drums\", "
                                           "\"mute bass\", \"120 bpm\") still work.")
                    return
                res = tools.execute(self, calls, label=text or "", source=source)
                self.emit_action(aid, "done", source, transcript=text or "", tool_calls=res,
                                 reply="Done (basic offline mode, no Helium key).",
                                 latency_ms=(time.monotonic() - t0) * 1000)
                return

            def update(status="acting", transcript="", reply="", tool_calls=None):
                self.emit_action(aid, status, source, transcript=transcript or (text or ""), reply=reply, tool_calls=tool_calls)

            res = self.agent.run(text=text, wav=wav, on_update=update, **({"take": take} if take is not None else {}))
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
        if name == "fade":
            return f"{str(a.get('action') or '').replace('_', ' ').capitalize()}, {a.get('bars') or 4} bars"
        if name == "set_loop_length":
            return f"Loop length: {a.get('bars')} bars"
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
            self._mend_voices()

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
        self.scene_launched()
        self.cancel_fades()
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
            else:
                problem = self.mic_problem()
            if problem:
                self.toast("warn", problem)
                self.broadcast({"type": "ptt_state", "on": False, "hands_free": False})
                return False
            aid = uuid.uuid4().hex[:10]
            cap = self.mic.begin_capture()
            self._ptt = {"id": aid, "mark": cap.first, "cap": cap, "bpm": self.engine.transport.bpm,
                         "t0": time.monotonic(), "hands_free": hands_free}
        self.engine.set_duck(True)
        self.pool.submit(self.agent.warm)
        self.emit_action(aid, "listening", "voice")
        self.broadcast({"type": "ptt_state", "on": True, "hands_free": hands_free})
        if hands_free:
            self.pool.submit(self._auto_stop, aid)
        limit = threading.Timer(config.TALK_MAX_S, self._talk_limit, (aid,))
        limit.daemon = True
        limit.start()
        return True

    def _talk_limit(self, aid: str) -> None:
        p = self._ptt
        if p is not None and p["id"] == aid:
            self.toast("info", f"That was {config.TALK_MAX_S:.0f} seconds, the longest a recording gets")
            self.ptt_stop()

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
        held: list[float] = []                               # the pitch, as long as it stays where it is
        patience = 1.2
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
            midi = analysis.glance(chunk, sr)[0] if rms > thr and patience < 2.0 else None
            held = [*held, midi] if midi is not None and (not held or abs(midi - held[0]) < 0.7) else []
            if len(held) >= 7:                               # a held note: this is singing, and songs have rests
                patience = 2.6
            if spoke_at and now - last_voice > patience and now - spoke_at > 0.6:
                return self.ptt_stop()
            if not spoke_at and now - start > 7.0:
                return self.ptt_cancel("Didn't hear anything. Tap the hotkey and talk.")
            if now - start > config.TALK_MAX_S - 0.5:
                return self.ptt_stop()

    def _voice_turn(self, p: dict) -> None:
        aid = p["id"]
        time.sleep(0.18)                                   # let the last syllable arrive from the mic
        if self.mic.end_capture(p["cap"].seq) is None:       # another recording has begun since: this one is over
            self.broadcast({"type": "ai_cancel", "id": aid})
            return
        if self.mic.written - p["cap"].first < 0.15 * self.mic.sr:
            self.emit_action(aid, "error", "voice", error="Too short. Hold the key while you talk.")
            return
        try:
            take = self.desk.take_of(p["cap"], p["bpm"])
        except Exception as e:
            log.exception("could not listen to the recording")
            self.emit_action(aid, "error", "voice", error=f"Something broke: {e}")
            return
        kind = take.voice.kind
        if kind == "silence":                              # nothing is sent, nothing is changed
            self.emit_action(aid, "error", "voice", error="Didn't hear anything. Check the microphone level in settings.")
            return
        if self.agent.available:
            wav = vocal_recorder.wav_bytes_16k(take.audio, take.sr, config.PTT_SAMPLE_RATE)
            self._agent_turn(aid, "voice", None, wav, take)
            return
        if kind == "spoken":
            self.emit_action(aid, "error", "voice", error=NO_KEY + " Without one, hum or beatbox while you hold the button: "
                                                                   "that becomes notes and drums here on this computer.")
            return
        t0 = time.monotonic()
        what = "drums" if kind == "percussive" else "melody"
        res = tools.execute(self, [("voice_to_notes", {"what": what})], label="Beatboxed" if what == "drums" else "Hummed", source="voice")
        good = res[0]["ok"]
        self.emit_action(aid, "done" if good else "error", "voice", tool_calls=res, reply="Your idea is in the loop." if good else "",
                         error=None if good else res[0]["result"], latency_ms=(time.monotonic() - t0) * 1000)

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
            latency = self.latency_ms()
            pre_s = TAKE_PRE_S if mode in ("hum_capture", "beatbox_capture", "vocal_record") else 0.0
            take = vocal_recorder.wait_and_capture(self.mic, job, 0.0 if mode == "calibrate" else latency, pre_s=pre_s)
            n = int(job.t_end - job.t_start)
            pre = int(pre_s * self.mic.sr)
            if take is None or take.shape[0] < n + pre or float(np.max(np.abs(take))) < 0.002:
                self.countdown(mode, "error", bars, tid,
                               message="No signal from the microphone. Check the input in settings and try again.")
                return
            if mode in ("hum_capture", "beatbox_capture"):
                take, job.on_speakers = self._voice_only(job, take, pre, latency)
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
        if cfg.skip:
            segs = [x for x in segs if not any(a - 0.02 <= x[0] < b for a, b in cfg.skip)]
        tl = ChordTimeline.from_song(song)
        return hum_to_midi.segments_to_notes(segs, bpm, song.key, song.mode, cfg.grid, total, cfg.start_beat,
                                             self._CENTERS.get(track.role, 67), cfg.snap, cfg.strength, tl.chord_at)

    def _voice_only(self, job: RecordJob, take: np.ndarray, pre: int, latency_ms: float) -> tuple[np.ndarray, bool]:
        """The take without the loop from the speakers, and whether that was in there. The bars before it are listened to as well:
        there the loop is alone, which shows best how it sounds in this room."""
        sr = self.mic.sr
        lead = int(LISTEN_S * sr)
        t0, size = job.t_start - pre - lead, lead + take.shape[0]
        heard, there = bleed.remove(self.mic.read_timeline(t0, size, latency_ms * sr / 1000.0), self.engine.sent(t0, size), sr)
        if not there:
            return take, False
        log.info("the loop from the speakers was taken out of the recording")
        return heard[lead:], True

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
            heard = tools.heard_tracks(s, tid)
        skip = self.desk.not_the_line(take[:pre + n], sr, start_beat, job.bpm, heard, job.on_speakers) if origin == "hum" else []
        probe = t.model_copy(update={"raw_clip_path": raw_path, "clip_bpm": job.bpm, "origin": origin,
                                     "hum": HumConfig(**{**cfg.model_dump(), "start_beat": start_beat, "skip": skip})})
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
        voice = analysis.analyse(loop, sr)
        sung = sum(b - a for a, b in voice.sung) > 0.4 * sum(b - a for a, b in voice.segments)
        kept = VoiceTake(path=str(raw_path), bpm=job.bpm, pieces=[TakePiece(start_s=0.0, end_s=n / sr, beat=0.0)],
                         segments=[(round(a, 2), round(b, 2)) for a, b in voice.segments[:64]])

        def place(t) -> None:                                # the new take on its track, not styled yet
            t.raw_clip_path, t.clip_bpm, t.length_bars, t.transpose = str(raw_path), job.bpm, job.bars, 0
            t.take = kept
            if t.vocal is None:                              # nobody has asked for a sound
                t.vocal = VocalConfig(**tools.FRESH_VOCAL) if sung else VocalConfig()

        s = self.store.get()
        t = s.tracks.get(tid)
        if t is None:
            self.countdown(job.mode, "error", job.bars, tid, message="The vocal track is gone.")
            return
        place(t)
        path = self.voice_path(t, s)
        out = vocal_fx.render_vocal(loop, t.vocal, s.model_copy(update={"bpm": job.bpm}), total, sr)
        vocal_recorder.save_wav(path.name, out, sr)
        with self.edit_lock:
            s = self.store.get()
            t = s.tracks.get(tid)
            if t is None:
                return
            place(t)
            t.audio_clip_path = str(path)
            t.muted = False
            self.store.commit(s, label=f"Vocal take on {tid}", source="take")
            changed = self.voice_path(t, s) != path          # another style or key was chosen meanwhile
        if changed:
            self.render_vocal(tid)
        self.countdown(job.mode, "done", job.bars, tid, progress=1.0, message="Loop is in")

    # ---- sung loops: the raw take is kept, what you hear is rendered from it
    @staticmethod
    def voice_path(track, song: SongState):
        """Where the rendered loop of a take belongs. The name says everything it depends on, so
        going back to an earlier style or key finds the file that is already there."""
        cfg = track.vocal or VocalConfig()
        needs = vocal_fx.follows_harmony(cfg)
        sig = [VOICE_RENDER, cfg.model_dump_json(), track.transpose, track.length_bars, round(track.clip_bpm or song.bpm, 3),
               [song.key, song.mode] if needs else None,
               [(c.chord, c.bars) for c in song.progression] if needs == "chords" else None]
        raw = Path(track.raw_clip_path)
        stem = raw.stem[:-4] if raw.stem.endswith("-raw") else raw.stem
        return config.RECORDINGS_DIR / f"{stem}-{hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:10]}.wav"

    def fit_voices(self, song: SongState, post: list) -> None:
        """Before a commit: sung loops whose style, key or chords change with it. One that was
        rendered before lands together with the rest, the others follow on a later bar."""
        now = self.store.song
        for t in sorted(song.tracks.values(), key=lambda t: t.muted):      # what is heard comes first
            was = now.tracks.get(t.id)
            if t.patch.engine != "audio_loop" or not t.raw_clip_path or was is None or was.raw_clip_path != t.raw_clip_path:
                continue
            path = self.voice_path(t, song)
            if path == self.voice_path(was, now):
                continue
            if path.is_file():
                t.audio_clip_path = str(path)
            else:
                post.append(lambda tid=t.id: self.render_vocal(tid))

    def render_vocal(self, track_id: str) -> None:
        song = self.store.song
        t = song.tracks.get(track_id)
        if t is not None and t.raw_clip_path:                # noted now: by the time a worker is free it may be undone
            self._asked.add(self.voice_path(t, song))
        self.pool.submit(self._render_vocal, track_id)

    def _render_vocal(self, tid: str) -> None:
        path = None
        try:
            song = self.store.song
            t = song.tracks.get(tid)
            if t is None or not t.raw_clip_path:
                return
            cfg = t.vocal or VocalConfig()
            want = self.voice_path(t, song)
            if t.audio_clip_path == str(want):
                return
            with self._voice_lock:
                if want in self._rendering:                  # the running one brings it in
                    return
                self._rendering.add(want)
            path = want
            if not path.is_file():
                self.toast("info", f"Styling {tid}…")
                raw, sr = vocal_recorder.load_mono(t.raw_clip_path)
                out = vocal_fx.render_vocal(raw, cfg, song.model_copy(update={"bpm": t.clip_bpm or song.bpm}),
                                            t.length_bars * float(BEATS_PER_BAR), sr, t.transpose)
                vocal_recorder.save_wav(path.name, out, sr)
            def bring_in() -> None:
                with self.edit_lock:
                    s = self.store.get()
                    tt = s.tracks.get(tid)
                    if tt is None or not tt.raw_clip_path or self.voice_path(tt, s) != path:
                        return                               # superseded by a newer take, style or key
                    tt.audio_clip_path = str(path)
                    self.store.commit(s, undoable=False)
                self.toast("success", f"{tid}: {cfg.vocal_preset.replace('_', ' ')} is in")

            if t.audio_clip_path is None and self.engine.transport.playing:
                self.bars.add(f"voice:{tid}", self._entry_bar(t), bring_in)
            else:
                bring_in()
        except Exception as e:
            log.exception("vocal render failed")
            self.toast("error", f"Vocal styling failed: {e}")
        finally:
            if path is not None:
                with self._voice_lock:
                    self._rendering.discard(path)

    def _mend_voices(self) -> None:
        """After going through the history or loading (call with the edit lock held): a step can be
        older than the rendering of its voices, which was only ever put into the newest one."""
        s = self.store.get()
        ready = False
        for t in s.tracks.values():
            if t.patch.engine != "audio_loop" or not t.raw_clip_path or not Path(t.raw_clip_path).is_file():
                continue
            path = self.voice_path(t, s)
            silent = not t.audio_clip_path or not Path(t.audio_clip_path).is_file()
            if t.audio_clip_path == str(path) or not (silent or path in self._asked):
                continue
            if path.is_file():
                t.audio_clip_path, ready = str(path), True
            else:
                self.render_vocal(t.id)
        if ready:
            self.store.commit(s, undoable=False)

    def _entry_bar(self, t) -> int:
        """The next bar line on which a new sung loop can come in without starting inside a word."""
        soon = self.bars.next_bar()
        tr = self.engine.transport
        if soon * BEATS_PER_BAR - tr.beat < 0.35 * tr.bpm / 60.0:      # too close to make it
            soon += 1
        y, sr = vocal_recorder.load_mono(t.raw_clip_path)
        bar = max(1, y.shape[0] // max(1, t.length_bars))
        w = int(0.04 * sr)
        loud = float(np.sqrt(np.mean(y ** 2))) + 1e-9
        for k in range(t.length_bars):
            line = ((soon + k) % t.length_bars) * bar
            if np.sqrt(np.mean(np.take(y, np.arange(line - w, line), mode="wrap") ** 2)) < 0.12 * loud:
                return soon + k
        return soon

    # ------------------------------------------------------------------ latency calibration
    def calibrate(self) -> None:
        if self.mic_problem():
            self.toast("warn", self.mic_problem())
            return
        self.start_recording("calibrate", 2, "")

    def _finish_calibration(self, job: RecordJob, take: np.ndarray) -> None:
        """Find the delay between the chirps we played and the chirps (or claps) the mic heard."""
        sr = self.mic.sr
        exact = vocal_recorder.chirp_delay(take, chirp_sound(sr)[0], job.bars * BEATS_PER_BAR, sr * 60.0 / job.bpm, sr)
        if exact is not None:
            return self._calibrated(job, round(exact * 1000.0, 1))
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
        self._calibrated(job, float(round(best * hop / sr * 1000.0)))

    def _calibrated(self, job: RecordJob, ms: float) -> None:
        self._set_latency(ms)
        self.broadcast({"type": "config", "config": self.config()})
        self.countdown("calibrate", "done", job.bars, "", progress=1.0, message=f"Latency set to {ms:g} ms")

    # ================================================================== mixer / transport / misc
    def restore_mix_after(self, bars: int, changed: dict[str, tuple]) -> None:
        """End a drop after `bars` bars. `changed` maps a track to its (muted, solo) before and
        during it. Only what is still as the drop left it goes back: a scene launched meanwhile, or
        a mute the user flipped, stays."""
        with self.edit_lock:
            bar = self.bars.next_bar() + bars
            for tid, (before, during) in changed.items():
                waiting = self._drops.get(tid)
                if waiting is not None:                      # a drop inside a drop: back to the first one's start
                    before = waiting[0]
                self._drops[tid] = (before, during, bar)
        self.bars.add(f"drop:{bar}", bar, lambda: self._end_drop(bar))

    def _end_drop(self, bar: int) -> None:
        with self.edit_lock:
            s = self.store.get()
            for tid in [k for k, d in self._drops.items() if d[2] == bar]:
                (muted, solo), (was_muted, was_solo), _ = self._drops.pop(tid)
                t = s.tracks.get(tid)
                if t is None:
                    continue
                if t.muted == was_muted:
                    t.muted = muted
                if t.solo == was_solo:
                    t.solo = solo
            self.commit(s, on_bar=True, undoable=False)

    def _forget_drops(self) -> None:
        self.bars.cancel("drop:")
        self._drops.clear()

    # ---- scenes that wait for a longer bar line
    def bars_to_launch(self, every: int | None = None) -> int:
        """Bars until a scene launched now would come in, counted from the running bar: 1 is the
        next bar line, 0 means the loop is stopped."""
        if not self.engine.transport.playing:
            return 0
        every = max(1, int(every or settings.get("launch_bars") or 1))
        nxt = self.bars.next_bar()
        return 1 + (-nxt) % every

    def queue_launch(self, slot: int, every: int | None = None) -> None:
        wait = self.bars_to_launch(every)
        bar = self.bars.next_bar() + max(0, wait - 1)

        def go() -> None:
            self._queued = None
            if str(slot) in self.store.song.scenes:
                name = self.store.song.scenes[str(slot)].name
                tools.execute(self, [("scene", {"action": "launch", "slot": slot, "_due": True})],
                              label=f"Launch scene {slot} “{name}”", source="scene")
        self._queued = (slot, bar)
        self.bars.add("launch", bar, go)

    def waiting_scene(self) -> int | None:
        return self._queued[0] if self._queued is not None else None

    # ---- MIDI controllers and keyboards
    def midi_msg(self) -> dict:
        return {"type": "midi", **self.midi.state(), "armed": self.armed}

    def _midi_changed(self) -> None:
        self.broadcast(self.midi_msg())

    def midi_command(self, action: str, target: str | None = None) -> None:
        if action == "learn":
            self.midi.learn(target)
        elif action == "forget" and target:
            self.midi.forget(target)
        elif action == "arm":
            self.midi.release_all()
            self.armed = target if target in self.store.song.tracks else None
            self._midi_changed()

    def _strip(self, n: int):
        """The n-th channel strip, as the mixer shows them: the band, hummed parts, sung loops
        (frontend/src/lib/strips.ts)."""
        tracks = sorted(self.store.song.tracks.values(), key=lambda t: 2 if t.role == "vocal" else 1 if t.origin else 0)
        return tracks[n - 1] if 1 <= n <= len(tracks) else None

    def _midi_value(self, target: str) -> float | None:
        """Where a fader stands on screen, 0..1."""
        if target == "master":
            return min(1.0, float(settings.get("master_gain") or 0.0) / FADER_TOP)
        t = self._strip(int(target.partition(":")[2]))
        return None if t is None else min(1.0, t.gain / FADER_TOP)

    def _midi_act(self, target: str, value: float, pressed: bool) -> None:
        """A taught knob or pad. Runs on the MIDI driver's thread, so anything slow is handed on."""
        name, _, n = target.partition(":")
        t = self._strip(int(n)) if name in ("fader", "mute", "solo") else None
        if name == "talk":                                   # hold the pad to talk, like the space bar
            self.pool.submit(self.ptt_start if pressed else self.ptt_stop)
        elif name == "master":
            self.set_setting("master_gain", value * FADER_TOP)
        elif name == "fader" and t is not None:
            self.set_mix(t.id, gain=value * FADER_TOP)
        elif not pressed:
            return
        elif name == "mute" and t is not None:
            self.pool.submit(self.set_mix, t.id, muted=not t.muted)
        elif name == "solo" and t is not None:
            self.pool.submit(self.set_mix, t.id, solo=not t.solo)
        elif name == "scene":
            slot = str(int(n))
            if slot in self.store.song.scenes:
                self.pool.submit(self.ui_tool, "scene", {"action": "launch", "slot": int(n)}, None, True)
        elif name == "play":
            self.pool.submit(self.transport, "toggle")
        elif name == "record":
            self.pool.submit(self.record_performance, not self.performing)
        elif name == "metronome":
            self.set_setting("metronome", not self.engine.metronome)

    def _keyboard_track(self) -> str | None:
        """The armed track. Without one, playing arms the newest part that has a sound of its own."""
        tracks = self.store.song.tracks
        if self.armed in tracks and tracks[self.armed].patch.engine not in ("audio_loop", "midi_out"):
            return self.armed
        can = [t.id for t in tracks.values() if t.patch.engine not in ("audio_loop", "midi_out")]
        tuned = [i for i in can if tracks[i].role not in ("drums", "percussion")]
        self.armed = (tuned or can or [None])[-1]
        self._midi_changed()
        return self.armed

    def _midi_note(self, on: bool, pitch: int, vel: int) -> None:
        tid = self._keyboard_track()
        if tid is None:
            return
        self.engine.live_note(tid, on, pitch, vel)
        if self.engine.transport.playing:
            beat = self.audible_beat()
            if on:
                self.played.on(tid, pitch, vel, beat)
            else:
                self.played.off(tid, pitch, beat)
        elif on:
            self.played.clear()                              # beats start over with the next play

    def last_played_track(self) -> str:
        notes = self.played.notes
        return notes[-1][0] if notes else ""

    def played_notes(self, tid: str, bars: int, grid: float) -> list[dict]:
        return self.played.last_pass(tid, bars, self.audible_beat(), grid)

    # ---- the performance, as the room hears it
    @property
    def performing(self) -> bool:
        return self._performance is not None

    def record_performance(self, on: bool) -> None:
        with self.edit_lock:
            p = self._performance
            if on == (p is not None):
                return
            if not on:
                p.finish()
                return
            name = f"live-{time.strftime('%Y%m%d-%H%M%S')}"
            p = Performance(config.EXPORTS_DIR / name / f"{name}.wav", self._performance_ended, self.engine.sr)
            self._performance = p
            playing = self.engine.transport.playing
            self.engine.command(lambda: setattr(self.engine, "tap", p.armed(playing).feed))
        self.toast("info", "Recording what you play, from the next bar line" if playing else "Recording starts when you press play")

    def _performance_ended(self, p: Performance) -> None:
        self.engine.command(lambda: setattr(self.engine, "tap", None))
        if self._performance is p:
            self._performance = None
        if p.failed:
            self.toast("error", f"The recording stopped: {p.failed}")
        elif not p.frames:
            self.toast("info", "Nothing was played, so nothing was recorded")
        else:
            self._live_files = [{"name": p.path.name, "url": f"/exports/{p.path.parent.name}/{p.path.name}", "kind": "live"}] + self._live_files[:9]
            self._send_files()
            m, s = divmod(int(round(p.seconds)), 60)
            self.toast("success", f"Recorded {m}:{s:02d}. The WAV is in the export menu")

    def _send_files(self) -> None:
        self.broadcast({"type": "export", "files": self._exported + self._live_files})

    def cancel_launch(self) -> bool:
        self._queued = None
        return self.bars.cancel("launch") > 0

    def scene_launched(self) -> None:
        """A scene sets every mute itself, so nothing that was waiting may undo it."""
        self.cancel_launch()
        self._forget_drops()

    # ---- fades over several bars
    def after_fade(self, bars: int, ids: list[str], kind: str) -> None:
        """What a fade leaves behind once it is through: the track muted, its filter closed, or,
        when the whole mix faded out, the loop stopped."""
        bar = self.bars.next_bar() + bars

        def end() -> None:
            with self.edit_lock:
                s = self.store.get()
                if not ids:
                    return self.transport("stop")
                there = [s.tracks[i] for i in ids if i in s.tracks]
                for t in there:
                    if kind == "out":
                        t.muted = True
                    else:
                        t.fx.lowpass_hz = FADE_CLOSED_HZ
                names = ", ".join(t.id for t in there)
                self.commit(s, on_bar=True, label=f"Faded out {names}" if kind == "out" else f"Closed the filter on {names}")
        # the whole mix: stop on the bar line, not a moment before the last of it has faded
        self.bars.add(f"fade:{kind}:{','.join(sorted(ids))}", bar, end, on_stop=bool(ids))

    def cancel_fades(self) -> bool:
        """Stop what is moving and go back to the plain mix."""
        running = bool(self.engine.fades())
        self.bars.cancel("fade:")
        self.engine.clear_fades()
        return running

    def commit(self, song: SongState, on_bar: bool = False, fades: list | None = None, **kw) -> None:
        """store.commit, with a say in when the mix is heard. `on_bar`: mutes, levels and effects
        land on the bar line with the notes. `fades` start on that bar line."""
        with self.edit_lock:
            before = self.store.top
            self._sync_bar, self._sync_fades = on_bar or bool(fades), fades
            try:
                self.store.commit(song, **kw)
            finally:
                self._sync_bar, self._sync_fades = False, None
            if fades:
                self._fade_mark = (self.store.top, self.store.top != before)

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

    def undo(self, steps: int = 1, quiet: bool = False) -> None:
        """What is still on its way goes first: a scene that waits for its bar, a running fade."""
        if self.cancel_launch():
            self.toast("info", "The waiting scene is called off")
            return
        with self.edit_lock:
            mark, own_step = self._fade_mark
            if mark == self.store.top and self.engine.fades():       # the fade is the last thing that was done
                self.cancel_fades()
                if not own_step:                                     # and has changed nothing in the song yet
                    self.toast("info", "Stopped the fade")
                    return
            label = None
            for _ in range(max(1, steps)):
                done = self.store.undo()
                label = label or done
                if done is None:
                    break
            self._mend_voices()
        if not quiet:
            self.toast("info", f"Undid: {label}" if label else "Nothing to undo")

    def redo(self, quiet: bool = False) -> None:
        with self.edit_lock:
            label = self.store.redo()
            self._mend_voices()
        if not quiet:
            self.toast("info", f"Redid: {label}" if label else "Nothing to redo")

    def start_export(self, fmt: str) -> None:
        def work():
            try:
                self.toast("info", "Bouncing…")
                files = exporter.export_session(self.store.get(), fmt)
                self._exported = files
                self._send_files()
                self.toast("success", f"Exported {len(files)} file{'s' if len(files) != 1 else ''} to {config.EXPORTS_DIR}")
            except Exception as e:
                log.exception("export failed")
                self.toast("error", f"Export failed: {e}")
        self.pool.submit(work)

    def set_setting(self, key: str, value: Any) -> None:
        if key == "latency_ms":
            try:
                self._set_latency(max(0.0, min(500.0, float(value))))      # set by hand is as good as measured
            except (TypeError, ValueError):
                return
        elif key == "calibrated":                                    # "not now": do not ask again for these devices
            settings.set("calibrated_for", self._audio_path())
        elif key == "low_delay":
            settings.set("low_delay", bool(value))
            self.engine.set_low_delay(bool(value))
        elif key == "metronome":
            self.engine.metronome = bool(value)
        elif key == "master_gain":
            try:
                g = max(0.0, min(1.5, float(value)))
            except (TypeError, ValueError):
                return
            settings.set("master_gain", g)
            self.engine.set_master_gain(g)
        elif key == "launch_bars":
            if value not in (1, 2, 4, 8):
                return
            settings.set("launch_bars", int(value))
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

    def set_api_key(self, key: str) -> None:
        """Keep, replace or ('') forget the model key typed into the settings panel."""
        key = "".join(str(key or "").split())
        ok, message = True, "The key is gone from this computer"
        if key:
            service = config.key_provider(key)
            if not service:
                ok, message = False, "That does not look like a key. OpenRouter keys start with sk-or-, Google AI Studio keys with AIza."
            else:
                ok, message = check_key(service, key)
        if ok:
            config.save_key(key)
            self.agent.reset()
            self.broadcast({"type": "config", "config": self.config()})
        self.broadcast({"type": "key_result", "ok": ok, "message": message})

    def session(self, action: str, name: str | None = None) -> None:
        if action in ("new", "load"):
            self.scene_launched()
            self.cancel_fades()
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
                self._mend_voices()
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
        if action == "record":
            self.record_performance(not self.performing)
            return {"ok": True, "recording": self.performing}
        if action == "metronome":
            self.set_setting("metronome", not self.engine.metronome)
            return {"ok": True}
        if action == "undo":
            self.undo()
            return {"ok": True}
        if action == "redo":
            self.redo()
            return {"ok": True}
        return {"ok": False, "error": f"unknown action '{action}'"}
