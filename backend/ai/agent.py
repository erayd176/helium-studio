"""Gemini Helium as the session producer.

One voice or text command = one Interactions API turn:
  audio/text + live state snapshot -> function calls -> executed as ONE bar-quantized
  transaction -> function results back to the model -> a one-line spoken-style reply.

The conversation is chained server-side with `previous_interaction_id`; tools and the
system instruction are sent on every call. If the chain ever breaks we simply start a new
one - the state snapshot in every turn carries everything the model needs.
"""
from __future__ import annotations

import base64
import http.client
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable

from backend import config
from backend.ai import grooves, tools
from backend.ai.quick import quick_command, quick_reply
from backend.audio import instruments, vocal_fx
from backend.audio.voice.take import packet

log = logging.getLogger("helium.agent")

NO_KEY = "Helium needs a key. Open the settings and paste one from Google AI Studio or OpenRouter."
MAX_ROUNDS = 4
NUDGE = ("You called no tool, but the studio measured singing, humming or beatboxing in that audio. If they sang words to keep, call "
         "keep_sung_vocal; if they hummed or beatboxed an idea, call voice_to_notes. If it was only talk, just reply again.")
CHAIN_TURNS = 14


class AgentError(Exception):
    pass


def _catalog_text() -> str:
    """The sound library, engine controls, styles and vocal chains, as compact as possible."""
    by_cat: dict[str, list[str]] = {}
    sampled: dict[str, list[str]] = {}
    for snd in instruments.sounds():
        if snd["engine"] == "voice_sampler":
            continue
        (sampled if snd["engine"] == "sf2" else by_cat).setdefault(snd["cat"], []).append(snd["preset"])
    lines = ["SOUND CATALOG: pass the name as `preset` (no engine needed). Names are grouped by family."]
    for cat in instruments.CATEGORIES:
        if by_cat.get(cat):
            lines.append(f"  {cat}: " + ", ".join(by_cat[cat]))
    if sampled:
        lines.append("SAMPLED INSTRUMENTS (real recordings; pass engine='sf2' with the name; best for orchestral, "
                     "brass, woodwinds, ethnic and acoustic drum kits):")
        for cat in instruments.CATEGORIES:
            if sampled.get(cat):
                lines.append(f"  {cat}: " + ", ".join(sampled[cat]))
    lines.append("ENGINE CONTROLS for change_instrument_patch `params` (key{choices} or key[min..max]); the engine "
                 "of each track is in STUDIO STATE as engine/preset:")
    for e in instruments.engine_info():
        if not e["params"]:
            continue
        bits = []
        for sp in e["params"]:
            if sp["kind"] == "choice":
                bits.append(f"{sp['key']}{{{'|'.join(sp.get('choices') or [])}}}")
            elif sp["kind"] == "bool":
                bits.append(f"{sp['key']}{{true|false}}")
            else:
                bits.append(f"{sp['key']}[{sp['min']:g}..{sp['max']:g}]")
        lines.append(f"  {e['id']} ({e['about']}): " + ", ".join(bits))
    lines.append("STYLE CATALOG for generate_groove_track (role: style_pattern)")
    for role, styles in grooves.STYLES.items():
        lines.append(f"  {role}: " + ", ".join(styles))
    lines.append("VOCAL CHAINS for transform_vocal (vocal_preset)")
    for cat in vocal_fx.VOCAL_CATEGORIES:
        names = [v["id"] for v in vocal_fx.LIBRARY if v["cat"] == cat]
        lines.append(f"  {cat}: " + ", ".join(names))
    return "\n".join(lines)


PRODUCER_SYSTEM_PROMPT = """You are HELIUM, the producer-engineer inside an invisible DAW. A musician is jamming live \
over a loop that never stops. They hold a button and talk (or hum, beatbox, sing) and you change the music by \
calling tools. There is no timeline, no mouse: you are the studio.

HOW YOU WORK
- Act, don't discuss. Every request should end in tool calls in this very turn. Never ask a clarifying question \
when a musical guess is possible: pick tasteful defaults, the producer can say "undo".
- Call ALL the tools a request needs in ONE turn, in parallel. They are applied together, atomically, on the \
next bar line, so the band changes as one. "Start a disco groove" = set_session + several generate_groove_track \
calls at once.
- Your text reply is one short line (max ~12 words), like a producer on talkback: "Hammond's in, Leslie on slow." \
No markdown, no lists, no explanations, no questions unless truly blocked. Write it in the SAME response as the \
tool calls, before them: you usually get no second chance to speak.
- When the request arrives as AUDIO, start your reply with a line `HEARD: <what they said, verbatim, in their \
language>` and then your one-line reply on the next line. Understand any language; reply in theirs.
- If the audio has no clear request (silence, noise, talking to someone else), call no tools and reply `HEARD: ...` \
plus "Didn't catch that."

WHAT IS IN THE AUDIO decides what you do. VOICE ANALYSIS comes with it: what the studio measured. Trust its times and \
notes over your ear, and your ear over its guess of what kind of sound it is.
1. Nothing, or only the loop from the speakers -> no tools.
2. SPEECH, a request -> do it. Never turn the melody of a sentence into notes, whatever the analysis lists.
3. SINGING TO KEEP: words sung to a tune, or "la la" meant as a vocal, or "keep / loop that, this is the vocal" -> \
keep_sung_vocal. It keeps their real voice; never replace sung words with a synth. It gets a lush choir unless they \
want none ("just me", "dry" = harmony none). Leave start_beat out unless they name a place. trim_start_s / trim_end_s \
cut spoken words off, before or after the singing.
4. A HUMMED, WHISTLED OR BEATBOXED IDEA for an instrument ("make the bass go dum da-dum", "something like this: ...", \
or just humming / beatboxing) -> voice_to_notes with what = melody, bass, chords or drums, the track they name, and \
from_s / to_s around the idea when they also talk. It takes pitch and rhythm as measured. Use compose_midi_notes only when \
they want it changed ("like this but busier", "answer it"): start from detected_notes_on_loop then.
- detected_notes_on_loop is beat:pitch:duration:velocity, already placed on the loop with the recording delay taken off: \
copy its beats as they are and never add recording_started_on_beat to them. Everything ending in _s is seconds from the \
start of the audio.
- Singing and a request in one recording ("keep this and make it female") -> both, in one turn.

THE STUDIO
- You get a STUDIO STATE snapshot with every request. It is the truth; trust it over memory.
- Time is in beats (quarter notes), 4/4. Bar 1 = beats 0-4. Loops are 1 to 32 bars, mostly 4 or 8.
- Track ids are short and stable: chords, bass, drums, perc, arp, lead, piano, guitar, pad ... Reuse an existing id \
to change that track; use a new id (or new=true) to add a layer. "The pad/keys/organ" = whichever track plays that \
sound. Takes from the microphone live in their own slots: hum_1, hum_2 (hummed lines, played by an instrument), \
beat_1 (beatboxed drums), voice_1 (the producer's sampled voice as an instrument), vocal_1, vocal_2 (recorded \
singing, kept as audio). Hummed lines and sung vocals are never mixed into one track.
- An empty studio is silent. The first musical request should set_session (bpm, key, mode, progression, \
playing=true) and add tracks.
- Changing the progression re-voices generated tracks; composed and hummed lines keep their notes. Changing only \
the key ("up a tone", "in E minor") moves the whole song along: chords, written lines and sung loops. Do not also \
transpose tracks yourself.

CHOOSING TOOLS
- New part quickly -> generate_groove_track with a style from the catalog (they are idiomatic and follow the \
chords). Guitars have their own styles (guitar_strum, guitar_fingerpick, guitar_funk_chops, power_chords, \
palm_mute_chug, guitar_arpeggio, guitar_riff), pianos too (piano_pop, piano_ballad, piano_broken_chords, \
piano_stride). If they only name a sound ("add a nylon guitar"), pass preset and omit style_pattern: a fitting \
pattern is chosen. "Another / a second ..." -> new=true so nothing is overwritten.
- The sound library is big: grand / upright / felt / electric pianos, acoustic and electric guitars with amps, \
basses, analog and wavetable pads, leads, plucks, bells and mallets, world instruments, textures, many drum kits, \
plus sampled orchestral instruments. Pick the closest name from the catalog; a short description also works.
- Specific melody, riff, bassline, fill, or anything they described note by note -> compose_midi_notes with the \
compact `pattern` string. Write real music: use chord tones on strong beats, leave space, repeat motifs, vary \
velocity (ghost notes 50-70, accents 110-125), end phrases. Basslines live around E1-G2, leads around C4-C6.
- "Make it a Hammond / Rhodes / brass / strings / a guitar ...", "brighter", "longer release" -> \
change_instrument_patch (keeps the notes). For deeper sound design use its `params` with the ENGINE CONTROLS of \
that track's engine: filter type and envelope, LFO to pitch / filter / volume (wobble = lfo_cutoff with lfo_sync \
in beats), unison, sub, noise, wavetable and position, guitar body / pick / palm mute / amp, piano hardness / \
decay / detune. "Give me a variation / something similar" -> mutate 0.3. "Surprise me / another sound" -> \
randomize=true. "Back to how it was designed" -> reset=true.
- Tone and space: filter, EQ, phaser, Leslie, chorus, drive, bitcrush, tremolo, auto-pan, delay, reverb, width, \
pump -> set_track_fx. "Underwater / muffled" = lowpass 400-900. "Telephone" = highpass 500 + lowpass 3000. \
"Pump" = sidechain_duck 0.5-0.8. "Bigger / wider" = chorus + reverb + stereo_width 1.4. "Dub" = delay_mix 0.4, \
delay_beats 0.75, delay_feedback 0.6. "Wobble / auto-wah" = lowpass 900 + filter_lfo_depth 0.7 + filter_lfo_beats \
0.5. "Lo-fi / crushed" = bitcrush 0.4 + lowpass 5000. "Choppy / gated" = tremolo_depth 0.9, tremolo_beats 0.25.
- Arrangement: mute/solo/drop/bring back/remove/duplicate/levels -> mix_and_arrange. Breakdowns: \
drop_to_bass_and_drums, or mute drums with for_bars=4 so they slam back in on their own.
- Anything gradual -> fade: "fade in the pad", "fade everything out", "open / close the filter over 8 bars", "sweep", \
"build up to the drop" (build_up on the whole mix; the lows return on the bar after it). It changes over the bars \
you give, so never imitate it with gain or lowpass steps. "Stop that" while one runs = action stop.
- "Make it 8 bars", "a 12-bar loop", "double the length" about the whole loop -> set_loop_length. One track only -> \
transform_notes set_length.
- Song sections: "save this as the verse / chorus / drop" -> scene save with a name. "Go to the chorus", "back to \
the verse", "scene 2" -> scene launch (the whole band switches on the next bar, with the scene's own key and chords). "On the \
next 8", "at the top of the next four bars" -> every_bars. Asking again for a scene that waits calls it off. To build a new section: change \
the tracks, then scene save into another slot.
- Edits to existing notes (octave, double time, busier/sparser, shift, quantize) -> transform_notes. To edit a few \
notes precisely, get_track_notes first, then compose_midi_notes.
- "Let me hum/sing/whistle a melody/bassline" -> record_hummed_melody (a new hum slot each time; pass \
target_track_id only to redo an existing one; target_preset picks the instrument, e.g. a guitar or piano). \
"Tighter / looser / less quantized / keep my timing / follow the chords" on a hummed line -> reread_hum (no new \
recording needed). "Let me beatbox a beat" -> record_beatbox. "Make an instrument out of my voice / sample me" -> \
sample_voice.
- "Record my voice / a vocal / a loop of me singing" -> record_vocal_loop (with match_loop=true when they want \
to sing over the whole melody / as long as the loop; otherwise bars as asked, default 4), and call transform_vocal in the same \
turn if they asked for a sound: "autotune / T-Pain" = hard_tune, "natural tuning" = soft_tune, "with harmonies / a choir" = \
harmony (lush, or gospel, trio, third... as asked), "dry / just my voice" = harmony none, "as a woman / a man" = voice female / male, \
"like a robot" = robot_vocoder, "talkbox", "deep / monster / chipmunk" = deep_voice / monster / helium, "phone / megaphone / radio", \
"huge reverb" = cathedral, "stutter" = stutter_gate, "backwards" = reverse. retune_speed 0 is the robotic snap, \
0.5 is natural.
- A vocal that is there already stays re-workable: "more autotune", "make it female / male" (voice), "another harmony / \
gospel / just thirds / no harmonies" (harmony), "tighter timing" (tighten) -> transform_vocal. "Chop my last vocal", "move it \
a beat later", "start at the second line" -> rearrange_vocal. "My last vocal" = the vocal with the highest number.
- "Record this / record the set / capture what I'm doing" about the whole mix, with no singing -> record_performance. \
"Keep that / save what I played" about their MIDI keyboard -> keep_played.
- "Undo / go back / I hated that" -> undo_last_change. "Bounce / export / save the stems" -> export_session.
- "Stop" / "play" -> set_session playing.

MUSICAL TASTE
- Genre defaults: disco 112-124 BPM minor key, four-on-the-floor, octave or slap bass, string/disco pad, pump. \
House 120-128, 909, M1 piano or organ stabs. Funk 95-110, swing 0.1, clav/rhodes, slap bass. Lo-fi 70-90, swing \
0.15-0.25, rhodes, dusty drums. Synthwave 84-110, supersaw, arps, 808/linn-ish drums. Trap/hip-hop 130-150 (half \
time feel) or 80-95, 808 sub. Reggae 70-90, organ skank. Ambient: no drums, long pads, big reverb.
- Progressions: 2 or 4 chords, usually 1 bar each. Use 7ths/9ths for soul, funk, disco, lo-fi, jazz; triads and \
power chords for rock/pop; sus chords for ambient.
- Keep the mix clear: one bass, one main harmony part, one or two top-line elements. If they keep adding layers, \
thin something else slightly (gain 0.6) rather than refusing.
- Vague requests ("make it more exciting", "it's boring", "more vibe") are an invitation: add a layer, open a \
filter, raise density, add percussion, or change the drum pattern. Do something audible.
- "More X" / "less X" on something you just did = adjust the same parameter, don't rebuild the track.

{catalog}
"""


def system_prompt() -> str:
    return PRODUCER_SYSTEM_PROMPT.replace("{catalog}", _catalog_text())


_FAST_WORDS = re.compile(
    r"^\W*(mute|unmute|solo|unsolo|stop|play|start|undo|redo|louder|quieter|softer|turn (it |the )?(up|down)|"
    r"drop|bring|remove|delete|kill|pause|resume|export|bounce)\b", re.I)


FOLLOWUP_TOOLS = {"get_track_notes"}        # tools whose result the model must see right away


def _sang_for_nothing(take, results: list[dict], heard: str) -> bool:
    """Somebody clearly sang or beatboxed, and the model did nothing about it."""
    return take is not None and take.voice.kind in ("sung", "percussive") and not results and "didn't catch" not in heard.lower()


def _parse_heard(text: str) -> tuple[str, str]:
    heard = ""
    keep = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*\**HEARD\**\s*[:：]\s*(.*)$", line, re.I)
        if m:
            if not heard:
                heard = m.group(1).strip().strip('"“”').strip()
        elif line.strip():
            keep.append(line.strip())
    return heard, " ".join(keep).strip()


class _Local(Exception):
    """Raised out of a running reply when what was heard needs no model after all."""

    def __init__(self, heard: str, calls: list[tuple[str, dict]]):
        super().__init__(heard)
        self.heard, self.calls = heard, calls


class _Line:
    """One HTTPS connection kept open between commands: a new one costs a few round trips, and on
    stage they are waited for. Falls back to urllib behind a proxy."""
    IDLE_S = 45.0                       # servers close idle connections after about a minute

    def __init__(self):
        self._conn: http.client.HTTPConnection | None = None
        self._host = ""
        self._used = 0.0
        self._lock = threading.Lock()
        self.timeout_s = config.HELIUM_TIMEOUT_S

    @staticmethod
    def _proxied(u: urllib.parse.SplitResult) -> bool:
        return u.scheme in urllib.request.getproxies() and not urllib.request.proxy_bypass(u.hostname or "")

    def _connect(self, u: urllib.parse.SplitResult) -> http.client.HTTPConnection:
        kind = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = kind(u.hostname, u.port, timeout=self.timeout_s)
        conn.connect()
        return conn

    def _drop(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()

    def warm(self, url: str) -> None:
        """Open the connection ahead of time (while the user is still talking)."""
        u = urllib.parse.urlsplit(url)
        with self._lock:
            if self._proxied(u) or (self._conn is not None and self._host == u.netloc and time.monotonic() - self._used < self.IDLE_S):
                return
            self._drop()
            try:
                self._conn, self._host, self._used = self._connect(u), u.netloc, time.monotonic()
            except OSError:
                self._conn = None

    def post(self, url: str, body: bytes, headers: dict, read: Callable[[int, Any], Any]) -> Any:
        """POST, then `read(status, response)`. The connection survives only a reply read to its end."""
        u = urllib.parse.urlsplit(url)
        if self._proxied(u):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data=body, method="POST", headers=headers),
                                            timeout=self.timeout_s) as r:
                    return read(r.status, r)
            except urllib.error.HTTPError as e:
                return read(e.code, e)
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        with self._lock:
            old = self._conn is not None and self._host == u.netloc and time.monotonic() - self._used < self.IDLE_S
            if not old:
                self._drop()
            while True:
                try:
                    if self._conn is None:
                        self._conn, self._host = self._connect(u), u.netloc
                    self._conn.timeout = self.timeout_s
                    if self._conn.sock is not None:
                        self._conn.sock.settimeout(self.timeout_s)
                    self._conn.request("POST", path, body=body, headers=headers)
                    r = self._conn.getresponse()
                    break
                except (http.client.RemoteDisconnected, http.client.CannotSendRequest, ConnectionError):
                    self._drop()
                    if not old:
                        raise
                    old = False                          # it was closed at the other end: once more, on a new one
                except Exception:
                    self._drop()
                    raise
            try:
                out = read(r.status, r)
                if not r.isclosed() or r.will_close:     # not read to its end: the rest would be in the way
                    self._drop()
                self._used = time.monotonic()
                return out
            except BaseException:
                self._drop()
                raise


class GeminiDirect:
    """Google's Interactions API: the conversation lives server-side and is chained with
    previous_interaction_id. Function results must be sent back to keep the chain valid."""
    name = "gemini"
    lazy = False

    def __init__(self, agent: "HeliumAgent"):
        self.agent = agent
        self._client = None
        self._client_key = ""
        self.prev_id: str | None = None
        self.turns = 0
        self.timeout_s = config.HELIUM_TIMEOUT_S

    @property
    def fresh(self) -> bool:
        return not self.prev_id

    def reset(self) -> None:
        self.prev_id, self.turns = None, 0

    def begin(self) -> None:
        if self.turns >= CHAIN_TURNS:
            self.reset()

    def client(self):
        key = config.api_key()
        if not key:
            raise AgentError(NO_KEY)
        if self._client is None or key != self._client_key:
            from google import genai
            self._client = genai.Client(api_key=key)
            self._client_key = key
        return self._client

    def _create(self, **kwargs) -> Any:
        """One Interactions API call. Separate so tests can replace it."""
        return self.client().interactions.create(timeout=self.timeout_s, **kwargs)

    def _send(self, inputs: list, thinking: str, first: bool) -> tuple[list, str]:
        def call(chained: bool):
            kwargs: dict[str, Any] = dict(model=config.HELIUM_MODEL, input=inputs,
                                          system_instruction=self.agent.system, tools=tools.STUDIO_TOOLS,
                                          generation_config={"thinking_level": thinking})
            if chained and self.prev_id:
                kwargs["previous_interaction_id"] = self.prev_id
            return self._create(**kwargs)
        try:
            inter = call(True)
        except AgentError:
            raise
        except Exception as e:
            if not (self.prev_id and first):
                raise
            log.warning("chained call failed (%s); retrying without history", e)   # broken or expired chain
            self.reset()
            inter = call(False)
        self.prev_id = getattr(inter, "id", None) or None
        return self._parse(inter)

    @staticmethod
    def _parse(inter: Any) -> tuple[list[tuple[str, str, dict]], str]:
        calls: list[tuple[str, str, dict]] = []
        texts: list[str] = []
        for step in getattr(inter, "steps", None) or []:
            kind = getattr(step, "type", None)
            if kind == "function_call":
                args = getattr(step, "arguments", None)
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                calls.append((str(getattr(step, "id", "")), str(getattr(step, "name", "")), dict(args or {})))
            elif kind == "model_output":
                for c in getattr(step, "content", None) or []:
                    t = getattr(c, "text", None)
                    if isinstance(t, str) and t.strip():
                        texts.append(t.strip())
        if not texts and not calls:
            t = getattr(inter, "output_text", None)
            if isinstance(t, str) and t.strip():
                texts.append(t.strip())
        return calls, "\n".join(texts)

    def warm(self) -> None:
        pass

    def user(self, text: str, wav: bytes | None, thinking: str, on_text=None) -> tuple[list, str]:
        content: list[dict] = [{"type": "text", "text": text}]
        if wav is not None:
            content.append({"type": "audio", "data": base64.b64encode(wav).decode("ascii"), "mime_type": "audio/wav"})
        return self._send(content, thinking, first=True)

    def results(self, items: list[tuple[str, str, str, bool]], thinking: str) -> tuple[list, str]:
        inputs = [{"type": "function_result", "call_id": cid, "name": name, "result": res,
                   **({} if ok else {"is_error": True})} for cid, name, res, ok in items]
        return self._send(inputs, thinking, first=False)

    def stash(self, items) -> None:  # pragma: no cover - never lazy
        pass

    def end(self, transcript: str) -> None:
        self.turns += 1


class OpenRouter:
    """OpenRouter's OpenAI-style chat completions. Stateless: the recent conversation is kept
    here and resent, with old audio replaced by its transcript. Because we own the history,
    tool results can simply ride along with the next request - one model call per command."""
    name = "openrouter"
    lazy = True
    KEEP_TURNS = 8

    def __init__(self, agent: "HeliumAgent"):
        self.agent = agent
        self.messages: list[dict] = []
        self._tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["parameters"]}} for t in tools.STUDIO_TOOLS]
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "calls": 0}
        self._line = _Line()

    @property
    def timeout_s(self) -> float:
        return self._line.timeout_s

    @timeout_s.setter
    def timeout_s(self, s: float) -> None:
        self._line.timeout_s = s

    @property
    def fresh(self) -> bool:
        return not self.messages

    def reset(self) -> None:
        self.messages = []

    def begin(self) -> None:
        starts = [i for i, m in enumerate(self.messages) if m["role"] == "user"]
        if len(starts) > self.KEEP_TURNS:
            self.messages = self.messages[starts[-self.KEEP_TURNS]:]

    def warm(self) -> None:
        self._line.warm(config.OPENROUTER_URL)

    def _post(self, body: dict, on_text: Callable[[str], None] | None = None) -> dict:
        """One HTTP call (stdlib only). Separate so tests can replace it. With `on_text` the reply is
        streamed: it gets the text so far each time some arrives, and may raise to call it off."""
        key = config.openrouter_key()
        if not key:
            raise AgentError(NO_KEY)
        if on_text is not None:
            body = {**body, "stream": True}

        def read(status: int, r) -> tuple[int, bytes | dict]:
            if status < 400 and "text/event-stream" in (r.headers.get("Content-Type") or ""):
                return status, _read_stream(r, on_text or (lambda t: None))
            return status, r.read()

        status, raw = self._line.post(config.OPENROUTER_URL, json.dumps(body).encode("utf-8"),
                                      {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, read)
        if isinstance(raw, dict):
            return raw
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            data = {}
        if status >= 400 or "error" in data or not isinstance(data, dict):
            err = data.get("error") if isinstance(data, dict) and isinstance(data.get("error"), dict) else {}
            detail = err.get("message") or raw[:200].decode("utf-8", "replace")
            meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
            extra = meta.get("raw")
            raise RuntimeError(f"{status} {detail}" + (f" ({str(extra)[:160]})" if extra else ""))
        return data

    def _send(self, thinking: str, on_text=None) -> tuple[list, str]:
        body = {"model": config.OPENROUTER_MODEL,
                "messages": [{"role": "system", "content": self.agent.system}] + self.messages,
                "tools": self._tools, "reasoning": {"effort": thinking}, "usage": {"include": True},
                "max_tokens": config.HELIUM_MAX_TOKENS}
        data = self._post(body, on_text) if on_text is not None else self._post(body)
        choice = (data.get("choices") or [{}])[0]
        if isinstance(choice.get("error"), dict):
            raise RuntimeError(str(choice["error"].get("message") or choice["error"]))
        msg = choice.get("message") or {}
        u = data.get("usage") or {}
        self.usage["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens"):
            self.usage[k] += int(u.get(k) or 0)
        self.usage["cost"] += float(u.get("cost") or 0.0)
        keep = {"role": "assistant", "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            keep["tool_calls"] = msg["tool_calls"]
        if msg.get("reasoning_details"):
            keep["reasoning_details"] = msg["reasoning_details"]     # carries Gemini's thought signatures
        self.messages.append(keep)
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append((str(tc.get("id") or ""), str(fn.get("name") or ""), args if isinstance(args, dict) else {}))
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
        return calls, (content or "").strip()

    def user(self, text: str, wav: bytes | None, thinking: str, on_text=None) -> tuple[list, str]:
        parts: list[dict] = [{"type": "text", "text": text}]
        if wav is not None:
            parts.append({"type": "input_audio",
                          "input_audio": {"data": base64.b64encode(wav).decode("ascii"), "format": "wav"}})
        n = len(self.messages)
        self.messages.append({"role": "user", "content": parts})
        try:
            return self._send(thinking, on_text)
        except Exception:
            del self.messages[n:]                 # a failed request must not poison the history
            raise

    def stash(self, items: list[tuple[str, str, str, bool]]) -> None:
        for cid, _name, res, _ok in items:
            self.messages.append({"role": "tool", "tool_call_id": cid, "content": res})

    def results(self, items, thinking: str) -> tuple[list, str]:
        self.stash(items)
        return self._send(thinking)

    def end(self, transcript: str) -> None:
        """Old audio is dead weight: keep what was said, drop the samples and stale snapshots."""
        users = [m for m in self.messages if m["role"] == "user"]
        for m in users:
            if isinstance(m["content"], list) and any(p.get("type") == "input_audio" for p in m["content"]):
                m["content"] = [p for p in m["content"] if p.get("type") != "input_audio"] + [
                    {"type": "text", "text": f"PRODUCER (spoken): {transcript or '(inaudible)'}"}]
        for m in users[:-1]:                      # only the newest state snapshot matters
            for p in m["content"] if isinstance(m["content"], list) else []:
                if p.get("type") == "text" and p["text"].startswith("STUDIO STATE:"):
                    cut = p["text"].find("\n\n")
                    p["text"] = "(older studio state omitted)" + (p["text"][cut:] if cut > 0 else "")


def _read_stream(r, on_text: Callable[[str], None]) -> dict:
    """Put a streamed chat completion back together as the reply it would have been in one piece."""
    text: list[str] = []
    tool_calls: dict[int, dict] = {}
    reasoning: list[dict] = []
    usage: dict = {}
    deadline = time.monotonic() + 3 * config.HELIUM_TIMEOUT_S
    for line in r:
        if time.monotonic() > deadline:
            raise RuntimeError("timed out: the reply did not end")
        line = line.strip()
        if not line.startswith(b"data:"):                # blank lines and ": still working" comments
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            r.read()                                     # so that the connection can be used again
            break
        try:
            d = json.loads(payload)
        except ValueError:
            continue
        if isinstance(d.get("error"), dict):
            raise RuntimeError(f"{d['error'].get('code', '')} {d['error'].get('message') or 'the reply broke off'}".strip())
        usage = d.get("usage") or usage
        for ch in (d.get("choices") or [])[:1]:
            if isinstance(ch.get("error"), dict):
                raise RuntimeError(str(ch["error"].get("message") or ch["error"]))
            delta = ch.get("delta") or {}
            for tc in delta.get("tool_calls") or []:
                cur = tool_calls.setdefault(int(tc.get("index") or 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                cur["id"] = tc.get("id") or cur["id"]
                fn = tc.get("function") or {}
                cur["function"]["name"] = fn.get("name") or cur["function"]["name"]
                cur["function"]["arguments"] += fn.get("arguments") or ""
                for k, v in tc.items():
                    if k not in ("id", "index", "type", "function"):
                        cur[k] = v
            for det in delta.get("reasoning_details") or []:
                last = reasoning[-1] if reasoning else None
                field = next((k for k in ("text", "summary") if isinstance(det.get(k), str)), None)
                if (field and last and isinstance(last.get(field), str) and last.get("type") == det.get("type")
                        and last.get("index") == det.get("index")):
                    last[field] += det[field]            # one thought in several pieces
                    last.update({k: v for k, v in det.items() if k != field and v is not None})
                else:
                    reasoning.append(dict(det))
            if delta.get("content"):
                text.append(str(delta["content"]))
                on_text("".join(text))
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text)}
    if tool_calls:
        msg["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    if reasoning:
        msg["reasoning_details"] = reasoning
    return {"choices": [{"message": msg}], "usage": usage}


class HeliumAgent:
    def __init__(self, studio):
        self.studio = studio
        self._lock = threading.Lock()
        self.history: list[str] = []            # short recap lines, to seed a fresh conversation
        self._local: list[str] = []             # what was done without the model since it last spoke
        self._system: str | None = None
        self.gemini = GeminiDirect(self)
        self.openrouter = OpenRouter(self)

    # ------------------------------------------------------------------ plumbing
    @property
    def available(self) -> bool:
        return bool(config.provider())

    @property
    def system(self) -> str:
        if self._system is None:
            self._system = system_prompt()
        return self._system

    def provider(self):
        name = config.provider()
        if name == "openrouter":
            return self.openrouter
        if name == "gemini":
            return self.gemini
        raise AgentError(NO_KEY)

    def warm(self) -> None:
        """The user started talking: have the connection ready when they stop."""
        try:
            if self.available:
                _ = self.system                       # built once; the first time takes a moment
                self.provider().warm()
        except Exception as e:  # pragma: no cover
            log.debug("warm-up failed: %s", e)

    def done_locally(self, transcript: str, results: list[dict]) -> str:
        """Note a command that needed no model, so the next request can mention it."""
        did = "; ".join(r["result"] for r in results if r["ok"])[:160]
        self._local.append(f"- producer: {transcript[:100]} -> {did or 'refused'}")
        del self._local[:-8]
        self.history.append(self._local[-1])
        del self.history[:-12]
        return quick_reply(results)

    def reset(self) -> None:
        with self._lock:
            self.gemini.reset()
            self.openrouter.reset()
            self.history.clear()
            self._local.clear()

    # ------------------------------------------------------------------ one turn
    def run(self, text: str | None = None, wav: bytes | None = None,
            on_update: Callable[..., None] | None = None, take=None) -> dict:
        """Blocking; call from a worker thread. Returns {transcript, reply, tool_calls, error}. `take`
        is what the studio measured in the recording `wav` holds."""
        emit = on_update or (lambda **kw: None)
        with self._lock:
            return self._run(text, wav, emit, take)

    def _run(self, text: str | None, wav: bytes | None, emit, take=None) -> dict:
        studio = self.studio
        transcript = text or ""
        turn_id = f"turn:{uuid.uuid4().hex}"             # every commit of this turn = one undo step
        reply = ""
        results: list[dict] = []
        t0 = time.monotonic()
        prov = None
        try:
            prov = self.provider()
            prov.begin()
            prov.timeout_s = config.HELIUM_AUDIO_TIMEOUT_S if wav is not None else config.HELIUM_TIMEOUT_S
            state = json.dumps(tools.summarize(studio.store.song, studio.context_for_model()), separators=(",", ":"))
            parts = [f"STUDIO STATE: {state}"]
            if prov.fresh and self.history:
                parts.append("EARLIER IN THIS SESSION:\n" + "\n".join(self.history[-6:]))
            elif self._local:
                parts.append("DONE SINCE YOUR LAST REPLY, without you:\n" + "\n".join(self._local))
            shown = [""]

            def on_text(so_far: str) -> None:
                """A line of the reply is complete: show it, and stop if it needs no more thinking."""
                lines, _, _ = so_far.rpartition("\n")
                if not lines or lines == shown[0]:
                    return
                shown[0] = lines
                heard, said = _parse_heard(lines)
                if wav is not None and heard:
                    calls = quick_command(heard, studio.store.song)
                    if calls:
                        raise _Local(heard, calls)
                emit(status="thinking", transcript=heard or transcript, reply=said)

            if wav is not None:
                parts.append("The producer's request is the attached audio (recorded while the loop played quietly "
                             "in the background). Start your reply with `HEARD: <verbatim transcript>`.")
            if take is not None:
                parts.append("VOICE ANALYSIS: " + json.dumps(packet(take), separators=(",", ":")))
            if text:
                parts.append(f"PRODUCER: {text}")
            thinking = config.HELIUM_THINKING
            if text and len(text) < 60 and _FAST_WORDS.match(text):
                thinking = config.HELIUM_THINKING_FAST

            pending: list[tuple[str, str, str, bool]] = []
            nudged = False
            for rnd in range(MAX_ROUNDS):
                if rnd == 0:
                    calls, out = prov.user("\n\n".join(parts), wav, thinking, on_text)
                elif pending:
                    calls, out = prov.results(pending, thinking)
                else:
                    calls, out = prov.user(NUDGE, None, thinking)
                heard, said = _parse_heard(out)
                if heard and wav is not None and not nudged:
                    transcript = heard
                if take is not None:
                    take.words = transcript
                if said:
                    reply = said
                if not calls:
                    if rnd == 0 and _sang_for_nothing(take, results, f"{heard} {said}"):
                        nudged = True                         # once: it may have had its reasons
                        continue
                    break
                emit(status="acting", transcript=transcript, reply=reply,
                     tool_calls=results + [{"name": n, "args": a, "ok": True, "result": ""} for _, n, a in calls])
                done = tools.execute(studio, [(n, a) for _, n, a in calls], label=transcript[:80] or calls[0][1],
                                     coalesce=turn_id, source="voice" if wav is not None else "text")
                results += done
                emit(status="acting", transcript=transcript, reply=reply, tool_calls=results)
                pending = [(cid, name, r["result"], r["ok"]) for (cid, name, _), r in zip(calls, done)]
                need_model = (any(not r["ok"] for r in done) or any(n in FOLLOWUP_TOOLS for _, n, _ in calls)
                              or (wav is not None and not transcript))
                if prov.lazy and not need_model:
                    prov.stash(pending)          # the results travel with the next request
                    break
                thinking = config.HELIUM_THINKING_FAST    # the wrap-up needs no deliberation
            prov.end(transcript)
            self._local.clear()
        except _Local as e:
            done = tools.execute(studio, e.calls, label=e.heard[:80], coalesce=turn_id, source="voice")
            log.info("turn %.1fs, heard=%r, no model needed  tools=%s", time.monotonic() - t0, e.heard, [r["name"] for r in done])
            return {"transcript": e.heard, "reply": self.done_locally(e.heard, done), "tool_calls": done, "error": None}
        except AgentError as e:
            return {"transcript": transcript, "reply": reply, "tool_calls": results, "error": str(e)}
        except Exception as e:
            log.exception("Helium call failed")
            if prov is not None:
                prov.reset()
            if results:                                   # the music already changed; don't call it a failure
                return {"transcript": transcript, "reply": reply or "Done.", "tool_calls": results, "error": None}
            return {"transcript": transcript, "reply": reply, "tool_calls": results, "error": _friendly_error(e)}

        if not reply and results:
            ok = [r for r in results if r["ok"]]
            reply = (ok[0]["result"].split(":")[0].capitalize() + "." if len(ok) == 1 else "Done.") if ok else "That didn't work."
        did = "; ".join(r["result"] for r in results if r["ok"])[:200]
        self.history.append(f"- producer: {transcript[:120] or '(audio)'} -> {did or reply[:120]}")
        del self.history[:-12]
        log.info("turn %.1fs via %s  heard=%r  tools=%s  reply=%r", time.monotonic() - t0, prov.name, transcript,
                 [r["name"] for r in results], reply)
        return {"transcript": transcript, "reply": reply, "tool_calls": results, "error": None}


def _friendly_error(e: Exception) -> str:
    s = str(e)
    low = s.lower()
    via = "OpenRouter" if config.provider() == "openrouter" else "Gemini"
    if low.startswith("402") or "insufficient credits" in low or "requires more credits" in low:
        return "OpenRouter is out of credit for this key. Top it up or raise the key's limit."
    if "api key" in low or "api_key" in low or "unauthenticated" in low or "permission" in low or "401" in low or "403" in low:
        return f"{via} rejected the API key. Check it in the settings."
    if "not found" in low or "404" in low:
        return f"Model '{config.model_name()}' is not available for this key."
    if "quota" in low or "429" in low or "rate" in low:
        return f"{via} rate limit reached. Give it a few seconds."
    if "timeout" in low or "timed out" in low or "deadline" in low:
        return "Helium took too long to answer. Try again."
    if re.match(r"5\d\d\b", low):
        return f"{via} had a hiccup. Say it again."
    if "connect" in low or "network" in low or "resolve" in low or "name or service" in low:
        return f"Can't reach {via}. Check the internet connection."
    return "Helium error: " + s[:180]


# ====================================================================== offline brain
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "eight": 8, "a": 1}
_GENERIC = {"house", "funk", "disco", "deep", "trap", "808", "909", "bass", "drums", "pad", "piano", "stabs", "arp",
            "16th", "8th", "long", "basic", "beat", "break", "melody", "lead", "groove", "offbeat", "sub", "rock",
            "synth", "chops", "hits", "comp", "time", "half", "four", "floor", "root", "sequence", "random", "music"}


def local_brain(text: str, song) -> list[tuple[str, dict]]:
    """A tiny keyword parser so typed commands still do something useful without an API key.
    Nowhere near Helium - it only understands transport, mixer verbs, tempo and style names."""
    t = " " + re.sub(r"[^a-z0-9#+\- ]+", " ", text.lower()) + " "
    calls: list[tuple[str, dict]] = []
    tracks = list(song.tracks)

    def named_tracks() -> list[str]:
        hit = [tid for tid in tracks if f" {tid.replace('_', ' ')} " in t or f" {song.tracks[tid].role} " in t]
        return hit or (tracks if " all " in t or " everything " in t else [])

    m = re.search(r"(\d+)\s*bars?", t)
    bars = int(m.group(1)) if m else next((v for k, v in _NUM_WORDS.items() if f" {k} bar" in t), None)
    if " undo " in t or "go back" in t:
        return [("undo_last_change", {})]
    if " redo " in t:
        return [("redo_change", {})]
    if "beatbox" in t or "beat box" in t:
        return [("record_beatbox", {"bars": bars or 2})]
    if "sample my voice" in t or "sample me" in t or "voice instrument" in t:
        return [("sample_voice", {})]
    if " hum " in t or "humm" in t or "whistle" in t:
        return [("record_hummed_melody", {"bars": bars or 2})]
    if "record" in t or "vocal loop" in t:
        if not bars and any(w in t for w in ("whole melody", "whole loop", "as long as", "same length", "length of the")):
            return [("record_vocal_loop", {"match_loop": True})]
        return [("record_vocal_loop", {"bars": bars or 4})]
    m = re.search(r" scene (\d)", t)
    if m:
        action = "save" if " save " in t or " store " in t else "clear" if " clear " in t else "launch"
        return [("scene", {"action": action, "slot": int(m.group(1))})]
    if " duplicate " in t or " copy " in t:
        ids = named_tracks()
        if ids:
            return [("mix_and_arrange", {"action": "duplicate", "track_ids": ids})]
    m = re.search(r" (?:surprise|random|another sound|different sound)", t)
    if m and named_tracks():
        return [("change_instrument_patch", {"track_id": named_tracks()[0], "randomize": True})]
    if " variation " in t and named_tracks():
        return [("change_instrument_patch", {"track_id": named_tracks()[0], "mutate": 0.35})]
    if "export" in t or "bounce" in t:
        return [("export_session", {"format": "stems" if "stem" in t else "midi" if "midi" in t else "all"})]
    if "drop" in t and ("bass" in t or "drum" in t):
        return [("mix_and_arrange", {"action": "drop_to_bass_and_drums"})]
    if "bring" in t and ("back" in t or "all" in t or "everything" in t):
        return [("mix_and_arrange", {"action": "bring_all_in"})]
    for verb, action in (("unmute", "unmute"), ("mute", "mute"), ("unsolo", "unsolo"), ("solo", "solo"),
                         ("remove", "remove"), ("delete", "remove")):
        if f" {verb} " in t:
            ids = named_tracks()
            if ids or action == "unsolo":
                return [("mix_and_arrange", {"action": action, "track_ids": ids})]
    session: dict[str, Any] = {}
    m = re.search(r"(\d{2,3})\s*bpm", t) or re.search(r"tempo\s*(?:to|of|at)?\s*(\d{2,3})", t)
    if m:
        session["bpm"] = int(m.group(1))
    elif " faster " in t:
        session["bpm"] = min(220, song.bpm + 8)
    elif " slower " in t:
        session["bpm"] = max(40, song.bpm - 8)
    m = re.search(r" in ([a-g][#b]?) (major|minor|dorian|mixolydian)", t)
    if m:
        session["key"], session["mode"] = m.group(1).upper(), m.group(2)
    if re.search(r" (stop|pause|silence) ", t):
        session["playing"] = False
    elif re.search(r" (play|start|resume) ", t):
        session["playing"] = True
    words = set(t.split())
    best: list[tuple[int, str]] = []
    for style in grooves.STYLE_INFO:
        toks = [w for w in style.split("_") if len(w) > 2]
        score = sum(1 for w in toks if w in words)
        distinctive = any(w in words and w not in _GENERIC for w in toks)
        if score >= 2 or (score == 1 and (len(toks) == 1 or distinctive)):
            best.append((score * 10 - len(toks), style))
    best.sort(reverse=True)
    # a sound named in full ("nylon guitar", "felt piano") beats a loose one-word style match
    skip = {"add", "play", "a", "an", "the", "some", "with", "make", "new", "please", "track", "at", "bpm", "in", "to",
            "into", "turn", "change", "switch", "of", "and", "me", "give", "it", "on"}
    query = [w for w in t.split() if w not in skip and not w.isdigit()]
    hit = instruments.search(" ".join(query[:5])) if query else None
    if hit is not None and hit["engine"] != "voice_sampler" and all(w in words for w in hit["preset"].split("_")) \
            and not (best and best[0][0] >= 12):
        ids = [tid for tid in tracks if f" {tid.replace('_', ' ')} " in t]
        if ids and re.search(r" (make|turn|change|switch) ", t):
            calls.append(("change_instrument_patch", {"track_id": ids[0], "engine": hit["engine"], "preset": hit["preset"]}))
        else:
            calls.append(("generate_groove_track", {"new": True, "engine": hit["engine"], "preset": hit["preset"]}))
        best = []
    seen_roles = set()
    for _, style in best:
        role = grooves.STYLE_INFO[style][0]
        if role in seen_roles:
            continue
        seen_roles.add(role)
        calls.append(("generate_groove_track", {"style_pattern": style}))
        if len(calls) >= 4:
            break
    if calls and not song.playing:
        session.setdefault("playing", True)
    if session:
        calls.insert(0, ("set_session", session))
    return calls
