"""Commands that need no model: "mute the bass", "eight bars, please", "scene two", "undo".

These are the ones that have to be fast on stage, and there is only one thing they can mean. The
rule is strict: every word of the phrase has to be understood and every track it names has to
exist, exactly once. Anything else returns None and goes to Helium, who can read between the lines.
"""
from __future__ import annotations

import re
from typing import Any

from backend.ai.music_theory import normalize_mode
from backend.state.models import SongState, Track

Call = tuple[str, dict]

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}

# words that say nothing: dropped wherever they stand
_FILLER = re.compile(
    r"\b(please|hey|helium|okay|ok|um|uh|er|huh|yeah|yes|well|so|now|just|actually|maybe|thanks|thank you|man|"
    r"can you|could you|would you|can we|could we|i want you to|i want to|i want|i would like to|let s|lets|let us|"
    r"for me|right now|again please)\b")

_N = r"(?P<n>\d+)"
_OVER = r"(?: (?:over|for|in|across|during) (?:the next )?(?P<n>\d+) bars?)?"
_FOR = r"(?: for (?:the next )?(?P<n>\d+) bars?)?"
_T = r"(?P<t>.+?)"
_BIT = r"(?P<bit>a (?:tiny |little )?bit |a little |slightly |a touch |much |a lot |way )?"
_ALL = r"(?:everything|everybody|everyone|all|all of it|it all|the whole mix|the mix|the song|the whole song|the track|the music|it)"

_ROLE_WORDS = {
    "drums": ("drums", "drum", "beat", "drum beat", "drum kit"), "bass": ("bass", "bassline", "bass line"),
    "chords": ("chords", "chord", "harmony"), "melody": ("melody", "lead", "lead melody"),
    "arp": ("arp", "arpeggio", "arpeggiator"), "percussion": ("percussion", "perc", "percs"),
    "vocal": ("vocal", "vocals", "voice", "singing", "my voice", "my vocals"),
}


def _numbers(t: str) -> str:
    """"twenty four" -> "24", "a couple of" -> "2"."""
    out: list[str] = []
    tens = None
    for w in t.split():
        if w in _TENS:
            if tens is not None:
                out.append(str(tens))
            tens = _TENS[w]
        elif w in _UNITS and tens is not None and 0 < _UNITS[w] < 10:
            out.append(str(tens + _UNITS[w]))
            tens = None
        else:
            if tens is not None:
                out.append(str(tens))
                tens = None
            out.append(str(_UNITS[w]) if w in _UNITS else w)
    if tens is not None:
        out.append(str(tens))
    return re.sub(r"\ba couple(?: of)?\b", "2", " ".join(out))


def _clean(text: str) -> str:
    t = text.lower().replace("’", "'").replace("♯", "#").replace("♭", "b")
    t = re.sub(r"(\d+)[- ]?bar\b", r"\1 bar", t)
    t = re.sub(r"[^a-z0-9#äöüßçğışéèñ_ ]+", " ", t.replace("'", " "))
    t = _FILLER.sub(" ", " " + t + " ")
    t = _numbers(re.sub(r"\s+", " ", t).strip())
    if re.search(r"tempo|bpm|beats per minute", t):
        t = re.sub(r"\b([12]) (\d\d)\b", r"\1\2", t)              # "one twenty"
    return t


def _track(name: str, song: SongState) -> list[Track] | None:
    """The one track a phrase like "the bass" means (or every sung one for "the vocals")."""
    name = re.sub(r"^(the|my|that|this|our) ", "", name.strip())
    if not name:
        return None
    tid = name.replace(" ", "_")
    if tid in song.tracks:
        return [song.tracks[tid]]
    for role, words in _ROLE_WORDS.items():
        if name in words:
            hit = [t for t in song.tracks.values() if t.role == role]
            return hit if len(hit) == 1 or (role == "vocal" and hit) else None
    single = name[:-1] if name.endswith("s") else name
    hit = [t for t in song.tracks.values()
           if single in t.id.split("_") or name in t.id.split("_") or single in t.patch.preset.split("_")]
    return hit if len(hit) == 1 else None


def _tracks(names: str, song: SongState) -> list[str] | None:
    """Every track named in "the bass and the pad"; None when one of them is not clear."""
    if re.fullmatch(r"(?:everything|all|all tracks|everybody|everyone)", names):
        return list(song.tracks) or None
    out: list[str] = []
    for part in re.split(r" and | plus | ", names) if _simple(names, song) else re.split(r" and | plus ", names):
        hit = _track(part, song)
        if hit is None:
            return None
        out += [t.id for t in hit if t.id not in out]
    return out or None


def _simple(names: str, song: SongState) -> bool:
    """Whether every single word is a track ("bass drums"), as when commas got lost."""
    words = [w for w in names.split() if w not in ("and", "plus", "the")]
    return len(words) > 1 and "the" not in names.split() and all(_track(w, song) for w in words) and _track(names, song) is None


def _mix(action: str, names: str, song: SongState, bars: str | None = None) -> list[Call] | None:
    ids = _tracks(names, song)
    if ids is None:
        return None
    return [("mix_and_arrange", {"action": action, "track_ids": ids, **({"for_bars": int(bars)} if bars else {})})]


def _step(bit: str | None, small: float, normal: float, big: float) -> float:
    b = (bit or "").strip()
    return normal if not b else big if b in ("much", "a lot", "way") else small


def _level(names: str, up: bool, bit: str | None, song: SongState) -> list[Call] | None:
    ids = _tracks(names, song)
    if ids is None:
        return None
    f = _step(bit, 1.1, 1.22, 1.5)
    # one call per track: each keeps its place in the mix
    return [("mix_and_arrange", {"action": "set_gain", "track_ids": [i],
                                 "gain": round(min(1.4, max(0.05, song.tracks[i].gain * (f if up else 1 / f))), 3)}) for i in ids]


def _fade(action: str, names: str | None, bars: str | None, song: SongState) -> list[Call] | None:
    a: dict[str, Any] = {"action": action, "bars": int(bars or 4)}
    if names and not re.fullmatch(_ALL, names):
        ids = _tracks(names, song)
        if ids is None:
            return None
        a["track_ids"] = ids
    elif not song.tracks:
        return None
    return [("fade", a)]


def _scene(name: str, song: SongState) -> int | None:
    name = re.sub(r"^(the|my) ", "", name.strip())
    m = re.fullmatch(r"(?:scene|number|part) (\d)", name)
    if m:
        return int(m.group(1)) if m.group(1) in song.scenes else None
    name = re.sub(r" (scene|part|section)$", "", name)
    hit = [int(k) for k, s in song.scenes.items() if re.sub(r"^the ", "", _clean(s.name)) == name]
    return hit[0] if len(hit) == 1 else None


def _launch(name: str, song: SongState, every: str | None = None) -> list[Call] | None:
    slot = _scene(name, song)
    return None if slot is None else [("scene", {"action": "launch", "slot": slot, **({"every_bars": int(every)} if every else {})})]


def _loop(n: str, song: SongState) -> list[Call] | None:
    return [("set_loop_length", {"bars": int(n)})] if song.tracks and 1 <= int(n) <= 32 else None


def _track_loop(names: str, n: str, song: SongState) -> list[Call] | None:
    if re.fullmatch(r"(?:the )?(?:whole )?(?:loop|song|thing|everything|track|it all|all)", names):
        return _loop(n, song)
    ids = _tracks(names, song)
    if ids is None or not 1 <= int(n) <= 32 or any(song.tracks[i].patch.engine == "audio_loop" for i in ids):
        return None
    return [("transform_notes", {"track_id": i, "operation": "set_length", "amount": int(n)}) for i in ids]


def _tempo(bpm: float) -> list[Call] | None:
    return [("set_session", {"bpm": round(bpm, 2)})] if 40 <= bpm <= 220 else None


def _key(root: str, acc: str | None, mode: str | None, song: SongState) -> list[Call] | None:
    mode = normalize_mode(mode) if mode else None
    if mode and mode != song.mode and song.tracks:
        return None                                       # major to minor needs other chords: a job for Helium
    acc = {"sharp": "#", "flat": "b", "#": "#", "b": "b"}.get(acc or "", "")
    return [("set_session", {"key": root.upper() + acc, **({"mode": mode} if mode else {})})]


def _swing(song: SongState, d: float) -> list[Call]:
    return [("set_session", {"swing": round(min(0.5, max(0.0, song.swing + d)), 3)})]


_KEY = r"(?P<root>[a-g])(?: ?(?P<acc>sharp|flat|#|b))?(?: (?P<mode>major|minor))?"
_LOOPED = r"(?: long| loop| loops| in total| in length)?"

# (pattern over the whole clause, what it means). First match that yields calls wins.
_RULES: list[tuple[str, Any]] = [
    (r"(?:undo|undo (?:that|it|this|the last (?:one|change|thing))|go back|take that back)", lambda m, s: [("undo_last_change", {})]),
    (r"undo (?:the last )?" + _N + r"(?: (?:steps|changes|times|things))?", lambda m, s: [("undo_last_change", {"steps": int(m["n"])})]),
    (r"redo(?: (?:that|it))?", lambda m, s: [("redo_change", {})]),
    (r"(?:play|start|go|start playing|press play|start the (?:music|loop|beat|song)|play the (?:loop|song|music))",
     lambda m, s: [("set_session", {"playing": True})] if s.tracks else None),
    (r"(?:stop|stop (?:it|playing|the (?:music|loop|beat|song))|pause|pause it)", lambda m, s: [("set_session", {"playing": False})]),

    (r"(?:start recording|record|start to record|capture) (?:the|my|this|a|our) (?:live )?(?:performance|show|set|session|jam|mix)(?: live)?",
     lambda m, s: [("record_performance", {"action": "start"})]),
    (r"(?:stop|end|finish) (?:the )?recording(?: (?:the|my|this) (?:performance|show|set|session|jam|mix))?",
     lambda m, s: [("record_performance", {"action": "stop"})]),

    (r"(?:make (?:it|that|this|the loop|the whole loop|the song|the whole thing|everything) (?:be )?|go to |set (?:it|the loop|the loop length) to |loop length )?(?:a )?"
     + _N + r" bars?" + _LOOPED, lambda m, s: _loop(m["n"], s)),
    (r"(?:make )?(?:a )?loop (?:of )?" + _N + r" bars", lambda m, s: _loop(m["n"], s)),
    (r"make " + _T + r" (?:be )?" + _N + r" bars?(?: long)?", lambda m, s: _track_loop(m["t"], m["n"], s)),

    (r"(?:mute|kill|turn off|take out) " + _T + _FOR, lambda m, s: _mix("mute", m["t"], s, m["n"])),
    (r"(?:bring|get) (?:everything|everybody|everyone|it all|all of it|all)(?: back)?(?: in)?|(?:everything|everybody|all) back(?: in)?|unmute (?:everything|all)|full band",
     lambda m, s: [("mix_and_arrange", {"action": "bring_all_in"})] if s.tracks else None),
    (r"bring in the " + _T, lambda m, s: _mix("unmute", m["t"], s) if all(s.tracks[i].muted for i in _tracks(m["t"], s) or []) else None),
    (r"(?:unmute|turn on|bring back) " + _T, lambda m, s: _mix("unmute", m["t"], s)),
    (r"bring " + _T + r" back(?: in)?", lambda m, s: _mix("unmute", m["t"], s)),
    (r"(?:unsolo|solo off|clear (?:the )?solos?|end (?:the )?solo)(?: .+)?", lambda m, s: [("mix_and_arrange", {"action": "unsolo"})]),
    (r"solo " + _T + _FOR, lambda m, s: _mix("solo", m["t"], s, m["n"])),
    (r"(?:remove|delete|get rid of) " + _T, lambda m, s: None if m["t"] in ("everything", "all") else _mix("remove", m["t"], s)),
    (r"(?:drop|drop it|drop down|drop everything) ?(?:down )?(?:to (?:the |only )?(?:bass and (?:the )?drums|drums and (?:the )?bass))" + _FOR,
     lambda m, s: [("mix_and_arrange", {"action": "drop_to_bass_and_drums", **({"for_bars": int(m["n"])} if m["n"] else {})})] if s.tracks else None),

    (r"(?:make )?" + _T + r" " + _BIT + r"louder(?: (?P<bit2>a bit|a little|a lot))?", lambda m, s: _level(m["t"], True, m["bit"] or m["bit2"], s)),
    (r"(?:make )?" + _T + r" " + _BIT + r"(?:quieter|softer|lower in the mix)(?: (?P<bit2>a bit|a little|a lot))?", lambda m, s: _level(m["t"], False, m["bit"] or m["bit2"], s)),
    (r"turn " + _T + r" (?P<d>up|down)(?: (?P<bit>a (?:little |tiny )?bit|a little|a lot))?", lambda m, s: _level(m["t"], m["d"] == "up", m["bit"], s)),
    (r"turn (?P<d>up|down) " + _T + r"(?: (?P<bit>a (?:little |tiny )?bit|a little|a lot))?", lambda m, s: _level(m["t"], m["d"] == "up", m["bit"], s)),

    (r"(?:(?:set )?(?:the )?(?:tempo|bpm|speed)(?: to| at)? |make it |go to |at )?" + _N + r" ?(?:bpm|beats per minute)", lambda m, s: _tempo(int(m["n"]))),
    (r"(?:set |change )?(?:the )?(?:tempo|bpm)(?: to| at)? " + _N, lambda m, s: _tempo(int(m["n"]))),
    (r"(?:make (?:it|the song|the beat|the loop) |go |play it )?" + _BIT + r"(?:faster|quicker)|speed (?:it )?up(?: (?P<bit2>a bit|a little|a lot))?",
     lambda m, s: _tempo(s.bpm + _step(m["bit"] or m["bit2"], 4, 8, 16))),
    (r"(?:make (?:it|the song|the beat|the loop) |go |play it )?" + _BIT + r"slower|slow (?:it )?down(?: (?P<bit2>a bit|a little|a lot))?",
     lambda m, s: _tempo(s.bpm - _step(m["bit"] or m["bit2"], 4, 8, 16))),

    (r"(?:add|give it|more|add some|add more|a bit more) swing", lambda m, s: _swing(s, 0.08)),
    (r"(?:less|a bit less) swing", lambda m, s: _swing(s, -0.08)),
    (r"(?:no swing|remove the swing|swing off|play it straight|make it straight|straight)", lambda m, s: [("set_session", {"swing": 0.0})]),

    (r"(?:(?:change|set|move|switch|transpose)(?: the)?(?: key| it| song| whole song| everything)?(?: to| into)?|make it|go to|play it)(?: the)? (?:key of |in |in the key of )"
     + _KEY, lambda m, s: _key(m["root"], m["acc"], m["mode"], s)),
    (r"(?:(?:change|set|move|switch) )?(?:the )?key(?: to| of| into)? " + _KEY, lambda m, s: _key(m["root"], m["acc"], m["mode"], s)),
    (r"(?:transpose|move) (?:it|everything|the song|the whole song) to " + _KEY, lambda m, s: _key(m["root"], m["acc"], m["mode"], s)),

    (r"(?:keep|capture|save) what i (?:just )?played|capture that", lambda m, s: [("keep_played", {})]),
    (r"(?:save|store) (?:this |it |that )?(?:as |to |in |into )?(?:the )?scene (?P<n>[1-8])", lambda m, s: [("scene", {"action": "save", "slot": int(m["n"])})] if s.tracks else None),
    (r"(?:save|store) (?:this|it|that) as (?:the |a |my )?(?P<t>[a-z0-9 ]{2,24})", lambda m, s: [("scene", {"action": "save", "name": m["t"]})] if s.tracks else None),
    (r"(?:launch |play |go to |go back to |back to |switch to |start |trigger |bring in )?(?P<t>(?:the )?(?:scene|part) [1-8])", lambda m, s: _launch(m["t"], s)),
    (r"(?:launch|go to|go back to|back to|switch to|jump to|trigger|bring in|play) " + _T, lambda m, s: _launch(m["t"], s)),

    (r"fade in " + _T + _OVER, lambda m, s: _fade("fade_in", m["t"], m["n"], s)),
    (r"fade " + _T + r" in" + _OVER, lambda m, s: _fade("fade_in", m["t"], m["n"], s)),
    (r"fade out" + _OVER, lambda m, s: _fade("fade_out", None, m["n"], s)),
    (r"fade out " + _T + _OVER, lambda m, s: _fade("fade_out", m["t"], m["n"], s)),
    (r"fade " + _T + r" out" + _OVER, lambda m, s: _fade("fade_out", m["t"], m["n"], s)),
    (r"(?P<d>open|close) (?:up )?the filter(?: (?:on|of) " + _T + r")?" + _OVER, lambda m, s: _fade(m["d"] + "_filter", m["t"], m["n"], s)),
    (r"(?:do )?(?:a )?filter sweep(?: (?:on|over) (?P<t>(?!\d).+?))?" + _OVER, lambda m, s: _fade("filter_sweep", m["t"], m["n"], s)),
    (r"(?:build|build up|build it up|do a build up|a build up|build up the tension)" + _OVER, lambda m, s: _fade("build_up", None, m["n"], s)),

    (r"let me hum(?: (?:a |the )?(?:melody|line|tune|something|it))?" + _FOR, lambda m, s: [("record_hummed_melody", {"bars": min(8, int(m["n"] or 2))})]),
    (r"let me beatbox(?: (?:a beat|a pattern|something|it))?" + _FOR, lambda m, s: [("record_beatbox", {"bars": min(8, int(m["n"] or 2))})]),
    (r"(?:let me sing|record my voice|record me singing|record (?:a |some )?vocals?)(?: something)?" + _FOR, lambda m, s: [("record_vocal_loop", {"bars": min(16, int(m["n"] or 4))})]),
    (r"(?:let me sing|record my voice) (?:over|for) the whole (?:loop|melody|song|thing)", lambda m, s: [("record_vocal_loop", {"match_loop": True})]),

    (r"(?:export|bounce|download) (?:it|everything|the (?:song|session|loop))|export", lambda m, s: [("export_session", {"format": "all"})] if s.tracks else None),
    (r"(?:export|bounce) (?:the )?(?P<f>mix|stems|midi)", lambda m, s: [("export_session", {"format": m["f"]})] if s.tracks else None),
]
_COMPILED = [(re.compile(p), fn) for p, fn in _RULES]


def _clause(t: str, song: SongState) -> list[Call] | None:
    for rx, fn in _COMPILED:
        m = rx.fullmatch(t)
        if m:
            g = {k: (v.strip() if isinstance(v, str) else v) for k, v in m.groupdict().items()}
            calls = fn(_Groups(g), song)
            if calls:
                return calls
    return None


class _Groups(dict):
    def __missing__(self, key):
        return None


_CHORD = r"[A-G][#b]?(?:maj|min|dim|aug|sus|add|m|M|[#b]?\d+|\+|°|ø)*(?:/[A-G][#b]?)?"


def _chords(text: str) -> list[dict] | None:
    """"chords Am F C G": chord names are only certain when they are typed."""
    m = re.fullmatch(r"\s*(?:(?:[Ss]et|[Cc]hange|[Mm]ake|[Pp]lay) )?(?:the )?(?:[Cc]hords?|[Pp]rogression)(?: to| are)?:?\s+(.+?)[.\s]*", text)
    names = [c for c in re.split(r"[\s,|–-]+", m.group(1)) if c] if m else []
    return [{"chord": c, "bars": 1} for c in names] if 2 <= len(names) <= 16 and all(re.fullmatch(_CHORD, c) for c in names) else None


def quick_command(text: str, song: SongState) -> list[Call] | None:
    """The tool calls for a phrase that is fully understood, else None."""
    if not text or len(text) > 90:
        return None
    chords = _chords(text)
    if chords:
        return [("set_session", {"progression": chords})]
    t = _clean(text)
    if not t:
        return None
    whole = _clause(t, song)
    if whole is not None:
        return whole
    # "mute the bass and go to scene 2": both halves have to stand on their own
    for m in re.finditer(r" and then | then | and ", t):
        a = _clause(t[:m.start()], song)
        b = _clause(t[m.end():], song) if a else None
        if a and b and not {"undo_last_change", "redo_change"} & {n for n, _ in a + b}:
            return a + b
    return None


def quick_reply(results: list[dict]) -> str:
    """One line for what was done."""
    ok = [r["result"] for r in results if r["ok"]]
    if not ok:
        return results[0]["result"][:1].upper() + results[0]["result"][1:] if results else ""
    line = ok[0].removeprefix("session: ")
    line = line.split(" (")[0] if len(ok) == 1 else ", ".join(r.removeprefix("session: ").split(" (")[0] for r in ok[:3])
    return line[:1].upper() + line[1:] + "."
