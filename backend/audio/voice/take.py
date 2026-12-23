"""One press of the talk button: the recording, where on the loop it was performed, and what is in it."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from backend.ai.music_theory import midi_to_name
from backend.audio.voice import analysis, bleed
from backend.audio.voice.analysis import FRAME_S, Note, Voice
from backend.config import BEATS_PER_BAR

DOWNBEAT_S = 0.045           # a note this close before the end of the loop was meant for beat one
MAX_BARS = 16
HINTS = 256                  # pitch-curve points sent to the model


def loop_sounds(tracks) -> "callable":
    """beat -> the pitch classes the given tracks play at that moment (drums have none)."""
    rows = []
    for t in tracks:
        if t.role in ("drums", "percussion") or not t.notes:
            continue
        loop = float(t.length_bars * BEATS_PER_BAR)
        rows.append((loop, np.array([n.beat for n in t.notes]), np.array([n.duration for n in t.notes]),
                     np.array([n.pitch % 12 for n in t.notes])))

    def at(beat: float) -> set[int]:
        out: set[int] = set()
        for loop, on, dur, pc in rows:
            since = (beat - on) % loop
            out.update(int(p) for p in pc[since < dur + 1.0])          # rooms ring on after a note
        return out
    return at


@dataclass
class Take:
    audio: np.ndarray                      # mono, as the microphone heard it
    sr: int
    bpm: float
    beat0: float | None                    # the loop's beat at the first sample; None: the loop stood still
    loop_bars: int                         # of what was playing (0: nothing)
    voice: Voice
    heard: np.ndarray                      # the same without the loop from the speakers: for reading notes
    path: str = ""                         # the recording on disk
    words: str = ""                        # what the model heard

    @property
    def seconds(self) -> float:
        return self.audio.shape[0] / self.sr

    @property
    def live(self) -> bool:
        return self.beat0 is not None

    @property
    def bps(self) -> float:
        return self.bpm / 60.0

    @property
    def loop_beats(self) -> float:
        return float((self.loop_bars or 4) * BEATS_PER_BAR)

    def beat_of(self, sec: float) -> float:
        """The beat that was heard at `sec` of the recording (counted from the start of playing).
        Without a running loop, the first sound is beat 0."""
        if self.beat0 is not None:
            return self.beat0 + sec * self.bps
        return (sec - self.first) * self.bps

    @property
    def first(self) -> float:
        """Where the voice comes in, in seconds."""
        if self.voice.notes and self.voice.kind != "percussive":           # in a beat, a pitch is the exception
            return self.voice.notes[0].start
        return self.voice.segments[0][0] if self.voice.segments else 0.0

    def notes(self, start_s: float | None = None, end_s: float | None = None, sung_only: bool = False) -> list[Note]:
        a, b = start_s if start_s is not None else -1.0, end_s if end_s is not None else 1e9
        out = [x for x in self.voice.notes if a - 0.05 <= x.start and x.start < b - 0.02]
        if sung_only and self.voice.kind == "mixed":
            out = [x for x in out if any(p - 0.08 <= x.start and x.end <= q + 0.08 for p, q in self.voice.sung)]
        return out


# ------------------------------------------------------------------ onto the loop
def on_loop(take: Take, notes: list[Note], loop_beats: float | None = None) -> list[dict]:
    """Notes as {beat, dur, midi, vel, pickup}, in beats from the start of the loop. The recording's
    place on the loop is in here already: nothing may be added to it later."""
    loop = float(loop_beats or take.loop_beats)
    out = []
    for x in notes:
        beat = take.beat_of(x.start) % loop
        dur = x.dur * take.bps
        pickup = False
        if loop - beat <= DOWNBEAT_S * take.bps:
            dur = max(0.05, dur - (loop - beat))
            beat = 0.0
        elif beat >= loop - 1.0:
            pickup = True                                      # leads into bar one
        out.append({"beat": round(beat, 3), "dur": round(min(dur, loop - beat), 3), "midi": x.midi, "vel": x.velocity, "pickup": pickup})
    out.sort(key=lambda n: n["beat"])
    return out


def pattern(rows: list[dict]) -> str:
    """The same as the compact text compose_midi_notes reads: beat:pitch:duration:velocity."""
    return " ".join(f"{round(r['beat'], 2):g}:{midi_to_name(int(round(r['midi'])))}:{max(0.05, r['dur']):.2f}:{r['vel']}" for r in rows)


def bars_for(start_beat: float, end_beat: float, pickup: float = 0.0) -> int:
    """The shortest loop (1, 2, 4, 8, 16 bars) a phrase fits into."""
    need = max(1, math.ceil((end_beat - start_beat + pickup) / BEATS_PER_BAR - 0.13))
    n = 1
    while n < need and n < MAX_BARS:
        n *= 2
    return n


def phrase_window(take: Take, notes: list[Note]) -> tuple[float, int]:
    """-> (the bar line the phrase belongs to, in beats, and its length in bars).

    A pickup, up to a beat before a bar line with the melody starting on it, belongs to that bar:
    it wraps round to the end of the loop."""
    first, last = take.beat_of(notes[0].start), take.beat_of(max(x.end for x in notes))
    slack = DOWNBEAT_S * take.bps
    bar = math.floor((first + slack) / BEATS_PER_BAR) * float(BEATS_PER_BAR)
    nxt = bar + BEATS_PER_BAR
    lead = [x for x in notes if take.beat_of(x.start) < nxt - slack]
    after = [x for x in notes if take.beat_of(x.start) >= nxt - slack]
    if after and first >= nxt - 1.05 and len(lead) <= 4 and take.beat_of(after[0].start) < nxt + 0.6:
        return nxt, bars_for(nxt, last, nxt - first)
    return bar, bars_for(bar, last)


# ------------------------------------------------------------------ for the model
def packet(take: Take) -> dict:
    """What the studio measured, for the model to use next to the audio itself."""
    v = take.voice
    out: dict = {"seconds": round(take.seconds, 2), "sounds_like": v.kind,
                 "voice_segments_s": [[round(a, 2), round(b, 2)] for a, b in v.segments[:40]]}
    if take.live:
        out["performed_over_loop"] = {"bars": take.loop_bars or None, "recording_started_on_beat": round(take.beat0 % take.loop_beats, 2)}
    else:
        out["performed_over_loop"] = None
    if v.median_hz:
        out["median_voice_hz"] = round(v.median_hz)
    if v.kind in ("sung", "mixed"):
        out["sung_windows_s"] = [[round(a, 2), round(b, 2)] for a, b in v.sung]
        rows = on_loop(take, take.notes(sung_only=True))
        out["detected_notes_on_loop"] = pattern(rows[:160])
        if any(r["pickup"] for r in rows):
            out["pickup_beats"] = [r["beat"] for r in rows if r["pickup"]][:8]
        if v.key and v.key[2] >= 0.35:
            out["sung_key_guess"] = f"{v.key[0]} {v.key[1].replace('_', ' ')}"
        out["pitch_curve_s"] = hints(take)
    if v.bleed:
        out["ignored_notes_from_speakers"] = v.bleed
    return out


def hints(take: Take) -> str:
    """The sung pitch curve, thinned out: "seconds:midi", in seconds of this recording."""
    p = take.voice.pitch
    if p is None:
        return ""
    keep = p.voiced.copy()
    if take.voice.kind == "mixed":                             # the melody of a sentence is not a melody
        t = np.arange(len(p)) * FRAME_S
        inside = np.zeros(len(p), dtype=bool)
        for a, b in take.voice.sung:
            inside |= (t >= a - 0.05) & (t <= b + 0.05)
        keep &= inside
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return ""
    step = max(4, math.ceil(idx.size / HINTS))
    return " ".join(f"{i * FRAME_S:.2f}:{p.midi[i]:.1f}" for i in idx[::step][:HINTS])


def make(audio: np.ndarray, sr: int, bpm: float, start: float, ledger, song, heard, loop_bars: int, sent=None) -> Take:
    """`start`: the timeline sample at which audio[0] was performed (latency taken off already).
    `sent(start, n)`: what the studio played then."""
    at = loop_sounds(heard)
    bps = bpm / 60.0

    def beat(sec: float) -> float | None:
        return ledger.beat_at(start + sec * sr)

    def sounding(sec: float) -> set[int]:
        b = beat(sec)
        return at(b) if b is not None else set()

    played = any(beat(s) is not None for s in (0.0, audio.shape[0] / sr / 2.0))
    voice_only, there = audio, False
    if played and sent is not None:
        voice_only, there = bleed.remove(audio, sent(start, audio.shape[0]), sr)
    voice = analysis.analyse(voice_only, sr, sounding if played else None, there)
    take = Take(audio, sr, bpm, None, loop_bars, voice, voice_only)
    ref = take.first
    b = beat(ref)
    if b is not None:                                          # taken where the voice comes in: play may have been pressed late
        take.beat0 = b - ref * bps
    return take
