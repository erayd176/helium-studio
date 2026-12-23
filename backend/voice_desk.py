"""The way from the talk button to the loop: what was recorded, and what becomes of it.

A press of the talk button can hold a request, a hummed idea, a beatboxed groove or singing that is
meant to be kept. `VoiceDesk` turns the recording into a Take (what it is, which notes, where on
the loop), and the tools turn the Take into tracks: notes for an instrument, or audio."""
from __future__ import annotations

import logging
import math
import threading

import numpy as np

from backend.ai import tools
from backend.ai.music_theory import scale_degree_up
from backend.audio import hum_to_midi, vocal_recorder
from backend.audio.mic import Capture
from backend.audio.voice import analysis, dsp, slicing
from backend.audio.voice import take as takes
from backend.audio.voice.take import Take
from backend.config import BEATS_PER_BAR, TALK_MAX_S
from backend.state.models import HumConfig, NoteEvent, SongState, TakePiece, Track, VoiceTake

log = logging.getLogger("helium.voice")
F32 = np.float32
PRE_S = 0.25                 # audio from before the button was down: people start early
HUM_PRE_S = 0.09
MAX_BARS = 16


class VoiceDesk:
    def __init__(self, studio):
        self.studio = studio
        self.last: Take | None = None            # the newest recording with music in it
        self.now: Take | None = None             # the recording the running turn is about
        self._clean: dict[int, np.ndarray] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ listening
    def take_of(self, cap: Capture, bpm: float) -> Take:
        """The recording that began with `cap`, listened to."""
        st = self.studio
        mic, sr = st.mic, st.mic.sr
        first = max(0, cap.first - int(PRE_S * sr))
        n = min(mic.written - first, int((TALK_MAX_S + PRE_S) * sr))
        audio = mic.read(first, n)
        offset = cap.offset if cap.offset is not None else mic.offset
        song = st.store.song
        lag = st.latency_ms() * sr / 1000.0
        start = first + offset - lag if offset is not None else -1e18
        t = takes.make(audio, sr, bpm, start, st.engine.ledger, song, tools.heard_tracks(song), tools.loop_bars(song),
                       st.engine.sent)
        log.info("heard %.1f s: %s, %d notes, floor %.0f dB, voice %.0f dB%s", t.seconds, t.voice.kind, len(t.voice.notes),
                 t.voice.level.floor_db, t.voice.level.loud_db, ", without the loop from the speakers" if t.heard is not t.audio else "")
        self.now = t
        if t.voice.kind in ("sung", "mixed", "percussive"):
            self.last = t
        return t

    def need(self) -> Take:
        """The recording a tool is about: this turn's if there is music in it, else the one before."""
        t = self.now if self.now is not None and self.now.voice.kind not in ("silence", "spoken") else self.last
        if t is None:
            raise tools.ToolError("nothing sung, hummed or beatboxed was recorded with the talk button yet")
        return t

    def clean(self, t: Take) -> np.ndarray:
        with self._lock:
            hit = self._clean.get(id(t))
            if hit is None:
                hit = dsp.denoise(vocal_recorder.remove_dc_and_rumble(t.audio, t.sr), t.sr)
                self._clean = {id(t): hit}
            return hit

    @staticmethod
    def not_the_line(y: np.ndarray, sr: int, start_beat: float, bpm: float, heard: list[Track],
                     on_speakers: bool = False) -> list[tuple[float, float]]:
        """Seconds of a hummed take in which the microphone only heard the speakers."""
        at = takes.loop_sounds(heard)
        bps = bpm / 60.0
        y = analysis.at_rate(analysis.clean(y, sr), sr)
        p = analysis.track(y, analysis.RATE)
        notes = analysis.notes_of(p, y, analysis.RATE)
        kept, _, gone = analysis.drop_bleed(p, notes, lambda s: at(start_beat + s * bps), on_speakers)
        return [(round(x.start, 3), round(x.end, 3)) for x in notes if not any(x is k for k in kept)] if gone else []

    # ------------------------------------------------------------------ -> notes
    def to_notes(self, song: SongState, track: Track, what: str, cfg: HumConfig, from_s: float | None = None,
                 to_s: float | None = None, bars: int | None = None) -> list[NoteEvent]:
        """Give `track` the notes of the recording. It keeps the audio, so it can be read again."""
        st, t = self.studio, self.need()
        drums = what == "drums"
        if drums:
            a = max(0.0, from_s if from_s is not None else t.first - 0.05)
            b = min(t.seconds, to_s if to_s is not None else (t.voice.segments[-1][1] if t.voice.segments else t.seconds))
            marks = [analysis.Note(a if from_s is not None else t.first, b, 60.0, -20.0)]
            if b - a < 0.1:
                raise tools.ToolError("there are no hits in that part of the recording")
        else:
            marks = t.notes(from_s, to_s, sung_only=from_s is None and to_s is None)
            if not marks:
                raise tools.ToolError("no melody was found in that part of the recording")
        start, n = takes.phrase_window(t, marks)
        n = bars or n
        total = n * float(BEATS_PER_BAR)
        pickup = max(0.0, start - t.beat_of(marks[0].start))             # wraps round to the end of the loop
        # the stretch of audio that belongs to it, from just before its first bar line
        pre = max(HUM_PRE_S * t.bps, pickup + 0.05 * t.bps)
        s0 = (start - pre - t.beat_of(0.0)) / t.bps
        size = int(round((total + pre) / t.bps * t.sr))
        i0 = int(round(s0 * t.sr))
        audio = np.zeros(size, dtype=F32)
        lo, hi = max(0, i0), min(t.audio.shape[0], i0 + size)
        if drums:
            hi = min(hi, int((marks[0].end + 0.05) * t.sr))
            lo = max(lo, int((marks[0].start - 0.08) * t.sr))
        if hi > lo:
            audio[lo - i0:hi - i0] = t.heard[lo:hi]
        skip = []
        if not drums:                                                    # talking and the speakers are not the line
            keep = [(x.start - s0, x.end - s0) for x in marks]
            skip = [(round(x[0], 3), round(x[1], 3)) for x in hum_to_midi.analyse(audio, t.sr)
                    if not any(p - 0.06 <= x[0] < q for p, q in keep)]
        origin = "beatbox" if drums else "hum"
        path = vocal_recorder.save_wav(f"{track.id}-{st._stamp()}-{origin}.wav", audio, t.sr)
        track.raw_clip_path, track.clip_bpm, track.origin = str(path), t.bpm, origin
        track.hum = HumConfig(**{**cfg.model_dump(), "start_beat": (start - pre) % total, "skip": skip})
        track.length_bars = n
        notes = st.read_take(track, song)
        if not notes:
            raise tools.ToolError("couldn't read notes from that recording")
        if what == "chords":
            notes = self._harmonised(notes, song)
        track.notes, track.gen, track.muted = notes, None, False
        return notes

    @staticmethod
    def _harmonised(notes: list[NoteEvent], song: SongState) -> list[NoteEvent]:
        """Every note becomes the top of a chord of the key."""
        out = []
        for x in notes:
            pitches = {x.pitch} | {int(scale_degree_up(x.pitch, k, song.key, song.mode)) for k in (-2, -4)}
            out += [NoteEvent(beat=x.beat, duration=x.duration, pitch=max(0, p), velocity=x.velocity if p == x.pitch else int(x.velocity * 0.85))
                    for p in sorted(pitches)]
        return out

    # ------------------------------------------------------------------ -> a sung loop
    def to_vocal(self, song: SongState, track: Track, from_s: float | None = None, to_s: float | None = None,
                 start_beat: float | None = None, bars: int | None = None) -> str:
        """Put the singing on `track`, where on the loop it was sung unless `start_beat` says otherwise."""
        t = self.need()
        y = self.clean(t)
        if from_s is None and to_s is None and t.voice.kind == "mixed":
            spans = [(a, b) for a, b in t.voice.sung]
        else:
            segs = t.voice.segments or [(0.0, t.seconds)]
            spans = [(from_s if from_s is not None else segs[0][0], to_s if to_s is not None else segs[-1][1])]
        cuts = [c for c in (slicing.refine(y, t.sr, a, b) for a, b in spans) if c is not None]
        merged: list[list[float]] = []
        for a, b in cuts:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if not merged:
            raise tools.ToolError("there is no singing in that part of the recording")
        a0, b0 = merged[0][0], merged[-1][1]
        length = (b0 - a0) * t.bps
        if start_beat is None and t.live:
            at = t.beat_of(a0)
            n = bars or t.loop_bars or takes.bars_for(math.floor(at / BEATS_PER_BAR) * BEATS_PER_BAR, at + length)
        else:                                                            # its first vowel goes on the beat, the "s" before it
            head = y[int(a0 * t.sr):int(b0 * t.sr)]
            lead = slicing.lead_in(head, t.sr) * t.bps
            at = (start_beat or 0.0) - lead
            n = bars or tools.loop_bars(song, track.id) or takes.bars_for(0.0, at + length)
        while n * BEATS_PER_BAR < length - 0.5 and n * 2 <= MAX_BARS:
            n *= 2
        total = n * float(BEATS_PER_BAR)
        path = vocal_recorder.save_wav(f"{track.id}-{self.studio._stamp()}-take.wav", y, t.sr)
        pieces = [TakePiece(start_s=round(a, 4), end_s=round(b, 4), beat=round((at + (a - a0) * t.bps) % total, 4)) for a, b in merged]
        track.take = VoiceTake(path=str(path), bpm=t.bpm, beat0=round((at - a0 * t.bps) % total, 4), live=start_beat is None and t.live,
                               pieces=pieces, segments=[(round(a, 2), round(b, 2)) for a, b in t.voice.segments[:64]])
        track.length_bars, track.transpose = n, 0
        self.lay(track)
        where = f"bar {pieces[0].beat // BEATS_PER_BAR + 1:.0f}, beat {pieces[0].beat % BEATS_PER_BAR + 1:.2g}"
        return f"{b0 - a0:.1f} s of singing at {where} of a {n}-bar loop" + (", where it was sung" if track.take.live else "")

    def lay(self, track: Track) -> None:
        """Cut the pieces out of the retained recording and lay them on the loop: a new raw loop."""
        tk = track.take
        y, sr = vocal_recorder.load_mono(tk.path)
        spb = sr * 60.0 / tk.bpm
        n = int(round(track.length_bars * BEATS_PER_BAR * spb))
        rows = []
        for p in tk.pieces:
            c = slicing.cut(y, sr, p.start_s, p.end_s, exact=True)
            if c is not None:
                loud = float(np.abs(y[int(p.start_s * sr):int(p.end_s * sr) + 1]).max())
                rows.append((dsp.gate(c.audio, sr, c.gate_db), int(round(p.beat * spb)), loud))
        if not rows:
            raise tools.ToolError("nothing can be heard in those parts of the recording")
        top = max(r[2] for r in rows)
        loop = slicing.lay([(x * F32(max(0.35, loud / top)), at) for x, at, loud in rows], n, sr)
        raw = vocal_recorder.save_wav(f"{track.id}-{self.studio._stamp()}-raw.wav", loop, sr)
        track.raw_clip_path, track.clip_bpm = str(raw), tk.bpm

    # ------------------------------------------------------------------ cutting it differently
    def syllables(self, tk: VoiceTake) -> list[tuple[float, float]]:
        """Where the words of a retained recording begin and end, by ear: every vowel with what leads
        up to it."""
        y, sr = vocal_recorder.load_mono(tk.path)
        y2 = analysis.at_rate(y, sr)
        p = analysis.track(y2, analysis.RATE)
        used = [(q.start_s, q.end_s) for q in tk.pieces]
        notes = [x for x in analysis.notes_of(p, y2, analysis.RATE) if any(a - 0.05 <= x.start < b for a, b in used)]
        out = []
        for i, x in enumerate(notes):
            before = notes[i - 1].end if i else x.start - 0.12
            after = notes[i + 1].start if i + 1 < len(notes) else x.end + 0.12
            out.append((max(0.0, x.start - min(0.09, max(0.0, x.start - before) * 0.7)), min(y.shape[0] / sr, x.end + min(0.05, max(0.0, after - x.end) * 0.3))))
        return out

    CHOPS = {"chop": (0.0, 0.75, 1.5, 2.5, 3.0, 3.5), "stutter": (0.0, 0.25, 0.5, 0.75, 2.0, 2.5, 3.0), "offbeat": (0.5, 1.5, 2.5, 3.5)}

    def chopped(self, track: Track, how: str) -> list[TakePiece]:
        """The recording as a sampler would play it: its syllables on a rhythm."""
        tk = track.take
        words = self.syllables(tk)
        if not words:
            raise tools.ToolError(f"'{track.id}' has no clear syllables to chop")
        rhythm = self.CHOPS[how]
        bps = tk.bpm / 60.0
        bars = min(track.length_bars, 2 if len(words) < 6 else track.length_bars)
        out, k = [], 0
        for bar in range(track.length_bars):
            for i, beat in enumerate(rhythm):
                room = (rhythm[i + 1] if i + 1 < len(rhythm) else rhythm[0] + BEATS_PER_BAR) - beat
                if how == "stutter" and beat < 1.0:
                    a, b = words[(bar % bars) % len(words)]                  # the same syllable four times
                else:
                    a, b = words[k % len(words)]
                    k += 1
                out.append(TakePiece(start_s=round(a, 4), end_s=round(min(b, a + room / bps), 4), beat=bar * float(BEATS_PER_BAR) + beat))
            if (bar + 1) % bars == 0:
                k = 0                                                        # the pattern repeats, so it becomes a hook
        return out


__all__ = ["VoiceDesk", "PRE_S"]
