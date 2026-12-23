"""Canonical song state. Notes live in musical beats (floats), never ticks or ms."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Engine = Literal["poly_synth", "wavetable", "plucked", "struck", "organ", "fm_piano", "drum_synth", "sf2",
                 "voice_sampler", "audio_loop", "midi_out"]
Role = Literal["chords", "bass", "melody", "arp", "drums", "percussion", "vocal"]

# kept for older imports; the full library (names, categories, defaults) lives in backend.audio.vocal_fx
VOCAL_PRESETS = (
    "dry_studio", "warm_tube", "double_track", "hard_tune", "soft_tune", "bright_pop_female", "lush_choir",
    "gospel_stack", "barbershop", "robot_vocoder", "talkbox", "alien", "whisper", "deep_voice", "helium",
    "monster", "telephone_lofi", "megaphone", "radio_am", "tape_wobble", "underwater", "cathedral",
    "dream_shimmer", "slapback", "stutter_gate", "reverse",
)


def _clamp(v, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return lo
    if v != v:  # NaN
        return lo
    return max(lo, min(hi, v))


class NoteEvent(BaseModel):
    beat: float                  # 0.0 <= beat < length_bars * 4
    duration: float              # in beats (0.25 = 16th, 1.0 = quarter)
    pitch: int                   # MIDI 0-127
    velocity: int = 100          # 1-127

    @field_validator("beat")
    @classmethod
    def _beat(cls, v):
        return round(_clamp(v, 0.0, 4096.0), 4)

    @field_validator("duration")
    @classmethod
    def _dur(cls, v):
        return round(_clamp(v, 0.02, 64.0), 4)

    @field_validator("pitch", mode="before")
    @classmethod
    def _pitch(cls, v):
        return int(round(_clamp(v, 0, 127)))

    @field_validator("velocity", mode="before")
    @classmethod
    def _vel(cls, v):
        return int(round(_clamp(v, 1, 127)))


class FXConfig(BaseModel):
    lowpass_hz: float = 18000.0
    highpass_hz: float = 30.0
    filter_lfo_depth: float = 0.0    # 0.0 - 1.0 tempo-synced sweep of the low-pass (auto-filter / wobble)
    filter_lfo_beats: float = 1.0    # one sweep per this many beats
    eq_low_db: float = 0.0           # -12 .. +12 low shelf (180 Hz)
    eq_high_db: float = 0.0          # -12 .. +12 high shelf (5 kHz)
    phaser_mix: float = 0.0          # 0.0 - 1.0
    phaser_rate_hz: float = 0.6
    rotary_leslie: float = 0.0       # 0.0 - 1.0 (custom AM/Doppler rotary DSP)
    rotary_speed: Literal["slow", "fast"] = "slow"
    chorus_mix: float = 0.0
    drive_db: float = 0.0            # 0.0 - 24.0
    bitcrush: float = 0.0            # 0.0 - 1.0 lo-fi: fewer bits and a lower sample rate
    tremolo_depth: float = 0.0       # 0.0 - 1.0 tempo-synced volume chop
    tremolo_beats: float = 0.5       # one cycle per this many beats
    autopan_depth: float = 0.0       # 0.0 - 1.0 tempo-synced left/right movement (same rate as tremolo)
    delay_mix: float = 0.0
    delay_beats: float = 0.75        # tempo-synced, dotted-8th default
    delay_feedback: float = 0.4      # 0.0 - 0.9
    reverb_mix: float = 0.15
    reverb_room: float = 0.5
    compressor_amount: float = 0.2
    stereo_width: float = 1.0        # 0 = mono, 1 = as is, 2 = extra wide
    sidechain_duck: float = 0.0      # 0.0 - 1.0 (quarter-note disco/house pump)

    @field_validator("lowpass_hz")
    @classmethod
    def _lp(cls, v):
        return _clamp(v, 80.0, 20000.0)

    @field_validator("highpass_hz")
    @classmethod
    def _hp(cls, v):
        return _clamp(v, 20.0, 8000.0)

    @field_validator(
        "phaser_mix", "rotary_leslie", "chorus_mix", "delay_mix", "reverb_mix",
        "reverb_room", "compressor_amount", "sidechain_duck", "filter_lfo_depth", "bitcrush",
        "tremolo_depth", "autopan_depth",
    )
    @classmethod
    def _unit(cls, v):
        return _clamp(v, 0.0, 1.0)

    @field_validator("phaser_rate_hz")
    @classmethod
    def _rate(cls, v):
        return _clamp(v, 0.02, 12.0)

    @field_validator("drive_db")
    @classmethod
    def _drive(cls, v):
        return _clamp(v, 0.0, 24.0)

    @field_validator("delay_beats")
    @classmethod
    def _db(cls, v):
        return _clamp(v, 0.0625, 4.0)

    @field_validator("filter_lfo_beats", "tremolo_beats")
    @classmethod
    def _lfo_beats(cls, v):
        return _clamp(v, 0.125, 16.0)

    @field_validator("eq_low_db", "eq_high_db")
    @classmethod
    def _eq(cls, v):
        return _clamp(v, -12.0, 12.0)

    @field_validator("delay_feedback")
    @classmethod
    def _fb(cls, v):
        return _clamp(v, 0.0, 0.9)

    @field_validator("stereo_width")
    @classmethod
    def _width(cls, v):
        return _clamp(v, 0.0, 2.0)


class SynthPatch(BaseModel):
    engine: Engine = "poly_synth"
    preset: str = "disco_pad"
    attack: float = 0.01
    decay: float = 0.2
    sustain: float = 0.7
    release: float = 0.25
    cutoff: float = 0.75             # normalized 0.0 - 1.0 (brightness on every engine)
    resonance: float = 0.2
    detune: float = 0.15             # unison richness / string detune
    # engine-specific overrides on top of the preset (oscillator shapes, wavetable position, string
    # damping, hammer hardness ...). Lets a sound be designed or mutated beyond the named presets.
    params: dict[str, Any] = Field(default_factory=dict)
    sf2_program: Optional[int] = None
    sf2_bank: Optional[int] = None
    sf2_file: Optional[str] = None       # file name inside assets/soundfonts (None = the default one)
    midi_channel: Optional[int] = None   # 1-16 when routing to an external DAW

    @field_validator("attack", "decay", "release")
    @classmethod
    def _time(cls, v):
        return _clamp(v, 0.001, 8.0)

    @field_validator("sustain", "cutoff", "resonance", "detune")
    @classmethod
    def _unit(cls, v):
        return _clamp(v, 0.0, 1.0)

    @field_validator("params", mode="before")
    @classmethod
    def _params(cls, v):
        if not isinstance(v, dict):
            return {}
        out: dict[str, Any] = {}
        for k, val in list(v.items())[:64]:
            if not isinstance(k, str) or len(k) > 32:
                continue
            if isinstance(val, bool) or val is None:
                out[k] = bool(val)
            elif isinstance(val, (int, float)):
                f = float(val)
                if f == f and abs(f) < 1e6:
                    out[k] = round(f, 5)
            elif isinstance(val, str):
                out[k] = val[:48]
        return out


class VocalConfig(BaseModel):
    """Declarative vocal styling; the processed loop is re-rendered from the raw take."""
    vocal_preset: str = "dry_studio"
    semitone_shift: float = 0.0      # -12 .. +12
    formant_shift: float = 0.0       # -6 .. +6 semitones (timbre: lower = bigger, higher = smaller)
    add_harmonies: list[str] = Field(default_factory=list)   # e.g. ["third", "fifth", "octave_down"]
    autotune_strength: float = 0.0   # 0.0 - 1.0
    retune_speed: float = 0.25       # 0 = instant (hard, robotic steps) .. 1 = slow and natural
    tune_to: Literal["scale", "chromatic", "chords"] = "scale"
    doubler: float = 0.0             # 0.0 - 1.0 double-tracked width
    harmony: str = ""                # backing voices, a style of voice/tuning.py ("lush", "trio" ...), "" = just the lead
    voice: Literal["", "female", "male"] = ""     # another singer; the backing voices go along
    humanize: float = 0.0            # how much of the vibrato tuning leaves in
    tighten: float = 0.0             # 0.0 - 1.0 pull the syllables onto the 16ths
    stutter_beats: float = 0.0       # 0 = off, else rhythmic gate length in beats (0.25 = 16ths)
    reverse: bool = False

    @field_validator("semitone_shift")
    @classmethod
    def _semi(cls, v):
        return _clamp(v, -12.0, 12.0)

    @field_validator("formant_shift")
    @classmethod
    def _formant(cls, v):
        return _clamp(v, -6.0, 6.0)

    @field_validator("harmony", mode="before")
    @classmethod
    def _harmony(cls, v):
        from backend.audio.voice.tuning import style_of
        return style_of(v) or ""

    @field_validator("voice", mode="before")
    @classmethod
    def _voice(cls, v):
        v = str(v or "").lower()
        return "female" if v.startswith(("f", "w", "girl")) else "male" if v.startswith(("m", "boy")) else ""

    @field_validator("autotune_strength", "retune_speed", "doubler", "humanize", "tighten")
    @classmethod
    def _at(cls, v):
        return _clamp(v, 0.0, 1.0)

    @field_validator("stutter_beats")
    @classmethod
    def _st(cls, v):
        return _clamp(v, 0.0, 2.0)

    @field_validator("tune_to", mode="before")
    @classmethod
    def _tt(cls, v):
        v = str(v or "scale").lower()
        return v if v in ("scale", "chromatic", "chords") else ("chords" if "chord" in v else "scale")


class HumConfig(BaseModel):
    """How a hummed (or beatboxed) take was turned into notes, so it can be re-read differently."""
    grid: float = 0.25               # rhythmic grid in beats
    snap: Literal["scale", "chromatic", "chords"] = "scale"
    strength: float = 1.0            # 1 = fully on the grid, 0 = exactly as performed
    start_beat: float = 0.0          # where in the loop the take began
    skip: list[tuple[float, float]] = Field(default_factory=list)     # seconds of the take that are not the line: talking, the speakers

    @field_validator("grid")
    @classmethod
    def _grid(cls, v):
        return _clamp(v, 0.0625, 1.0)

    @field_validator("strength")
    @classmethod
    def _strength(cls, v):
        return _clamp(v, 0.0, 1.0)

    @field_validator("snap", mode="before")
    @classmethod
    def _snap(cls, v):
        v = str(v or "scale").lower()
        return v if v in ("scale", "chromatic", "chords") else "scale"


class TakePiece(BaseModel):
    """A stretch of a recording and the beat of the loop it starts on."""
    start_s: float
    end_s: float
    beat: float


class VoiceTake(BaseModel):
    """The whole recording a sung loop was cut from. It is never changed, so the loop can be cut,
    moved and chopped again."""
    path: str
    bpm: float                       # tempo it was sung at
    beat0: float = 0.0               # the beat of the loop at its first sample
    live: bool = True                # sung over the running loop (else beat0 is where it was put)
    pieces: list[TakePiece] = Field(default_factory=list)
    segments: list[tuple[float, float]] = Field(default_factory=list)     # where in it somebody sings, seconds


class Track(BaseModel):
    id: str                          # "chords", "bass", "piano", "arp", "drums", "perc", "lead", "vocal_1"
    role: Role = "chords"
    patch: SynthPatch = Field(default_factory=SynthPatch)
    length_bars: int = 4
    notes: list[NoteEvent] = Field(default_factory=list)
    audio_clip_path: Optional[str] = None     # processed, loop-ready clip (audio_loop engine)
    raw_clip_path: Optional[str] = None       # untouched take (vocal chain / hum re-read source)
    clip_bpm: Optional[float] = None          # tempo the take was recorded at
    transpose: int = 0                        # semitones a sung loop has moved along with the key
    vocal: Optional[VocalConfig] = None
    take: Optional[VoiceTake] = None          # the recording raw_clip_path was cut from
    # where the part came from: "" (written by Helium / a generator), "hum", "beatbox", "sample"
    origin: str = ""
    hum: Optional[HumConfig] = None
    sample_path: Optional[str] = None         # voice_sampler: the sampled note this instrument plays
    sample_root: Optional[float] = None       # its pitch (MIDI, fractional)
    fx: FXConfig = Field(default_factory=FXConfig)
    gain: float = 0.8
    pan: float = 0.0                 # -1.0 to 1.0
    muted: bool = False
    solo: bool = False
    midi_out: bool = False           # mirror this track's notes to the virtual MIDI port
    # recipe of the groove generator that wrote the notes (style/octave/density/variation), so the
    # part can be regenerated when the chord progression or key changes. None = hand-composed.
    gen: Optional[dict] = None

    @field_validator("length_bars", mode="before")
    @classmethod
    def _bars(cls, v):
        return int(round(_clamp(v, 1, 32)))

    @field_validator("gain")
    @classmethod
    def _gain(cls, v):
        return _clamp(v, 0.0, 1.5)

    @field_validator("pan")
    @classmethod
    def _pan(cls, v):
        return _clamp(v, -1.0, 1.0)

    @field_validator("origin", mode="before")
    @classmethod
    def _origin(cls, v):
        v = str(v or "")
        return v if v in ("", "hum", "beatbox", "sample") else ""


class ChordSlot(BaseModel):
    chord: str                       # "Dm7", "Fmaj7", "G", "Am9"
    bars: float = 1.0                # 2.0, 1.0, 0.5 ...

    @field_validator("bars")
    @classmethod
    def _bars(cls, v):
        return _clamp(v, 0.25, 16.0)


class SceneClip(BaseModel):
    """What one track plays in a scene: its line and whether it is in."""
    notes: list[NoteEvent] = Field(default_factory=list)
    length_bars: int = 4
    muted: bool = False
    gen: Optional[dict] = None
    transpose: int = 0               # sung loops: see Track.transpose


class Scene(BaseModel):
    """A snapshot of the arrangement (which parts play, and what they play) that can be
    launched on the next bar. Sounds, FX and levels are shared by all scenes."""
    name: str = ""
    clips: dict[str, SceneClip] = Field(default_factory=dict)
    progression: Optional[list[ChordSlot]] = None
    key: Optional[str] = None        # None: saved before scenes knew their key, so it stays as it is
    mode: Optional[str] = None


SCENE_SLOTS = 8


class SongState(BaseModel):
    bpm: float = 122.0
    key: str = "D"
    mode: str = "minor"
    swing: float = 0.08              # 0.0 - 0.5
    playing: bool = False
    progression: list[ChordSlot] = Field(default_factory=list)
    tracks: dict[str, Track] = Field(default_factory=dict)
    scenes: dict[str, Scene] = Field(default_factory=dict)   # slot "1".."8" -> scene
    scene: Optional[str] = None                              # slot that was launched last

    @field_validator("bpm")
    @classmethod
    def _bpm(cls, v):
        return round(_clamp(v, 40.0, 220.0), 2)

    @field_validator("swing")
    @classmethod
    def _swing(cls, v):
        return _clamp(v, 0.0, 0.5)

    def progression_bars(self) -> float:
        return sum(s.bars for s in self.progression) or 4.0
