"""The studio tool set: JSON declarations for Gemini Helium plus the executor.

Every tool call of one model turn is applied to a private copy of the SongState and
committed once, so a whole voice command is a single undo step and lands on the same
bar line. Tools never touch the audio thread; they only describe the new state.
"""
from __future__ import annotations

import logging
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.ai import grooves
from backend.ai.music_theory import (ChordTimeline, midi_to_name, normalize_mode, note_to_midi, pitch_class,
                                      snap_to_scale, transpose_chord)
from backend.audio import instruments as lib
from backend.audio import vocal_fx
from backend.audio.engine import Fade
from backend.audio.instruments import default_fx, default_mix, patch_defaults
from backend.audio.instruments import drum_synth as D
from backend.audio.voice import tuning
from backend.state.models import (SCENE_SLOTS, ChordSlot, FXConfig, HumConfig, NoteEvent, Scene, SceneClip, SongState,
                                  SynthPatch, TakePiece, Track, VocalConfig)

log = logging.getLogger("helium.tools")

ROLES = ("chords", "bass", "melody", "arp", "drums", "percussion", "vocal")
FX_FIELDS = tuple(FXConfig.model_fields)
PATCH_FIELDS = ("attack", "decay", "sustain", "release", "cutoff", "resonance", "detune")
_TIMBRE_FX = ("rotary_leslie", "rotary_speed", "chorus_mix", "phaser_mix", "phaser_rate_hz", "drive_db",
              "reverb_mix", "reverb_room", "compressor_amount")

DRUM_NAMES = {
    "kick": D.KICK, "bd": D.KICK, "bassdrum": D.KICK, "snare": D.SNARE, "sd": D.SNARE, "clap": D.CLAP,
    "rim": D.RIM, "rimshot": D.RIM, "hat": D.CHH, "hh": D.CHH, "chh": D.CHH, "closed_hat": D.CHH,
    "hihat": D.CHH, "ohh": D.OHH, "open_hat": D.OHH, "openhat": D.OHH, "phh": D.PHH, "pedal_hat": D.PHH,
    "tom_low": D.TOM_LO, "tom1": D.TOM_LO, "lowtom": D.TOM_LO, "tom_mid": D.TOM_MID, "tom2": D.TOM_MID,
    "midtom": D.TOM_MID, "tom_high": D.TOM_HI, "tom3": D.TOM_HI, "hightom": D.TOM_HI, "tom": D.TOM_MID,
    "crash": D.CRASH, "ride": D.RIDE, "ride_bell": D.RIDE_BELL, "bell": D.RIDE_BELL,
    "tamb": D.TAMB, "tambourine": D.TAMB, "cowbell": D.COWBELL, "shaker": D.SHAKER, "maracas": D.MARACAS,
    "cabasa": D.CABASA, "conga": D.CONGA_HI, "conga_hi": D.CONGA_HI, "conga_lo": D.CONGA_LO,
    "conga_mute": D.CONGA_MUTE, "bongo": D.BONGO_HI, "bongo_hi": D.BONGO_HI, "bongo_lo": D.BONGO_LO,
    "clave": D.CLAVES, "claves": D.CLAVES, "woodblock": D.WOOD_HI, "triangle": D.TRI_OPEN, "snap": D.SNAP,
}
_DRUM_BY_NOTE = {D.KICK: "kick", D.SNARE: "snare", D.CLAP: "clap", D.RIM: "rim", D.CHH: "hat", D.OHH: "ohh",
                 D.PHH: "phh", D.TOM_LO: "tom_low", D.TOM_MID: "tom_mid", D.TOM_HI: "tom_high", D.CRASH: "crash",
                 D.RIDE: "ride", D.RIDE_BELL: "ride_bell", D.TAMB: "tamb", D.COWBELL: "cowbell",
                 D.SHAKER: "shaker", D.MARACAS: "maracas", D.CABASA: "cabasa", D.CONGA_HI: "conga_hi",
                 D.CONGA_LO: "conga_lo", D.CONGA_MUTE: "conga_mute", D.BONGO_HI: "bongo_hi",
                 D.BONGO_LO: "bongo_lo", D.CLAVES: "clave", D.WOOD_HI: "woodblock", D.TRI_OPEN: "triangle",
                 D.SNAP: "snap"}


class ToolError(Exception):
    """A problem the model can fix by calling the tool differently."""


_FADES = {"fade_in": "in", "fade_out": "out", "open_filter": "open", "close_filter": "close",
          "filter_sweep": "sweep", "build_up": "build"}


# ============================================================================== declarations
def _fn(name: str, description: str, props: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required or []}}


_NUM = lambda d: {"type": "number", "description": d}          # noqa: E731
_INT = lambda d: {"type": "integer", "description": d}         # noqa: E731
_STR = lambda d: {"type": "string", "description": d}          # noqa: E731
_BOOL = lambda d: {"type": "boolean", "description": d}        # noqa: E731
_TRACK = _STR("Track id, short snake_case: chords, bass, drums, perc, arp, lead, piano, vocal_1 ...")
_ROLE = {"type": "string", "enum": list(ROLES), "description": "Musical role of the track."}
_ENGINE = _STR("Optional sound engine: poly_synth | wavetable | plucked | struck | organ | fm_piano | drum_synth | "
               "sf2 | voice_sampler. Usually omit it: the preset name alone finds the sound.")
_PRESET = _STR("Sound name from the sound catalog (e.g. steel_guitar, grand_piano, vowel_pad), or a free "
               "description like 'warm analog pad' or 'distorted guitar': the closest sound is used.")

_PATTERN_DOC = (
    "Compact note list, events separated by spaces: beat:pitch:duration[:velocity]. beat is 0-based in "
    "quarter notes from the loop start (bar 2 starts at 4). pitch is a note name (D3, F#4, Bb2) or MIDI "
    "number; join simultaneous pitches with + (0:D3+F3+A3:2). For drums use names: kick snare clap rim hat "
    "ohh tom_low tom_mid tom_high crash ride tamb shaker cowbell conga_hi conga_lo clave. "
    "Example bass: '0:D2:0.5:110 0.75:D2:0.25:70 1.5:D3:0.5 2:C3:0.5 3.5:A2:0.5'."
)

_HARMONY = {"type": "string", "enum": ["none", *tuning.STYLES],
            "description": "Backing voices made from the same take: " + " ".join(f"{k} = {v[0]}" for k, v in tuning.STYLES.items())}
_VOICE = {"type": "string", "enum": ["natural", "female", "male"], "description": "Another singer: pitch, vocal tract and breath. The choir goes along."}

STUDIO_TOOLS: list[dict] = [
    _fn("set_session",
        "Set or update tempo, key, mode, swing, the chord progression and transport. Call it first when "
        "starting a new idea. Changing key or progression automatically re-voices every generated track. To move "
        "the whole song to another key pass only the key: chords, written lines and sung loops move along.",
        {"bpm": _NUM("Tempo 40-220."),
         "key": _STR("Tonic, e.g. D, F#, Bb."),
         "mode": _STR("major | minor | dorian | mixolydian | phrygian | lydian | harmonic_minor | blues ..."),
         "swing": _NUM("0 = straight, 0.1 = light groove, 0.33 = triplet shuffle, max 0.5."),
         "progression": {"type": "array", "description": "Looping chord progression in order.",
                         "items": {"type": "object",
                                   "properties": {"chord": _STR("Chord symbol: Dm7, Fmaj7, G, Am9, C#m7b5, Bb/D."),
                                                  "bars": _NUM("Length in bars (0.5, 1, 2 ...).")},
                                   "required": ["chord"]}},
         "playing": _BOOL("true = start the transport, false = stop.")}),
    _fn("generate_groove_track",
        "Create or rewrite a track with a built-in, idiomatic pattern that follows the chord progression. "
        "Fastest way to add drums, bass, chords, guitar strumming, piano, arps or a melody. Omit preset to use "
        "the style's signature sound (or keep the current sound of an existing track). Omit style_pattern to get "
        "a pattern that suits the sound (a guitar strums, a piano comps, a pad sustains).",
        {"track_id": _TRACK, "role": _ROLE, "engine": _ENGINE, "preset": _PRESET,
         "new": _BOOL("true = always add a NEW track (a free id is chosen), never rewrite an existing one. Use it "
                      "for 'add another ...' / 'a second guitar'."),
         "style_pattern": _STR("Pattern style from the style catalog, e.g. disco_pad, guitar_strum, piano_pop, house_909."),
         "octave": _INT("Octave shift -2..2 relative to the role's natural register (default 0)."),
         "density": _NUM("0 = sparse, 0.5 = normal, 1 = busy (ghost notes, fills, extra hits)."),
         "length_bars": _INT("Loop length in bars. Omit to match the progression."),
         "variation": _INT("Change it to get a different take of the same style (default 0).")}),
    _fn("compose_midi_notes",
        "Write explicit notes for a track: bespoke melodies, basslines, hooks, counter-melodies, drum fills. "
        "Give notes either as `pattern` (compact, preferred) or as `notes` objects.",
        {"track_id": _TRACK, "role": _ROLE, "engine": _ENGINE, "preset": _PRESET,
         "length_bars": _INT("Loop length in bars (default: enough to fit the notes, min 1)."),
         "pattern": _STR(_PATTERN_DOC),
         "notes": {"type": "array", "description": "Alternative to pattern.",
                   "items": {"type": "object",
                             "properties": {"beat": _NUM("0-based beat from loop start."),
                                            "duration": _NUM("Length in beats."),
                                            "pitch": _STR("Note name (D3) / MIDI number / drum name."),
                                            "velocity": _INT("1-127, default 100.")},
                             "required": ["beat", "pitch"]}},
         "loop_bars": _INT("If the notes describe only the first N bars, repeat them to fill length_bars."),
         "mode": {"type": "string", "enum": ["replace", "add"],
                  "description": "replace (default) rewrites the clip; add layers onto the existing notes."}},
        ["track_id"]),
    _fn("change_instrument_patch",
        "Swap a track's sound or shape it, keeping its notes ('make the pad a Hammond', 'turn the keys into a "
        "nylon guitar', 'brighter bass', 'longer release', 'make it wobble', 'give me a variation of this sound').",
        {"track_id": _TRACK, "engine": _ENGINE, "preset": _PRESET,
         "attack": _NUM("seconds"), "decay": _NUM("seconds"), "sustain": _NUM("0-1"), "release": _NUM("seconds"),
         "cutoff": _NUM("Brightness 0-1."), "resonance": _NUM("0-1"), "detune": _NUM("Unison width / richness 0-1."),
         "params": _STR("Deeper controls of the track's engine as 'key=value, key=value' (see ENGINE CONTROLS), e.g. "
                        "'filter_mode=bp, lfo_cutoff=0.5, lfo_sync=0.5' or 'amp=crunch, damp=0.6' or 'table=vowels, pos=0.7'."),
         "mutate": _NUM("0-1: make a variation of the current sound (0.2 = subtle, 0.5 = clearly different, 1 = wild)."),
         "randomize": _BOOL("true = switch to another sound of the same family (a surprise)."),
         "reset": _BOOL("true = back to the preset as it was designed.")},
        ["track_id"]),
    _fn("set_track_fx",
        "Live sound design on one track (or track_id='all'). Only pass the fields you want to change.",
        {"track_id": _STR("Track id, or 'all' for every track."),
         "lowpass_hz": _NUM("80-20000; lower = darker / filtered."), "highpass_hz": _NUM("20-8000; raise to thin out."),
         "filter_lfo_depth": _NUM("0-1 tempo-synced filter sweep (auto-wah / wobble); needs lowpass_hz below ~4000."),
         "filter_lfo_beats": _NUM("Length of one sweep in beats: 0.25, 0.5, 1, 2, 4, 8."),
         "eq_low_db": _NUM("-12..12 bass shelf."), "eq_high_db": _NUM("-12..12 treble shelf."),
         "phaser_mix": _NUM("0-1"), "phaser_rate_hz": _NUM("0.05-8"),
         "rotary_leslie": _NUM("0-1 Leslie rotary speaker amount."),
         "rotary_speed": {"type": "string", "enum": ["slow", "fast"], "description": "Leslie rotor speed."},
         "chorus_mix": _NUM("0-1"), "drive_db": _NUM("0-24 saturation."),
         "bitcrush": _NUM("0-1 lo-fi crush (bit depth and sample rate)."),
         "tremolo_depth": _NUM("0-1 tempo-synced volume pulse."), "tremolo_beats": _NUM("Pulse length in beats (0.25 = 16ths)."),
         "autopan_depth": _NUM("0-1 tempo-synced left/right movement."),
         "delay_mix": _NUM("0-1"), "delay_beats": _NUM("Delay time in beats: 0.25, 0.5, 0.75 (dotted 8th), 1."),
         "delay_feedback": _NUM("0-0.9: how long the echoes go on."),
         "reverb_mix": _NUM("0-1"), "reverb_room": _NUM("0-1 room size."),
         "compressor_amount": _NUM("0-1"),
         "stereo_width": _NUM("0 = mono, 1 = as is, 2 = extra wide."),
         "sidechain_duck": _NUM("0-1 quarter-note pump (disco/house).")},
        ["track_id"]),
    _fn("mix_and_arrange",
        "Mixer and arrangement moves. Mutes, solos and drops land on the next bar line, levels at once. For "
        "anything gradual ('fade in', 'build up', 'open the filter over 4 bars') use the fade tool instead.",
        {"action": {"type": "string",
                    "enum": ["mute", "unmute", "solo", "unsolo", "remove", "duplicate", "set_gain", "set_pan",
                             "drop_to_bass_and_drums", "bring_all_in", "clear_all"],
                    "description": "What to do."},
         "track_ids": {"type": "array", "items": {"type": "string"},
                       "description": "Tracks to act on (not needed for drop_to_bass_and_drums / bring_all_in / clear_all)."},
         "gain": _NUM("0-1.2 for set_gain (0.8 = default)."), "pan": _NUM("-1 left .. 1 right for set_pan."),
         "for_bars": _INT("Optional: make a mute/solo/drop temporary and restore automatically after this many bars.")},
        ["action"]),
    _fn("transform_notes",
        "Edit the existing notes of a track without rewriting them.",
        {"track_id": _TRACK,
         "operation": {"type": "string",
                       "enum": ["transpose", "octave", "double_time", "half_time", "quantize", "humanize",
                                "reverse", "thin", "velocity_scale", "shift", "clear_range", "set_length",
                                "fit_to_key", "legato", "staccato"],
                       "description": "transpose: amount=semitones. octave: amount=+-octaves. quantize: amount=grid "
                                      "in beats (0.25). humanize/thin: amount 0-1. velocity_scale: amount=factor. "
                                      "shift: amount=beats. clear_range: from_beat..to_beat. set_length: amount=bars."},
         "amount": _NUM("Operation amount (see operation)."),
         "from_beat": _NUM("Range start for clear_range."), "to_beat": _NUM("Range end for clear_range.")},
        ["track_id", "operation"]),
    _fn("get_track_notes",
        "Read a track's notes in compact pattern notation, to inspect or precisely edit them.",
        {"track_id": _TRACK}, ["track_id"]),
    _fn("record_hummed_melody",
        "Record the producer humming / singing / whistling a line and turn it into notes on an instrument. Plays a "
        "1-bar count-in, records `bars` bars, pitch-tracks the take and puts it in key. Every take gets its own "
        "slot (hum_1, hum_2 ...) unless target_track_id names an existing track to record over.",
        {"bars": _INT("Bars to record (1-8)."),
         "target_track_id": _STR("Omit for a new hum slot. Give an existing track id to replace that track's line."),
         "target_preset": _STR("Sound for the line, e.g. soft_lead, steel_guitar, grand_piano, synth_bass."),
         "quantize_grid": _NUM("Rhythmic grid in beats: 0.25 = 16ths (default), 0.5 = 8ths."),
         "snap": {"type": "string", "enum": ["scale", "chromatic", "chords"],
                  "description": "scale = keep it in key (default), chromatic = exactly as sung, chords = pull long notes onto the chords."},
         "strength": _NUM("0-1 how firmly the timing is pulled onto the grid (1 = tight, 0 = as performed).")},
        ["bars"]),
    _fn("reread_hum",
        "Read a hummed (or beatboxed) take again with other settings, without recording again: looser or tighter "
        "timing, another grid, or another pitch snap.",
        {"track_id": _TRACK, "quantize_grid": _NUM("Grid in beats (0.125, 0.25, 0.333 = triplets, 0.5, 1)."),
         "snap": {"type": "string", "enum": ["scale", "chromatic", "chords"], "description": "Pitch snap."},
         "strength": _NUM("0-1 timing correction.")},
        ["track_id"]),
    _fn("record_beatbox",
        "Record the producer beatboxing and turn it into a drum pattern (low sounds = kick, noisy middle = snare, "
        "bright short = hi-hat). 1-bar count-in, then `bars` bars. Each take gets its own slot (beat_1, beat_2 ...).",
        {"bars": _INT("Bars to record (1-8)."), "track_id": _STR("Omit for a new slot; an existing drum track id records over it."),
         "preset": _STR("Drum kit, e.g. 909_drums, live_drums, trap_drums."),
         "quantize_grid": _NUM("Grid in beats, default 0.25."), "strength": _NUM("0-1 timing correction, default 1.")},
        ["bars"]),
    _fn("sample_voice",
        "Turn the producer's voice into an instrument: 1-bar count-in, then they sing ONE long steady note "
        "('aaah'); it becomes a playable sound. Without track_id a new track (voice_1 ...) plays the chords with "
        "it; with the id of an existing track, that track's line is played by the sampled voice.",
        {"track_id": _STR("Omit for a new voice instrument track, or an existing note track to give it the sampled voice."),
         "preset": {"type": "string", "enum": ["my_voice", "voice_choir", "voice_pad", "voice_stab", "voice_bass", "voice_bells"],
                    "description": "How the sample is played (default voice_choir for a new track, my_voice otherwise)."},
         "bars": _INT("Bars to record (default 1).")}),
    _fn("record_vocal_loop",
        "Record a bar-locked vocal (or any mic) loop: 1-bar count-in, then `bars` bars, looped seamlessly. Kept as "
        "audio, separate from hummed lines. Each take gets its own slot (vocal_1, vocal_2 ...).",
        {"bars": _INT("Bars to record (1-16). Not needed with match_loop."),
         "match_loop": _BOOL("true = record exactly as many bars as the loop that is playing (its longest part). Use it for "
                             "'sing over the whole melody', 'as long as the melody / the loop / the beat'."),
         "track_id": _STR("Omit for a new vocal slot; an existing vocal id records over it.")}),
    _fn("transform_vocal",
        "Style a recorded vocal loop (can be called together with record_vocal_loop; it applies as soon as "
        "the take is captured). Choosing a vocal_preset sets the whole look; other fields fine-tune it.",
        {"track_id": _STR("Vocal track id."),
         "vocal_preset": {"type": "string", "enum": list(vocal_fx.PRESETS), "description": "Overall character (see VOCAL CHAINS)."},
         "semitone_shift": _NUM("Pitch shift -12..12."),
         "formant_shift": _NUM("-6..6: negative = bigger/deeper voice, positive = smaller/brighter (more feminine)."),
         "add_harmonies": {"type": "array", "items": {"type": "string"},
                           "description": "In-key harmony voices: third, fifth, low_third, sixth, octave_up, octave_down."},
         "autotune_strength": _NUM("0 = natural, 1 = fully tuned."),
         "retune_speed": _NUM("0 = instant, robotic snap (the hard-tune effect) .. 1 = slow and natural."),
         "tune_to": {"type": "string", "enum": ["scale", "chromatic", "chords"],
                     "description": "What autotune aims at: the key's scale, any semitone, or the current chord."},
         "doubler": _NUM("0-1 double-tracked width."),
         "stutter_beats": _NUM("0 = off, else a rhythmic gate with this step length in beats (0.25, 0.5)."),
         "reverse": _BOOL("Play the take backwards."),
         "harmony": _HARMONY, "voice": _VOICE,
         "humanize": _NUM("0-1 how much vibrato and drift tuning leaves in."),
         "tighten": _NUM("0-1 pull the syllables onto the 16ths (0 = as sung).")},
        ["track_id"]),
    _fn("keep_sung_vocal",
        "Keep singing that is IN THE ATTACHED AUDIO as a vocal loop: their real voice, tuned to the chords, with a "
        "choir. It goes where on the loop they sang it. Also right after, for the recording before this one.",
        {"trim_start_s": _NUM("Where the singing starts, in seconds of the audio. Omit when all of it is sung."),
         "trim_end_s": _NUM("Where it ends. The cut is moved to the nearest gap between words."),
         "track_id": _STR("Omit for a new slot (vocal_1, vocal_2 ...); an existing vocal id replaces that take."),
         "start_beat": _NUM("ONLY when they say where to put it ('on bar 3' = 8). Never to correct the timing: the "
                            "studio knows to the millisecond where it was sung."),
         "loop_bars": _INT("Omit: as long as the loop. A smaller number repeats it more often."),
         "harmony": _HARMONY, "voice": _VOICE,
         "vocal_preset": {"type": "string", "enum": list(vocal_fx.PRESETS), "description": "Only if they ask for a sound."},
         "autotune_strength": _NUM("0 = natural, 1 = fully tuned. Omit for a natural correction.")}),
    _fn("voice_to_notes",
        "Turn a melody that was hummed, sung or whistled, or a beat that was beatboxed, IN THE ATTACHED AUDIO (or the "
        "recording before) into notes on an instrument: exactly what they did, pitch and timing measured by the studio.",
        {"what": {"type": "string", "enum": ["melody", "bass", "chords", "drums"],
                  "description": "chords = every note becomes the top of a chord."},
         "track_id": _STR("Omit for a new slot (hum_1, beat_1 ...); an existing note track's id replaces its part."),
         "preset": _STR("Sound or drum kit, e.g. soft_lead, synth_bass, grand_piano, 909_drums."),
         "from_s": _NUM("Use only the audio from here (seconds), when they also talk."), "to_s": _NUM("... to here."),
         "loop_bars": _INT("Omit: as long as the phrase (1, 2, 4 or 8 bars), repeating."),
         "quantize_grid": _NUM("Grid in beats: 0.25 = 16ths (default), 0.5 = 8ths, 0.333 = 8th triplets, 0.125 = 32nds."),
         "snap": {"type": "string", "enum": ["scale", "chromatic", "chords"], "description": "Pitch snap (default scale)."},
         "strength": _NUM("0-1 timing correction: 1 = on the grid (default), 0 = free, exactly as performed.")},
        ["what"]),
    _fn("rearrange_vocal",
        "Cut a sung loop differently, from the recording that was kept: chop it into a hook, move it, trim it. "
        "Sound changes (tuning, choir, another voice) are transform_vocal.",
        {"track_id": _TRACK,
         "style": {"type": "string", "enum": ["chop", "stutter", "offbeat", "as_sung"],
                   "description": "chop = syllables on a sampler rhythm, stutter = one repeats, offbeat, as_sung = back to the original."},
         "move_beats": _NUM("Later (+) or earlier (-) by this many beats."),
         "start_beat": _NUM("Put its first word on this beat of the loop."),
         "trim_start_s": _NUM("New start in seconds of the recording (see sung_segments_s)."), "trim_end_s": _NUM("New end."),
         "pieces": _STR("Your own chop: 'start-end@beat' in seconds of the recording and beats of the loop, e.g. "
                        "'0.42-0.80@0 0.42-0.80@1 1.9-2.6@2'.")},
        ["track_id"]),
    _fn("scene",
        "Scenes are snapshots of the arrangement: which tracks play and what each one plays (verse, chorus, "
        "breakdown ...). save stores the current state in a slot, launch switches the whole band to it on the "
        "next bar, together with its key and chords. Sounds, effects and levels are shared by all scenes.",
        {"action": {"type": "string", "enum": ["save", "launch", "clear", "rename"], "description": "What to do."},
         "slot": _INT(f"Scene slot 1-{SCENE_SLOTS}. For save you may omit it to use the first free slot."),
         "name": _STR("Name for save / rename, e.g. verse, chorus, drop; or the scene to launch by name."),
         "every_bars": _INT("Launch only: wait for the next multiple of this many bars (1, 2, 4, 8). Omit for the "
                            "producer's own setting.")},
        ["action"]),
    _fn("fade",
        "Moves that take several bars and start on the next bar line: fades, filter moves and build-ups.",
        {"action": {"type": "string", "enum": [*_FADES, "stop"],
                    "description": "fade_in: up from silence (unmutes). fade_out: down to silence, then muted; for the "
                                   "whole mix it ends the song and stops. open_filter / close_filter: the low-pass opens or "
                                   "shuts. filter_sweep: down and back up. build_up: the lows drain out and slam back on the "
                                   "bar after the last one (before a drop). stop: call off what is moving."},
         "track_ids": {"type": "array", "items": {"type": "string"}, "description": "Tracks. Omit for the whole mix."},
         "bars": _INT("How many bars it takes (default 4).")},
        ["action"]),
    _fn("set_loop_length",
        "Make the whole loop N bars long, every part and the chords ('make it 8 bars', 'a 12-bar loop'): shorter "
        "parts repeat, longer ones are cut. For one track only use transform_notes set_length.",
        {"bars": _INT("1-32.")}, ["bars"]),
    _fn("record_performance",
        "Record everything the audience hears, live, to a WAV file (not a take: no microphone).",
        {"action": {"type": "string", "enum": ["start", "stop"], "description": "start or stop."}}, ["action"]),
    _fn("keep_played",
        "Keep what the producer just played on their MIDI keyboard as notes in the loop ('keep that', 'save what I played').",
        {"track_id": _STR("Omit for the track the keyboard is playing."),
         "mode": {"type": "string", "enum": ["add", "replace"], "description": "add to the track's line (default) or replace it."},
         "quantize_grid": _NUM("Grid in beats: 0.25 = 16ths (default), 0 = exactly as played.")}),
    _fn("undo_last_change", "Undo the previous change (or several).",
        {"steps": _INT("How many changes to undo (default 1).")}),
    _fn("redo_change", "Redo the change that was just undone.", {}),
    _fn("export_session", "Bounce the session to files.",
        {"format": {"type": "string", "enum": ["mix", "stems", "midi", "all"],
                    "description": "mix = stereo WAV, stems = one WAV per track, midi = multi-track .mid, all = everything."}}),
]


# ============================================================================== helpers
def norm_id(s: Any) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", str(s or "").strip().lower()).strip("_")
    return s[:24]


def _f(a: dict, key: str, lo: float | None = None, hi: float | None = None) -> float | None:
    v = a.get(key)
    if v is None or isinstance(v, bool):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if v != v:
        return None
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def _i(a: dict, key: str, lo: int | None = None, hi: int | None = None) -> int | None:
    v = _f(a, key, lo, hi)
    return None if v is None else int(round(v))


def _s(a: dict, key: str) -> str | None:
    v = a.get(key)
    return str(v).strip() if isinstance(v, (str, int, float)) and str(v).strip() else None


def _b(a: dict, key: str) -> bool | None:
    v = a.get(key)
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "on", "play", "start")
    return None


def auto_bars(song: SongState, role: str = "chords") -> int:
    n = max(1, math.ceil(song.progression_bars() - 1e-6))
    while n < 4:
        n *= 2
    return min(16, n)


def _role_from(track_id: str, preset: str | None, fallback: str = "chords") -> str:
    t = f"{track_id} {preset or ''}".lower()
    for word, role in (("drum", "drums"), ("kit", "drums"), ("beat", "drums"), ("perc", "percussion"),
                       ("tamb", "percussion"), ("shaker", "percussion"), ("conga", "percussion"),
                       ("bass", "bass"), ("sub", "bass"), ("808", "bass"), ("arp", "arp"), ("pluck", "arp"),
                       ("lead", "melody"), ("melod", "melody"), ("hook", "melody"), ("vox", "vocal"),
                       ("vocal", "vocal"), ("chord", "chords"), ("pad", "chords"), ("organ", "chords"),
                       ("piano", "chords"), ("keys", "chords"), ("string", "chords")):
        if word in t:
            return role
    return fallback


def _default_id(song: SongState, role: str) -> str:
    base = {"melody": "lead", "percussion": "perc", "vocal": "vocal_1"}.get(role, role)
    return base


_ID_WORDS = (("guitar", "guitar"), ("banjo", "banjo"), ("mandolin", "mandolin"), ("ukulele", "ukulele"),
             ("harp", "harp"), ("piano", "piano"), ("grand", "piano"), ("organ", "organ"), ("rhodes", "keys"),
             ("wurli", "keys"), ("clav", "keys"), ("keys", "keys"), ("choir", "choir"), ("string", "strings"),
             ("pizz", "strings"), ("brass", "brass"), ("horn", "brass"), ("flute", "flute"), ("sax", "sax"),
             ("bell", "bells"), ("marimba", "mallets"), ("vib", "mallets"), ("xylo", "mallets"), ("kalimba", "kalimba"),
             ("thumb", "kalimba"), ("handpan", "handpan"), ("pad", "pad"), ("pluck", "pluck"), ("arp", "arp"),
             ("lead", "lead"), ("bass", "bass"), ("sub", "bass"), ("808", "bass"), ("voice", "voice"))


def _id_for(role: str, preset: str | None) -> str:
    """A readable id for a new track, from its sound."""
    if role in ("drums", "percussion"):
        return "drums" if role == "drums" else "perc"
    if role == "bass":
        return "bass"
    p = (preset or "").lower()
    for word, name in _ID_WORDS:
        if word in p:
            return name
    return _default_id(None, role)  # type: ignore[arg-type]


def _unique_id(song: SongState, base: str) -> str:
    base = norm_id(base) or "track"
    if base not in song.tracks:
        return base
    stem = re.sub(r"_\d+$", "", base)
    n = 2
    while f"{stem}_{n}" in song.tracks:
        n += 1
    return f"{stem}_{n}"[:24]


def _slot_id(song: SongState, prefix: str) -> str:
    n = 1
    while f"{prefix}_{n}" in song.tracks:
        n += 1
    return f"{prefix}_{n}"


def _patch_key(p: SynthPatch) -> tuple:
    if p.engine != "sf2":
        return (p.engine, p.preset)
    return (p.engine, p.preset, p.sf2_program, p.sf2_bank or 0, p.sf2_file)


def _sound_key(s: dict) -> tuple:
    if s["engine"] != "sf2":
        return (s["engine"], s["preset"])
    return (s["engine"], s["preset"], s.get("sf2_program"), s.get("sf2_bank") or 0, s.get("sf2_file"))


def sound_name(engine: str, preset: str) -> str:
    e = lib.entry(engine, preset)
    return e["name"] if e else lib.display_name(preset)


def _sound_from_args(a: dict, role: str, existing: Track | None = None) -> dict | None:
    """The sound a call asks for ({engine, preset, sf2_*}), or None when it names none."""
    eng, pre = _s(a, "engine"), _s(a, "preset")
    prog = _i(a, "sf2_program", 0, 127)
    if not eng and not pre and prog is None:
        return None
    if prog is not None and (eng or "sf2").lower() == "sf2":        # an exact SoundFont preset (from the browser)
        bank = _i(a, "sf2_bank", 0, 16383) or 0
        file = _s(a, "sf2_file")
        for s in lib.sounds():
            if (s["engine"] == "sf2" and s.get("sf2_program") == prog and (s.get("sf2_bank") or 0) == bank
                    and (not file or s.get("sf2_file") == file)):
                return {"engine": "sf2", "preset": s["preset"], "sf2_file": s.get("sf2_file"), "sf2_bank": bank,
                        "sf2_program": prog}
    if existing is not None:
        eng = eng or (None if pre else existing.patch.engine)
        pre = pre or existing.patch.preset
    return lib.resolve_sound(eng, pre, role)


def _set_sound(track: Track, sound: dict, keep_mix_fx: bool = True) -> None:
    """Point a track at a new sound: preset defaults, no overrides, and its signature FX."""
    eng, pre = sound["engine"], sound["preset"]
    track.patch = SynthPatch(engine=eng, preset=pre, sf2_program=sound.get("sf2_program"),
                             sf2_bank=sound.get("sf2_bank"), sf2_file=sound.get("sf2_file"),
                             midi_channel=track.patch.midi_channel, **patch_defaults(eng, pre))
    fresh = FXConfig(**default_fx(eng, pre, track.role))
    if keep_mix_fx:
        cur = track.fx
        merged = cur.model_dump()
        for k in _TIMBRE_FX:
            merged[k] = getattr(fresh, k)
        track.fx = FXConfig(**merged)
    else:
        track.fx = fresh


def upsert_track(song: SongState, track_id: str, role: str | None, sound: dict | None = None,
                 fallback: dict | None = None) -> tuple[Track, bool]:
    """Find or create a track; switch its sound if a different one was requested."""
    existing = song.tracks.get(track_id)
    if existing is not None:
        if role in ROLES and role != "vocal" and existing.role != "vocal":
            existing.role = role
        if sound is not None and _sound_key(sound) != _patch_key(existing.patch):
            _set_sound(existing, sound)
        return existing, False
    role = role if role in ROLES else _role_from(track_id, (sound or {}).get("preset"))
    sound = sound or fallback or lib.resolve_sound(None, None, role)
    eng, pre = sound["engine"], sound["preset"]
    track = Track(id=track_id, role=role,
                  patch=SynthPatch(engine=eng, preset=pre, sf2_program=sound.get("sf2_program"),
                                   sf2_bank=sound.get("sf2_bank"), sf2_file=sound.get("sf2_file"),
                                   **patch_defaults(eng, pre)),
                  fx=FXConfig(**default_fx(eng, pre, role)), **default_mix(role))
    song.tracks[track_id] = track
    return track, True


def _find(song: SongState, track_id: Any) -> Track:
    tid = norm_id(track_id)
    if tid in song.tracks:
        return song.tracks[tid]
    for t in song.tracks.values():                    # forgiving lookup: role name or partial id
        if t.role == tid or tid in t.id or t.id in tid:
            return t
    if tid in ("lead", "melody"):
        for t in song.tracks.values():
            if t.role == "melody":
                return t
    raise ToolError(f"no track '{track_id}'. Tracks: {', '.join(song.tracks) or '(none)'}")


def regenerate(song: SongState, track: Track) -> None:
    g = track.gen or {}
    bars = auto_bars(song, track.role) if g.get("auto_bars", True) else track.length_bars
    track.length_bars = bars
    track.notes = grooves.generate(g.get("style", ""), song, track.role, bars, int(g.get("octave", 0)),
                                   float(g.get("density", 0.5)), int(g.get("variation", 0)))


def parse_pitch(tok: Any, drums: bool) -> int | None:
    if isinstance(tok, (int, float)) and not isinstance(tok, bool):
        return int(max(0, min(127, round(tok))))
    s = str(tok).strip().lower()
    if not s:
        return None
    key = s.replace("-", "_").replace(" ", "_")
    if key in DRUM_NAMES:
        return DRUM_NAMES[key]
    if re.fullmatch(r"-?\d+(\.\d+)?", s):
        return int(max(0, min(127, round(float(s)))))
    if re.fullmatch(r"[a-g][#b♯♭]*-?\d?", s):
        return note_to_midi(s)
    return None


def parse_pattern(text: str, drums: bool) -> list[NoteEvent]:
    """'0:D3:0.5:100 1:F3+A3:1' -> NoteEvents. Lenient about separators."""
    out: list[NoteEvent] = []
    for ev in re.split(r"[\s,;|]+", text.strip()):
        if not ev:
            continue
        parts = ev.split(":")
        if len(parts) < 2:
            continue
        try:
            beat = float(parts[0])
        except ValueError:
            continue
        dur = 0.25 if drums else 0.5
        vel = 100
        if len(parts) >= 3:
            try:
                dur = float(parts[2])
            except ValueError:
                pass
        if len(parts) >= 4:
            try:
                vel = int(float(parts[3]))
            except ValueError:
                pass
        for ptok in parts[1].split("+"):
            p = parse_pitch(ptok, drums)
            if p is not None and beat >= 0:
                out.append(NoteEvent(beat=beat, duration=dur, pitch=p, velocity=vel))
    return out


def notes_to_pattern(track: Track, limit: int = 240) -> str:
    drums = track.role in ("drums", "percussion")
    groups: dict[tuple, list[int]] = {}
    for n in sorted(track.notes, key=lambda n: (n.beat, n.pitch)):
        groups.setdefault((n.beat, n.duration, n.velocity), []).append(n.pitch)
    out = []
    for (beat, dur, vel), pitches in list(groups.items())[:limit]:
        names = "+".join(_DRUM_BY_NOTE.get(p, str(p)) if drums else midi_to_name(p) for p in pitches)
        out.append(f"{beat:g}:{names}:{dur:g}:{vel}")
    return " ".join(out)


# ============================================================================== summary for the model
def summarize(song: SongState, extra: dict | None = None) -> dict:
    default_fx_cfg = FXConfig()
    tracks = []
    for t in song.tracks.values():
        fx = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.fx.model_dump().items()
              if v != getattr(default_fx_cfg, k)}
        info: dict[str, Any] = {"id": t.id, "role": t.role, "sound": f"{t.patch.engine}/{t.patch.preset}",
                                "bars": t.length_bars, "gain": round(t.gain, 2)}
        if t.notes:
            ps = [n.pitch for n in t.notes]
            info["notes"] = len(t.notes)
            if t.role not in ("drums", "percussion"):
                info["range"] = f"{midi_to_name(min(ps))}-{midi_to_name(max(ps))}"
        if t.gen:
            info["style"] = t.gen.get("style")
        if t.origin:
            info["from"] = {"hum": "hummed take", "beatbox": "beatboxed take", "sample": "sampled voice"}[t.origin]
        if t.patch.params:
            info["sound_tweaks"] = t.patch.params
        if t.role == "vocal":
            info["recorded"] = bool(t.audio_clip_path or t.raw_clip_path)
            if t.take is not None:
                info["sung_segments_s"] = [list(x) for x in t.take.segments[:24]]
                if len(t.take.pieces) > 1:
                    info["pieces"] = " ".join(f"{p.start_s:.2f}-{p.end_s:.2f}@{p.beat:g}" for p in t.take.pieces[:16])
            if t.vocal:
                info["vocal"] = t.vocal.model_dump()
        if abs(t.pan) > 0.01:
            info["pan"] = round(t.pan, 2)
        if t.muted:
            info["muted"] = True
        if t.solo:
            info["solo"] = True
        if fx:
            info["fx"] = fx
        tracks.append(info)
    out = {"bpm": song.bpm, "key": f"{song.key} {song.mode}", "swing": round(song.swing, 2),
           "playing": song.playing,
           "progression": " | ".join(f"{s.chord}({s.bars:g})" for s in song.progression) or "(none yet)",
           "tracks": tracks}
    if song.scenes:
        out["scenes"] = {k: v.name for k, v in sorted(song.scenes.items())}
        out["scene_now"] = song.scene
    if extra:
        out.update(extra)
    return out


# ============================================================================== executor
@dataclass
class Ctx:
    song: SongState
    studio: Any
    dirty: bool = False
    post: list[Callable[[], None]] = field(default_factory=list)
    on_bar: bool = False                  # mutes, levels and effects of this batch land on the bar line too
    fades: list[Fade] = field(default_factory=list)    # moves over several bars, from that bar line on


def t_set_session(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    said = []
    harmony = False
    new_chords = bool(a.get("progression"))
    old_root = pitch_class(song.key)
    bpm = _f(a, "bpm", 40, 220)
    if bpm is not None and abs(bpm - song.bpm) > 1e-6:
        song.bpm = bpm
        said.append(f"{bpm:g} BPM")
    key = _s(a, "key")
    mode = _s(a, "mode")
    if key:
        m = re.match(r"^\s*([A-Ga-g])([#b♯♭]?)\s*(.*)$", key)
        if m:
            rest = m.group(3).strip().lower()
            new_key = m.group(1).upper() + m.group(2).replace("♯", "#").replace("♭", "b")
            if not mode and rest:
                mode = "minor" if rest in ("m", "min", "minor") else rest
            if new_key != song.key:
                song.key = new_key
                harmony = True
    if mode:
        nm = normalize_mode(mode)
        if nm != song.mode:
            song.mode = nm
            harmony = True
    if key or mode:
        said.append(f"{song.key} {song.mode}")
    swing = _f(a, "swing", 0.0, 0.5)
    if swing is not None:
        song.swing = swing
        said.append(f"swing {swing:g}")
    prog = a.get("progression")
    if isinstance(prog, str):
        prog = [p for p in re.split(r"[\s,|\-–>]+", prog) if p]
    if isinstance(prog, list) and prog:
        slots = []
        for item in prog:
            if isinstance(item, dict):
                chord, bars = item.get("chord") or item.get("name"), item.get("bars", 1)
            else:
                m = re.match(r"^\s*([^:x*\s]+)\s*(?:[:x*]\s*([\d.]+))?\s*$", str(item))
                chord, bars = (m.group(1), m.group(2) or 1) if m else (None, 1)
            if chord:
                try:
                    slots.append(ChordSlot(chord=str(chord).strip(), bars=float(bars or 1)))
                except (TypeError, ValueError):
                    slots.append(ChordSlot(chord=str(chord).strip(), bars=1.0))
        if slots and [s.model_dump() for s in slots] != [s.model_dump() for s in song.progression]:
            song.progression = slots
            harmony = new_chords = True
            said.append("chords " + " ".join(f"{s.chord}" for s in slots))
    playing = _b(a, "playing")
    if playing is not None and playing != song.playing:
        song.playing = playing
        said.append("playing" if playing else "stopped")
    if harmony:
        regen, moved = [], []
        # only the key was given: the whole song moves, chords, written lines and sung loops alike
        shift = 0 if new_chords else (pitch_class(song.key) - old_root + 6) % 12 - 6
        if shift and song.progression:
            song.progression = [ChordSlot(chord=transpose_chord(c.chord, shift, song.key, song.mode), bars=c.bars)
                                for c in song.progression]
            said.append("chords " + " ".join(c.chord for c in song.progression))
        for t in song.tracks.values():
            if t.patch.engine == "audio_loop":
                if shift and t.raw_clip_path:
                    t.transpose = (t.transpose + shift + 6) % 12 - 6
                    moved.append(t.id)
                continue
            if t.role in ("drums", "percussion", "vocal"):
                continue
            if t.gen:
                regenerate(song, t)
                regen.append(t.id)
            elif shift and t.notes:
                t.notes = [NoteEvent(beat=n.beat, duration=n.duration, pitch=n.pitch + shift, velocity=n.velocity)
                           for n in t.notes]
                moved.append(t.id)
        if regen:
            said.append("re-voiced " + ", ".join(regen))
        if moved:
            said.append(f"transposed {', '.join(moved)} by {shift:+d}")
    if not said:
        return "session unchanged"
    ctx.dirty = True
    return "session: " + "; ".join(said)


def t_generate(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    role_arg = _s(a, "role")
    role_arg = role_arg if role_arg in ROLES and role_arg != "vocal" else None
    new = _b(a, "new") is True
    tid = norm_id(a.get("track_id"))
    existing = song.tracks.get(tid) if (tid and not new) else None
    if existing is not None and existing.patch.engine == "audio_loop":
        raise ToolError(f"'{tid}' is a recorded voice loop. Use another track id for a pattern.")
    style = grooves.find_style(_s(a, "style_pattern"))
    hint = (grooves.STYLE_INFO[style][0] if style else None) or role_arg or (existing.role if existing else None)
    sound = _sound_from_args(a, hint or "chords")
    if style is None:                                     # no (known) style: one that suits the sound
        if sound is not None:
            eng, pre = sound["engine"], sound["preset"]
        elif existing is not None:
            eng, pre = existing.patch.engine, existing.patch.preset
        else:
            eng = pre = None
        ent = lib.entry(eng, pre) if pre else None
        role = role_arg or (existing.role if existing is not None else None) or (ent["role"] if ent else None) or "chords"
        if role == "vocal":
            role = "melody"
        style = grooves.style_for(role, eng or "", pre, (ent or {}).get("cat", "")) if pre else grooves.resolve_style(None, role)
    srole, seng, spre = grooves.STYLE_INFO[style]
    if new:
        tid = _unique_id(song, tid or _id_for(srole, (sound or {}).get("preset") or spre))
    elif not tid:
        tid = _default_id(song, srole)
    track, created = upsert_track(song, tid, srole, sound, fallback=lib.resolve_sound(seng, spre, srole))
    track.role = srole
    track.origin = "sample" if track.patch.engine == "voice_sampler" and track.origin == "sample" else ""
    track.hum = None
    bars = _i(a, "length_bars", 1, 32)
    old = track.gen or {}
    gen = {"style": style, "octave": _i(a, "octave", -2, 2) or 0,
           "density": _f(a, "density", 0.0, 1.0) if _f(a, "density") is not None else 0.5,
           "variation": _i(a, "variation", 0, 9999) or 0,
           "auto_bars": bars is None and bool(old.get("auto_bars", True))}
    track.gen = gen
    if bars is not None:
        track.length_bars = bars
    regenerate(song, track)
    ctx.dirty = True
    return (f"{'created' if created else 'rewrote'} '{tid}' ({track.role}, {sound_name(track.patch.engine, track.patch.preset)}"
            f" = {track.patch.engine}/{track.patch.preset}) with {style}: {len(track.notes)} notes over {track.length_bars} bars")


def t_compose(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    tid = norm_id(a.get("track_id"))
    if not tid:
        raise ToolError("track_id is required")
    role_arg = _s(a, "role")
    role_arg = role_arg if role_arg in ROLES and role_arg != "vocal" else None
    cur = song.tracks.get(tid)
    if cur is not None and cur.patch.engine == "audio_loop":
        raise ToolError(f"'{tid}' is a recorded voice loop. Use another track id for notes.")
    hint = role_arg or (cur.role if cur is not None else _role_from(tid, _s(a, "preset")))
    track, created = upsert_track(song, tid, role_arg, _sound_from_args(a, hint, cur))
    drums = track.role in ("drums", "percussion")
    notes: list[NoteEvent] = []
    if isinstance(a.get("pattern"), str) and a["pattern"].strip():
        notes += parse_pattern(a["pattern"], drums)
    raw = a.get("notes")
    if isinstance(raw, str) and raw.strip():
        notes += parse_pattern(raw, drums)
    elif isinstance(raw, list):
        for n in raw:
            if not isinstance(n, dict):
                continue
            p = parse_pitch(n.get("pitch", n.get("pitch_name_or_midi", n.get("note"))), drums)
            beat = _f(n, "beat")
            if p is None or beat is None or beat < 0:
                continue
            notes.append(NoteEvent(beat=beat, duration=_f(n, "duration", 0.03, 64) or (0.25 if drums else 0.5),
                                   pitch=p, velocity=_i(n, "velocity", 1, 127) or 100))
    if not notes:
        raise ToolError("no valid notes. Use pattern like '0:D3:0.5 1:F3:0.5' (beat:pitch:duration).")
    span_bars = max(1, math.ceil((max(n.beat for n in notes) + 1e-6) / 4.0 + 1e-9))
    if max(n.beat for n in notes) % 4 == 0 and max(n.beat for n in notes) >= span_bars * 4:
        span_bars += 1
    loop_bars = _i(a, "loop_bars", 1, 32)
    length = _i(a, "length_bars", 1, 32)
    mode = (_s(a, "mode") or "replace").lower()
    if length is None:
        length = max(span_bars, loop_bars or 1) if (mode == "replace" or created) else max(track.length_bars, span_bars)
    if loop_bars and loop_bars < length:
        base = [n for n in notes if n.beat < loop_bars * 4]
        notes = [NoteEvent(beat=n.beat + k * loop_bars * 4, duration=n.duration, pitch=n.pitch, velocity=n.velocity)
                 for k in range(math.ceil(length / loop_bars)) for n in base]
    notes = [n for n in notes if n.beat < length * 4]
    if mode == "add" and not created:
        notes = [n for n in track.notes if n.beat < length * 4] + notes
    track.notes = sorted(notes, key=lambda n: (n.beat, n.pitch))
    track.length_bars = length
    track.gen = None
    if track.origin in ("hum", "beatbox") and mode != "add":
        track.origin, track.hum = "", None
    ctx.dirty = True
    return (f"{'created' if created else 'updated'} '{tid}' ({track.role}, {track.patch.engine}/{track.patch.preset}): "
            f"{len(track.notes)} notes over {length} bars")


_PARAM_ALIASES = {"filter": "filter_mode", "filter_type": "filter_mode", "wavetable": "table", "position": "pos",
                  "lfo_filter": "lfo_cutoff", "wobble": "lfo_cutoff", "vibrato": "vib_cents", "palm_mute": "damp",
                  "voices_unison": "unison", "filter_env": "fenv_oct", "amp_gain": "gain", "osc": "osc1", "wave": "osc1"}


def _params_arg(v: Any) -> dict:
    """'filter=bp, lfo_rate=4' or a dict -> {key: bool | number | str}."""
    if isinstance(v, dict):
        items = list(v.items())
    elif isinstance(v, str):
        items = []
        for part in re.split(r"[,;\n]+", v):
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_ ]*?)\s*[=:]\s*(.+?)\s*$", part)
            if m:
                items.append((m.group(1), m.group(2)))
    else:
        return {}
    out: dict = {}
    for k, val in items[:48]:
        k = norm_id(k)
        k = _PARAM_ALIASES.get(k, k)
        if not k:
            continue
        if isinstance(val, str):
            t = val.strip().strip("'\"").lower()
            if t in ("true", "on", "yes"):
                val = True
            elif t in ("false", "off", "no"):
                val = False
            else:
                try:
                    val = float(t)
                except ValueError:
                    val = t.replace(" ", "_")[:48]
        if isinstance(val, (bool, int, float, str)):
            out[k] = val
    return out


def _param_keys(engine: str) -> list[str]:
    return [s["key"] for e in lib.engine_info() if e["id"] == engine for s in e["params"]]


def t_patch(ctx: Ctx, a: dict) -> str:
    track = _find(ctx.song, a.get("track_id"))
    if track.patch.engine == "audio_loop":
        raise ToolError("recorded voice loops have no instrument; use transform_vocal or set_track_fx")
    said = []
    if _b(a, "randomize"):
        cur = lib.entry(track.patch.engine, track.patch.preset)
        pick = lib.random_sound(like=cur, role=track.role, exclude=f"{track.patch.engine}/{track.patch.preset}")
        if pick is not None:
            _set_sound(track, pick)
            said.append(f"sound -> {pick['name']} ({pick['id']})")
    else:
        sound = _sound_from_args(a, track.role, track)
        if sound is not None and _sound_key(sound) != _patch_key(track.patch):
            if sound["engine"] == "voice_sampler" and not track.sample_path:
                donor = next((t for t in reversed(list(ctx.song.tracks.values())) if t.sample_path), None)
                if donor is None:
                    raise ToolError("there is no sampled voice yet. Use sample_voice first (the producer sings one long note).")
                track.sample_path, track.sample_root = donor.sample_path, donor.sample_root
            _set_sound(track, sound)
            said.append(f"sound -> {sound_name(sound['engine'], sound['preset'])} ({sound['engine']}/{sound['preset']})")
    if _b(a, "reset"):
        p = track.patch
        track.patch = SynthPatch(engine=p.engine, preset=p.preset, sf2_program=p.sf2_program, sf2_bank=p.sf2_bank,
                                 sf2_file=p.sf2_file, midi_channel=p.midi_channel, **patch_defaults(p.engine, p.preset))
        said.append("back to the preset")
    updates = {k: _f(a, k) for k in PATCH_FIELDS if _f(a, k) is not None}
    given = _params_arg(a.get("params"))
    amount = 0.35 if a.get("mutate") is True else _f(a, "mutate", 0.0, 1.0)
    params = dict(track.patch.params)
    if amount:
        std, params = lib.mutate(track.patch, amount, random.Random())
        updates = {**std, **updates}
        said.append(f"variation ({amount:g})")
    unknown: list[str] = []
    if given:
        valid = _param_keys(track.patch.engine)
        unknown = [k for k in given if k not in valid]
        params.update({k: v for k, v in given.items() if k in valid})
    if updates or given or amount:
        cleaned = lib.clean_params(track.patch.engine, track.patch.preset, params)
        track.patch = SynthPatch(**{**track.patch.model_dump(), **updates, "params": cleaned})
        view = lib.patch_view(track.patch)
        shown = [f"{k}={getattr(track.patch, k):g}" for k in updates if not amount]
        shown += [f"{k}={view.get(k, given[k])}" for k in given if k not in unknown]
        if shown:
            said.append(", ".join(shown))
    if unknown:
        valid = _param_keys(track.patch.engine)
        note = f"ignored {', '.join(unknown)}: " + (f"{track.patch.engine} has {', '.join(valid)}" if valid
                                                    else f"{track.patch.engine} has no deeper controls; use set_track_fx")
        if not said:
            raise ToolError(note)
        said.append(note)
    if not said:
        return f"'{track.id}' unchanged ({track.patch.engine}/{track.patch.preset})"
    ctx.dirty = True
    return f"'{track.id}': " + "; ".join(said) + " (notes kept)"


def t_fx(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    tid = norm_id(a.get("track_id"))
    targets = list(song.tracks.values()) if tid in ("all", "master", "everything", "") else [_find(song, tid)]
    if not targets:
        raise ToolError("there are no tracks yet")
    updates: dict[str, Any] = {}
    for k in FX_FIELDS:
        if k == "rotary_speed":
            v = _s(a, k)
            if v:
                updates[k] = "fast" if v.lower().startswith("f") else "slow"
        elif _f(a, k) is not None:
            updates[k] = _f(a, k)
    if not updates:
        raise ToolError("no FX fields given")
    for t in targets:
        t.fx = FXConfig(**{**t.fx.model_dump(), **updates})
    ctx.dirty = True
    shown = targets[0].fx
    return f"fx on {', '.join(t.id for t in targets)}: " + ", ".join(
        f"{k}={getattr(shown, k) if isinstance(getattr(shown, k), str) else format(getattr(shown, k), 'g')}" for k in updates)


_ON_BAR = ("mute", "unmute", "solo", "unsolo", "drop_to_bass_and_drums", "bring_all_in")


def t_mix(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    action = (_s(a, "action") or "").lower()
    ids = a.get("track_ids") or a.get("track_id") or []
    if isinstance(ids, str):
        ids = [x for x in re.split(r"[\s,]+", ids) if x]
    for_bars = _i(a, "for_bars", 1, 64)
    before = {t.id: (t.muted, t.solo) for t in song.tracks.values()}

    def targets() -> list[Track]:
        if not ids:
            raise ToolError(f"{action} needs track_ids. Tracks: {', '.join(song.tracks) or '(none)'}")
        if any(norm_id(i) in ("all", "everything") for i in ids):
            return list(song.tracks.values())
        return [_find(song, i) for i in ids]

    if action == "mute":
        ts = targets()
        for t in ts:
            t.muted = True
        msg = "muted " + ", ".join(t.id for t in ts)
    elif action == "unmute":
        ts = targets()
        for t in ts:
            t.muted = False
        msg = "unmuted " + ", ".join(t.id for t in ts)
    elif action == "solo":
        ts = targets()
        for t in song.tracks.values():
            t.solo = False
        for t in ts:
            t.solo = True
        msg = "solo " + ", ".join(t.id for t in ts)
    elif action == "unsolo":
        for t in song.tracks.values():
            t.solo = False
        msg = "solo cleared"
    elif action == "remove":
        ts = targets()
        for t in ts:
            song.tracks.pop(t.id, None)
        msg = "removed " + ", ".join(t.id for t in ts)
    elif action == "duplicate":
        made = []
        for t in targets():
            nid = _unique_id(song, re.sub(r"_\d+$", "", t.id) + "_2")
            c = t.model_copy(deep=True)
            c.id, c.solo = nid, False
            song.tracks[nid] = c
            made.append(f"{t.id} -> {nid}")
        msg = "duplicated " + ", ".join(made)
    elif action == "set_gain":
        g = _f(a, "gain", 0.0, 1.5)
        if g is None:
            raise ToolError("set_gain needs gain")
        ts = targets()
        for t in ts:
            t.gain = g
        msg = f"gain {g:g} on " + ", ".join(t.id for t in ts)
    elif action == "set_pan":
        p = _f(a, "pan", -1.0, 1.0)
        if p is None:
            raise ToolError("set_pan needs pan")
        ts = targets()
        for t in ts:
            t.pan = p
        msg = f"pan {p:g} on " + ", ".join(t.id for t in ts)
    elif action == "drop_to_bass_and_drums":
        for t in song.tracks.values():
            t.solo = False
            t.muted = t.role not in ("bass", "drums")
        msg = "dropped to bass and drums"
    elif action == "bring_all_in":
        for t in song.tracks.values():
            t.muted = False
            t.solo = False
        msg = "everything back in"
    elif action == "clear_all":
        song.tracks.clear()
        msg = "removed all tracks"
    else:
        raise ToolError(f"unknown action '{action}'")
    ctx.dirty = True
    ctx.on_bar = ctx.on_bar or action in _ON_BAR
    if for_bars and action in ("mute", "solo", "drop_to_bass_and_drums", "unmute"):
        changed = {t.id: (before[t.id], (t.muted, t.solo)) for t in song.tracks.values()
                   if t.id in before and before[t.id] != (t.muted, t.solo)}
        studio = ctx.studio
        ctx.post.append(lambda: studio.restore_mix_after(for_bars, changed))
        msg += f" for {for_bars} bars, then it comes back"
    return msg


def resized(notes: list[NoteEvent], old_bars: int, bars: int) -> list[NoteEvent]:
    """A loop at another length: repeated to fill more bars, cut to fit fewer."""
    total = old_bars * 4.0
    if bars > old_bars:
        notes = [n.model_copy(update={"beat": round(n.beat + k * total, 4)}) if k else n
                 for k in range(math.ceil(bars / old_bars)) for n in notes]
    end = bars * 4.0
    return [n if n.beat + n.duration <= end else n.model_copy(update={"duration": max(0.02, end - n.beat)})
            for n in notes if n.beat < end]


def t_transform(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    track = _find(song, a.get("track_id"))
    op = (_s(a, "operation") or "").lower()
    amt = _f(a, "amount")
    notes = list(track.notes)
    total = track.length_bars * 4.0
    drums = track.role in ("drums", "percussion")

    def mk(n: NoteEvent, **kw) -> NoteEvent:
        d = n.model_dump()
        d.update(kw)
        return NoteEvent(**d)

    if op == "set_length":
        bars = int(max(1, min(32, round(amt or track.length_bars))))
        notes = resized(notes, track.length_bars, bars)
        track.length_bars = bars
        if track.gen:
            track.gen["auto_bars"] = False
        msg = f"length {bars} bars"
    elif not notes:
        raise ToolError(f"'{track.id}' has no notes to transform")
    elif op in ("transpose", "octave"):
        if drums:
            raise ToolError("drum tracks cannot be transposed")
        semis = int(round((amt if amt is not None else 1) * (12 if op == "octave" else 1)))
        notes = [mk(n, pitch=max(0, min(127, n.pitch + semis))) for n in notes]
        if track.gen and op == "octave":
            track.gen["octave"] = int(track.gen.get("octave", 0)) + int(round(amt or 1))
        elif track.gen:
            track.gen = None
        msg = f"transposed {semis:+d} semitones"
    elif op == "double_time":
        half = [mk(n, beat=n.beat / 2, duration=max(0.05, n.duration / 2)) for n in notes]
        notes = half + [mk(n, beat=n.beat + total / 2) for n in half]
        track.gen = None
        msg = "double time"
    elif op == "half_time":
        notes = [mk(n, beat=n.beat * 2, duration=n.duration * 2) for n in notes if n.beat * 2 < total]
        track.gen = None
        msg = "half time"
    elif op == "quantize":
        g = amt if amt and amt > 0 else 0.25
        notes = [mk(n, beat=(round(n.beat / g) * g) % total) for n in notes]
        msg = f"quantized to {g:g} beats"
    elif op == "humanize":
        import random
        rng = random.Random(len(notes))
        k = max(0.0, min(1.0, amt if amt is not None else 0.4))
        notes = [mk(n, beat=max(0.0, min(total - 0.01, n.beat + rng.uniform(-0.03, 0.03) * k)),
                    velocity=max(1, min(127, int(n.velocity + rng.uniform(-18, 18) * k)))) for n in notes]
        msg = "humanized"
    elif op == "reverse":
        notes = [mk(n, beat=max(0.0, total - n.beat - n.duration)) for n in notes]
        track.gen = None
        msg = "reversed"
    elif op == "thin":
        import random
        rng = random.Random(7)
        k = max(0.0, min(0.95, amt if amt is not None else 0.4))
        notes = [n for n in notes if (n.beat % 1.0) < 1e-6 or rng.random() > k]
        track.gen = None
        msg = f"thinned to {len(notes)} notes"
    elif op == "velocity_scale":
        k = amt if amt is not None else 0.8
        notes = [mk(n, velocity=max(1, min(127, int(round(n.velocity * k))))) for n in notes]
        msg = f"velocity x{k:g}"
    elif op == "shift":
        s = amt or 0.0
        notes = [mk(n, beat=(n.beat + s) % total) for n in notes]
        track.gen = None
        msg = f"shifted {s:+g} beats"
    elif op == "clear_range":
        lo = _f(a, "from_beat") or 0.0
        hi = _f(a, "to_beat")
        hi = total if hi is None else hi
        notes = [n for n in notes if not (lo <= n.beat < hi)]
        track.gen = None
        msg = f"cleared beats {lo:g}-{hi:g}"
    elif op == "fit_to_key":
        if drums:
            raise ToolError("drum tracks have no key")
        notes = [mk(n, pitch=snap_to_scale(n.pitch, song.key, song.mode)) for n in notes]
        msg = f"snapped to {song.key} {song.mode}"
    elif op == "legato":
        order = sorted(notes, key=lambda n: n.beat)
        starts = sorted({n.beat for n in order})
        nxt = {b: (starts[i + 1] if i + 1 < len(starts) else total) for i, b in enumerate(starts)}
        notes = [mk(n, duration=max(0.05, nxt[n.beat] - n.beat)) for n in order]
        msg = "legato"
    elif op == "staccato":
        notes = [mk(n, duration=max(0.05, min(n.duration, 0.25) * 0.5)) for n in notes]
        msg = "staccato"
    else:
        raise ToolError(f"unknown operation '{op}'")
    track.notes = sorted(notes, key=lambda n: (n.beat, n.pitch))
    ctx.dirty = True
    return f"'{track.id}': {msg} ({len(track.notes)} notes)"


def t_get_notes(ctx: Ctx, a: dict) -> str:
    track = _find(ctx.song, a.get("track_id"))
    if not track.notes:
        return f"'{track.id}' has no notes ({track.length_bars} bars)"
    return f"'{track.id}' {track.length_bars} bars: {notes_to_pattern(track)}"


_HUM_SOUNDS = ("soft_lead", "wave_flute", "vox_lead", "thumb_piano", "whistle_lead", "vibraphone", "nylon_guitar",
               "reed_lead")
_SNAPS = ("scale", "chromatic", "chords")


def _mic(ctx: Ctx) -> None:
    problem = ctx.studio.mic_problem()
    if problem:
        raise ToolError(problem)


def _hum_cfg(track: Track, a: dict, default_grid: float = 0.25) -> HumConfig:
    cur = track.hum or HumConfig(grid=default_grid)
    snap = (_s(a, "snap") or cur.snap).lower()
    strength = _f(a, "strength", 0.0, 1.0)
    return HumConfig(grid=_f(a, "quantize_grid", 0.0625, 1.0) or cur.grid, snap=snap if snap in _SNAPS else cur.snap,
                     strength=cur.strength if strength is None else strength, start_beat=cur.start_beat)


def t_record_hum(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    bars = _i(a, "bars", 1, 8) or 2
    tid = norm_id(a.get("target_track_id") or a.get("track_id"))
    preset = _s(a, "target_preset") or _s(a, "preset")
    _mic(ctx)
    track = song.tracks.get(tid) if tid else None
    if track is not None and (track.patch.engine == "audio_loop" or track.role in ("drums", "percussion")):
        raise ToolError(f"'{tid}' cannot hold a hummed line. Omit target_track_id for a new hum slot.")
    if track is None:
        tid = tid or _slot_id(song, "hum")
        role = _role_from(tid, preset, "melody")
        taken = sum(1 for t in song.tracks.values() if t.origin == "hum")
        sound = lib.resolve_sound(None, preset or _HUM_SOUNDS[taken % len(_HUM_SOUNDS)], role)
        track, _ = upsert_track(song, tid, role, sound)
        track.length_bars = bars
    elif preset:
        sound = lib.resolve_sound(None, preset, track.role)
        if _sound_key(sound) != _patch_key(track.patch):
            _set_sound(track, sound)
    track.hum = _hum_cfg(track, a)
    if not track.notes:
        track.origin = "hum"
    studio = ctx.studio
    ctx.dirty = True
    ctx.post.append(lambda: studio.start_recording("hum_capture", bars, tid))
    return (f"armed: 1-bar count-in, then hum {bars} bars -> notes on '{tid}' "
            f"({sound_name(track.patch.engine, track.patch.preset)})")


def t_reread(ctx: Ctx, a: dict) -> str:
    track = _find(ctx.song, a.get("track_id"))
    if track.origin not in ("hum", "beatbox") or not track.raw_clip_path:
        raise ToolError(f"'{track.id}' has no recorded take to read again (only hummed and beatboxed tracks keep one)")
    track.hum = _hum_cfg(track, a)
    notes = ctx.studio.read_take(track, ctx.song)
    if not notes:
        raise ToolError("found no notes in that take with these settings")
    track.notes = notes
    track.gen = None
    ctx.dirty = True
    h = track.hum
    return (f"'{track.id}' read again: {len(notes)} notes, grid {h.grid:g}, timing {h.strength:g}"
            + ("" if track.origin == "beatbox" else f", pitch snapped to {h.snap}"))


def t_record_beatbox(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    bars = _i(a, "bars", 1, 8) or 2
    tid = norm_id(a.get("track_id"))
    kit = _s(a, "preset") or _s(a, "kit")
    _mic(ctx)
    track = song.tracks.get(tid) if tid else None
    if track is not None and track.role not in ("drums", "percussion"):
        raise ToolError(f"'{tid}' is not a drum track. Omit track_id for a new beatbox slot.")
    if track is None:
        tid = tid or _slot_id(song, "beat")
        base = next((t for t in song.tracks.values() if t.role == "drums" and t.patch.engine != "audio_loop"), None)
        if kit:
            sound = lib.resolve_sound(None, kit, "drums")
        elif base is not None:
            p = base.patch
            sound = {"engine": p.engine, "preset": p.preset, "sf2_file": p.sf2_file, "sf2_bank": p.sf2_bank,
                     "sf2_program": p.sf2_program}
        else:
            sound = lib.resolve_sound("drum_synth", "live_drums", "drums")
        track, _ = upsert_track(song, tid, "drums", sound)
        track.length_bars = bars
    elif kit:
        sound = lib.resolve_sound(None, kit, "drums")
        if _sound_key(sound) != _patch_key(track.patch):
            _set_sound(track, sound)
    track.hum = _hum_cfg(track, a)
    if not track.notes:
        track.origin = "beatbox"
    studio = ctx.studio
    ctx.dirty = True
    ctx.post.append(lambda: studio.start_recording("beatbox_capture", bars, tid))
    return f"armed: 1-bar count-in, then beatbox {bars} bars -> drums on '{tid}' ({sound_name(track.patch.engine, track.patch.preset)})"


def t_sample_voice(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    bars = _i(a, "bars", 1, 4) or 1
    tid = norm_id(a.get("track_id"))
    _mic(ctx)
    track = song.tracks.get(tid) if tid else None
    if track is not None and (track.patch.engine == "audio_loop" or track.role in ("drums", "percussion")):
        raise ToolError(f"'{tid}' cannot play a sampled voice. Omit track_id for a new voice instrument.")
    voices = lib.catalog().get("voice_sampler", [])
    want = norm_id(_s(a, "preset") or "")
    preset = want if want in voices else ("voice_choir" if track is None else "my_voice")
    if track is None:
        tid = tid or _slot_id(song, "voice")
        track = Track(id=tid, role="chords", origin="sample",
                      patch=SynthPatch(engine="voice_sampler", preset=preset, **patch_defaults("voice_sampler", preset)),
                      fx=FXConfig(**default_fx("voice_sampler", preset, "chords")), **default_mix("chords"))
        track.gen = {"style": "sustained_pad", "octave": 0, "density": 0.5, "variation": 0, "auto_bars": True}
        song.tracks[tid] = track
        regenerate(song, track)
        ctx.dirty = True
        what = f"a new track '{tid}' sings the chords with it"
    else:
        what = f"'{tid}' will be played by it"
    studio = ctx.studio
    ctx.post.append(lambda: studio.start_recording("sample_capture", bars, tid, sample_preset=preset))
    return f"armed: 1-bar count-in, then sing ONE long steady note for {bars} bar{'s' if bars > 1 else ''}; {what}"


MAX_VOCAL_BARS = 16


def heard_tracks(song: SongState, exclude_id: str = "") -> list[Track]:
    """The parts that sound right now: with notes or audio, not muted, soloed if anything is."""
    heard = [t for t in song.tracks.values() if t.id != exclude_id and (t.notes or t.audio_clip_path) and not t.muted]
    return [t for t in heard if t.solo] or heard


def loop_bars(song: SongState, exclude_id: str = "", cap: int = MAX_VOCAL_BARS) -> int:
    """How long the loop that is playing is, in bars: the point where every part you hear is back
    at its start, which is the longest part when the lengths are 1, 2, 4, 8 and 16. Odd mixes that
    only line up after more than `cap` bars count as their longest part. 0 = nothing is playing."""
    lengths = [max(1, int(t.length_bars)) for t in heard_tracks(song, exclude_id)]
    if not lengths:
        return 0
    cycle = math.lcm(*lengths)
    return cycle if cycle <= cap else min(cap, max(lengths))


def t_record_vocal(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    tid = norm_id(a.get("track_id")) or _slot_id(song, "vocal")
    bars = _i(a, "bars", 1, MAX_VOCAL_BARS)
    how = ""
    if _b(a, "match_loop"):
        found = loop_bars(song, tid)
        bars = found or bars
        how = " (as long as the loop that is playing)" if found else " (nothing is playing to match)"
    bars = bars or 4
    _mic(ctx)
    track = song.tracks.get(tid)
    if track is not None and track.patch.engine != "audio_loop":
        raise ToolError(f"'{tid}' is an instrument track. Omit track_id for a new vocal slot.")
    if track is None:
        track = Track(id=tid, role="vocal", patch=SynthPatch(engine="audio_loop", preset="vocal"),
                      fx=FXConfig(**default_fx("audio_loop", "vocal", "vocal")), **default_mix("vocal"))
        song.tracks[tid] = track
        track.length_bars = bars
    studio = ctx.studio
    ctx.dirty = True
    ctx.post.append(lambda: studio.start_recording("vocal_record", bars, tid))
    return f"armed: 1-bar count-in, then recording {bars} bars{how} to '{tid}'"


_HARMONY_WORDS = {"third": "third", "3rd": "third", "thirds": "third", "fifth": "fifth", "5th": "fifth",
                  "fifths": "fifth", "low_third": "low_third", "third_below": "low_third", "sixth": "sixth",
                  "6th": "sixth", "octave": "octave_up", "octave_up": "octave_up", "high_octave": "octave_up",
                  "octave_down": "octave_down", "low_octave": "octave_down", "sub": "octave_down"}


# singing nobody has asked a sound for: corrected like in a studio, on the chords, with a choir
FRESH_VOCAL = {"vocal_preset": "soft_tune", "autotune_strength": 0.7, "retune_speed": 0.2, "humanize": 0.5, "tune_to": "chords",
               "harmony": "lush"}


def _vocal(song: SongState, track_id: Any) -> Track:
    tid = norm_id(track_id)
    track = song.tracks.get(tid) if tid else None
    if track is None or track.patch.engine != "audio_loop":
        vocals = [t for t in song.tracks.values() if t.patch.engine == "audio_loop"]
        track = next((t for t in vocals if tid and (tid in t.id or t.id in tid)), vocals[-1] if vocals else None)
    if track is None:
        raise ToolError("no vocal track yet. Record one first with record_vocal_loop.")
    return track


def _style(cfg: dict, a: dict) -> VocalConfig:
    """The settings of a vocal with what a tool call asks for on top."""
    cfg = dict(cfg)
    preset = _s(a, "vocal_preset")
    if preset:
        pid = vocal_fx.match_preset(preset)
        cfg.update(vocal_fx.preset_defaults(pid))        # a preset is a whole look; fields below fine-tune it
        cfg["vocal_preset"] = pid
    for k, lo, hi in (("semitone_shift", -12, 12), ("formant_shift", -6, 6), ("autotune_strength", 0, 1),
                      ("retune_speed", 0, 1), ("doubler", 0, 1), ("stutter_beats", 0, 4), ("humanize", 0, 1), ("tighten", 0, 1)):
        v = _f(a, k, lo, hi)
        if v is not None:
            cfg[k] = v
    tune_to = (_s(a, "tune_to") or "").lower()
    if tune_to in _SNAPS:
        cfg["tune_to"] = tune_to
    if _b(a, "reverse") is not None:
        cfg["reverse"] = bool(_b(a, "reverse"))
    h = a.get("add_harmonies")
    if isinstance(h, bool):
        cfg["add_harmonies"] = ["third", "fifth"] if h else []
    elif isinstance(h, str):
        h = [x for x in re.split(r"[\s,+&]+", h) if x]
    if isinstance(h, list):
        voices = []
        for x in h:
            w = _HARMONY_WORDS.get(norm_id(x))
            if w and w not in voices:
                voices.append(w)
        cfg["add_harmonies"] = voices
    if a.get("harmony") is not None:
        style = tuning.style_of(a["harmony"])
        if style is None:
            raise ToolError(f"no harmony '{a['harmony']}'. Styles: none, {', '.join(tuning.STYLES)}")
        cfg["harmony"] = style
        if not style:
            cfg["add_harmonies"] = []
    if a.get("voice") is not None:
        cfg["voice"] = a["voice"]
    return VocalConfig(**cfg)


def t_transform_vocal(ctx: Ctx, a: dict) -> str:
    track = _vocal(ctx.song, a.get("track_id"))
    new_cfg = _style((track.vocal or VocalConfig()).model_dump(), a)
    if track.vocal is not None and new_cfg == track.vocal:
        return f"vocal '{track.id}' unchanged ({new_cfg.vocal_preset})"
    track.vocal = new_cfg
    ctx.dirty = True
    studio = ctx.studio
    if track.raw_clip_path:
        ctx.post.append(lambda: studio.render_vocal(track.id))
        when = "rendering now"
    else:
        when = "will apply as soon as the take is recorded"
    return f"vocal '{track.id}': {_describe(track.vocal)} ({when})"


def _describe(c: VocalConfig) -> str:
    extra = "".join([f", doubler {c.doubler:g}" if c.doubler else "", f", stutter {c.stutter_beats:g} beats" if c.stutter_beats else "",
                     ", reversed" if c.reverse else ""])
    who = f", {c.voice} voice" if c.voice else ""
    singers = " + ".join(([c.harmony] if c.harmony else []) + c.add_harmonies) or "none"
    return (f"{c.vocal_preset}{who}, pitch {c.semitone_shift:+g}, formant {c.formant_shift:+g}, "
            f"harmonies {singers}, autotune {c.autotune_strength:g} (speed {c.retune_speed:g}, to {c.tune_to}){extra}")


# ---- what the talk button recorded
_PLACES = re.compile(r"\b(bars?|beats?|start|begin\w*|downbeat|top|first|second|third|fourth|last|end|place|put|move|shift|later|earlier|"
                     r"takte?s?|schl[aä]ge?|anfang|eins|ende|erste\w*|zweite\w*|dritte\w*|vierte\w*|leg\w*|schieb\w*|"
                     r"[oö]l[cç][uü]\w*|vuru[sş]\w*|ba[sş][ıi]na|ba[sş]tan?|sonuna|koy|kayd[ıi]r\w*)\b", re.I)


def _asked_beat(ctx: Ctx, a: dict) -> float | None:
    """`start_beat`, unless the model made it up: singing over the loop has its place already."""
    beat = _f(a, "start_beat", 0.0, 256.0)
    now = ctx.studio.desk.now
    if beat is not None and now is not None and now.live and now.words and not _PLACES.search(now.words):
        log.info("ignored start_beat %g: nobody asked for a place (%r)", beat, now.words)
        return None
    return beat


def t_keep_vocal(ctx: Ctx, a: dict) -> str:
    song, desk = ctx.song, ctx.studio.desk
    desk.need()
    tid = norm_id(a.get("track_id"))
    track = song.tracks.get(tid) if tid else None
    if track is not None and track.patch.engine != "audio_loop":
        raise ToolError(f"'{tid}' is an instrument track. Omit track_id for a new vocal slot.")
    fresh = track is None
    if track is None:
        track = Track(id=tid or _slot_id(song, "vocal"), role="vocal", patch=SynthPatch(engine="audio_loop", preset="vocal"),
                      fx=FXConfig(**default_fx("audio_loop", "vocal", "vocal")), **default_mix("vocal"))
    where = desk.to_vocal(song, track, _f(a, "trim_start_s", 0.0), _f(a, "trim_end_s", 0.0), _asked_beat(ctx, a),
                          _i(a, "loop_bars", 1, MAX_VOCAL_BARS))
    base = VocalConfig(**FRESH_VOCAL) if fresh or track.vocal is None else track.vocal
    track.vocal = _style(base.model_dump(), a)
    track.muted = False
    song.tracks[track.id] = track
    ctx.dirty = True
    ctx.post.append(lambda studio=ctx.studio, t=track.id: studio.render_vocal(t))
    return f"'{track.id}': {where}. {_describe(track.vocal)} (rendering, comes in by itself)"


def t_voice_to_notes(ctx: Ctx, a: dict) -> str:
    song, desk = ctx.song, ctx.studio.desk
    heard = desk.need().voice.kind
    what = (_s(a, "what") or ("drums" if heard == "percussive" else "melody")).lower()
    if what not in ("melody", "bass", "chords", "drums"):
        what = "melody"
    drums = what == "drums"
    tid = norm_id(a.get("track_id"))
    track = song.tracks.get(tid) if tid else None
    if track is not None and (track.patch.engine == "audio_loop" or (track.role in ("drums", "percussion")) != drums):
        raise ToolError(f"'{tid}' cannot play that. Omit track_id for a new slot.")
    preset = _s(a, "preset")
    new = track is None
    if new:
        tid = tid or _slot_id(song, "beat" if drums else "hum")
        role = what
        if preset is None:
            taken = sum(1 for t in song.tracks.values() if t.origin == "hum")
            preset = {"drums": "live_drums", "bass": "synth_bass", "chords": "grand_piano"}.get(what, _HUM_SOUNDS[taken % len(_HUM_SOUNDS)])
        track, _ = upsert_track(song, tid, role, lib.resolve_sound("drum_synth" if drums and preset == "live_drums" else None, preset, role))
    elif preset:
        sound = lib.resolve_sound(None, preset, track.role)
        if _sound_key(sound) != _patch_key(track.patch):
            _set_sound(track, sound)
    try:
        notes = desk.to_notes(song, track, what, _hum_cfg(track, a), _f(a, "from_s", 0.0), _f(a, "to_s", 0.0), _i(a, "loop_bars", 1, 16))
    except ToolError:
        if new:
            song.tracks.pop(track.id, None)
        raise
    ctx.dirty = True
    return (f"'{track.id}' ({sound_name(track.patch.engine, track.patch.preset)}): {len(notes)} {'hits' if drums else 'notes'} over "
            f"{track.length_bars} bars, as {'beatboxed' if drums else 'sung'}")


def _parse_pieces(text: Any, total: float) -> list[TakePiece]:
    out = []
    for a_, b_, at in re.findall(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*@\s*(\d+(?:\.\d+)?)", str(text or "")):
        if float(b_) - float(a_) >= 0.03:
            out.append(TakePiece(start_s=float(a_), end_s=float(b_), beat=float(at) % total))
    return out[:128]


def t_rearrange_vocal(ctx: Ctx, a: dict) -> str:
    track, desk = _vocal(ctx.song, a.get("track_id")), ctx.studio.desk
    if track.take is None:
        raise ToolError(f"the recording of '{track.id}' was not kept. Newer takes can be cut again.")
    tk = track.take.model_copy()
    total, bps = track.length_bars * 4.0, tk.bpm / 60.0
    did = []
    style = (_s(a, "style") or "").lower().replace(" ", "_")
    start, end = _f(a, "trim_start_s", 0.0), _f(a, "trim_end_s", 0.0)
    pieces = _parse_pieces(a.get("pieces"), total)
    if a.get("pieces") and not pieces:
        raise ToolError("no valid pieces. Use 'start-end@beat', e.g. '0.42-0.80@0 1.9-2.6@2'.")
    if pieces:
        tk.pieces = pieces
        did.append(f"{len(pieces)} pieces")
    elif style in desk.CHOPS:
        tk.pieces = desk.chopped(track, style)
        did.append(f"{style}: {len(tk.pieces)} pieces")
    elif style == "as_sung" or start is not None or end is not None:
        a0 = start if start is not None else min((x[0] for x in tk.segments), default=0.0)
        b0 = end if end is not None else max((x[1] for x in tk.segments), default=a0 + 1.0)
        if b0 - a0 < 0.05:
            raise ToolError("the end has to come after the start")
        tk.pieces = [TakePiece(start_s=a0, end_s=b0, beat=(tk.beat0 + a0 * bps) % total)]
        did.append("as it was sung" if style == "as_sung" else f"{a0:.2f} to {b0:.2f} s")
    move = _f(a, "move_beats", -128.0, 128.0)
    at = _f(a, "start_beat", 0.0, 256.0)
    if at is not None and tk.pieces:
        move = (move or 0.0) + at - tk.pieces[0].beat
    if move:
        tk.pieces = [p.model_copy(update={"beat": round((p.beat + move) % total, 4)}) for p in tk.pieces]
        did.append(f"moved to beat {round(tk.pieces[0].beat, 2):g}")
    if not did:
        raise ToolError("say what to do: style, pieces, trim_start_s / trim_end_s, move_beats or start_beat")
    track.take = tk
    desk.lay(track)
    ctx.dirty = True
    ctx.post.append(lambda studio=ctx.studio, t=track.id: studio.render_vocal(t))
    return f"vocal '{track.id}' cut again: {', '.join(did)} (rendering now)"


def t_scene(ctx: Ctx, a: dict) -> str:
    song = ctx.song
    action = (_s(a, "action") or "launch").lower()
    slot = _i(a, "slot", 1, SCENE_SLOTS)
    name = _s(a, "name")
    if slot is None and name:                            # "launch the chorus"
        want = name.strip().lower()
        slot = next((int(k) for k, v in song.scenes.items() if v.name.strip().lower() == want), None)
        if slot is None and action != "save":            # saving "chorus" must not overwrite "chorus 2"
            slot = next((int(k) for k, v in song.scenes.items() if want in v.name.lower()), None)
    filled = ", ".join(f"{k} ({v.name})" for k, v in sorted(song.scenes.items())) or "none"
    if action == "save":
        if slot is None:
            slot = next((i for i in range(1, SCENE_SLOTS + 1) if str(i) not in song.scenes), None)
            if slot is None:
                raise ToolError(f"all {SCENE_SLOTS} scene slots are full; give a slot to overwrite")
        if not song.tracks:
            raise ToolError("nothing to save yet")
        key = str(slot)
        any_solo = any(t.solo for t in song.tracks.values())
        clips = {t.id: SceneClip.model_construct(notes=t.notes, length_bars=t.length_bars, transpose=t.transpose,
                                                 muted=t.muted or (any_solo and not t.solo),
                                                 gen=dict(t.gen) if t.gen else None)
                 for t in song.tracks.values()}
        old = song.scenes.get(key)
        song.scenes[key] = Scene.model_construct(
            name=(name or (old.name if old else f"Scene {slot}"))[:32], clips=clips, key=song.key, mode=song.mode,
            progression=[c.model_copy() for c in song.progression] or None)
        song.scene = key
        ctx.dirty = True
        playing = sum(1 for c in clips.values() if not c.muted)
        return f"saved scene {slot} '{song.scenes[key].name}' ({playing} of {len(clips)} tracks playing)"
    if slot is None or str(slot) not in song.scenes:
        raise ToolError(f"that scene is empty. Filled scenes: {filled}")
    key = str(slot)
    sc = song.scenes[key]
    if action == "launch":
        every = _i(a, "every_bars", 1, 16)
        wait = 0 if a.get("_due") else ctx.studio.bars_to_launch(every)
        studio = ctx.studio
        if studio.waiting_scene() == slot and not a.get("_due"):       # pressed again: call it off
            ctx.post.append(studio.cancel_launch)
            return f"scene {slot} '{sc.name}' is called off"
        if wait > 1:                                     # not the next bar line but the 4th or 8th
            ctx.post.append(lambda: studio.queue_launch(slot, every))
            return f"scene {slot} '{sc.name}' comes in {wait} bars from now"
        ctx.post.append(ctx.studio.scene_launched)
        ctx.on_bar = True
        if sc.key:
            song.key, song.mode = sc.key, sc.mode or song.mode
        for t in song.tracks.values():
            c = sc.clips.get(t.id)
            t.solo = False
            if c is None:                                # added after the scene was saved: not part of it
                t.muted = True
                continue
            t.muted = c.muted
            if t.patch.engine == "audio_loop":
                t.transpose = c.transpose
            else:
                t.notes = c.notes
                t.length_bars = c.length_bars
                t.gen = dict(c.gen) if c.gen else None
        if sc.progression:
            song.progression = [c.model_copy() for c in sc.progression]
        song.scene = key
        ctx.dirty = True
        return f"scene {slot} '{sc.name}' comes in on the next bar"
    if action == "clear":
        del song.scenes[key]
        if song.scene == key:
            song.scene = None
        ctx.dirty = True
        return f"cleared scene {slot}"
    if action == "rename":
        if not name:
            raise ToolError("rename needs a name")
        sc.name = name[:32]
        ctx.dirty = True
        return f"scene {slot} is now '{sc.name}'"
    raise ToolError(f"unknown scene action '{action}'")


def t_fade(ctx: Ctx, a: dict) -> str:
    """A move over several bars. It starts on the next bar line and the engine rides it."""
    song = ctx.song
    action = re.sub(r"[\s\-]+", "_", (_s(a, "action") or "").lower())
    if action in ("stop", "cancel"):
        if not ctx.studio.engine.fades():
            raise ToolError("no fade is running")
        ctx.post.append(ctx.studio.cancel_fades)
        return "stopped the fade"
    kind = _FADES.get(action)
    if kind is None:
        raise ToolError(f"unknown action. Use one of: {', '.join(_FADES)}, stop")
    if not song.tracks:
        raise ToolError("nothing to fade yet")
    bars = _i(a, "bars", 1, 32) or 4
    ids = a.get("track_ids") or a.get("track_id") or []
    if isinstance(ids, str):
        ids = [x for x in re.split(r"[\s,]+", ids) if x]
    whole = not ids or any(norm_id(i) in ("all", "everything", "master", "mix") for i in ids)
    tracks = list(song.tracks.values()) if whole else [_find(song, i) for i in ids]
    playing = song.playing
    if not playing:
        if kind in ("out", "close"):
            raise ToolError("the loop is stopped, so there is nothing to fade out")
        song.playing = True                              # "fade it in" from silence starts the loop
    if kind == "in":
        for t in ([] if whole else tracks):
            t.muted = False
            if any(o.solo for o in song.tracks.values()):
                t.solo = True
    if kind == "open":
        for t in tracks:
            if t.fx.lowpass_hz < 4000:                   # it was closed before: open it all the way
                t.fx.lowpass_hz = 18000.0
    level = kind in ("in", "out")
    names = [t.id for t in tracks]
    ctx.fades += [Fade("", kind, bars)] if whole and level else [Fade(i, kind, bars) for i in names]
    if kind in ("out", "close"):
        studio, gone = ctx.studio, [] if whole and level else names
        ctx.post.append(lambda: studio.after_fade(bars, gone, kind))
    ctx.dirty = True
    what = {"in": "fades in", "out": "fades out", "open": "filter opens", "close": "filter closes",
            "sweep": "filter sweeps down and back up", "build": "builds up: the lows drain out and slam back"}[kind]
    who = "the whole mix" if whole else ", ".join(names)
    end = "" if kind != "out" else " and then stops" if whole else " and is then muted"
    return f"{who}: {what} over {bars} bar{'s' if bars != 1 else ''} from the next bar line{end}"


def t_loop_length(ctx: Ctx, a: dict) -> str:
    """Give every part the same length: shorter ones repeat, longer ones are cut."""
    song = ctx.song
    bars = _i(a, "bars", 1, 32)
    if bars is None:
        raise ToolError("bars is required (1-32)")
    if not song.tracks:
        raise ToolError("nothing to resize yet")
    done, sung = [], []
    for t in song.tracks.values():
        if t.patch.engine == "audio_loop":
            if bars % t.length_bars:
                sung.append(f"{t.id} ({t.length_bars})")
            continue
        if t.length_bars != bars:
            t.notes, t.length_bars = resized(t.notes, t.length_bars, bars), bars
            done.append(t.id)
        if t.gen:
            t.gen["auto_bars"] = False                   # a chord change keeps this length
    slots = song.progression
    if slots and abs(bars / song.progression_bars() - round(bars / song.progression_bars())) > 1e-6:
        left, i, out = float(bars), 0, []
        while left > 1e-6:                               # go round the chords until the loop is full
            c = slots[i % len(slots)]
            out.append(ChordSlot(chord=c.chord, bars=min(c.bars, left) if left >= 0.25 else 0.25))
            left -= c.bars
            i += 1
        song.progression = out
        done.append("chords")
    msg = f"the loop is {bars} bar{'s' if bars != 1 else ''} long"
    if sung:
        msg += f"; sung loops keep their length: {', '.join(sung)}"
    if not done:
        return msg + " (it already was)"
    ctx.dirty = True
    return msg


def t_performance(ctx: Ctx, a: dict) -> str:
    studio = ctx.studio
    want = {"start": True, "stop": False}.get((_s(a, "action") or "").lower(), not studio.performing)
    if want == studio.performing:
        return "already recording the performance" if want else "no performance is being recorded"
    ctx.post.append(lambda: studio.record_performance(want))
    return "recording the performance from the next bar line" if want else "performance recorded: the WAV is in the export menu"


def t_keep_played(ctx: Ctx, a: dict) -> str:
    """Turn what was just played on a MIDI keyboard into the track's line."""
    song, studio = ctx.song, ctx.studio
    tid = norm_id(a.get("track_id")) or studio.last_played_track()
    track = song.tracks.get(tid) if tid else None
    if track is None:
        raise ToolError("nothing was played on a keyboard yet")
    if track.patch.engine == "audio_loop":
        raise ToolError(f"'{tid}' is a recorded voice loop")
    if not song.playing:
        raise ToolError("keep it while the loop is running, so it is clear where it belongs")
    grid = _f(a, "quantize_grid", 0.0, 1.0)
    notes = [NoteEvent(**n) for n in studio.played_notes(tid, track.length_bars, 0.25 if grid is None else grid)]
    if not notes:
        raise ToolError(f"nothing was played on '{tid}' in the last {track.length_bars} bars")
    replace = (_s(a, "mode") or "add").lower() == "replace"
    fresh = {(n.beat, n.pitch) for n in notes}
    track.notes = sorted(([] if replace else [n for n in track.notes if (n.beat, n.pitch) not in fresh]) + notes,
                         key=lambda n: (n.beat, n.pitch))
    track.gen = None                                     # a chord change must not write over it
    ctx.dirty = True
    return f"kept {len(notes)} notes you played on '{tid}'" + (" as its new line" if replace else "")


def t_undo(ctx: Ctx, a: dict) -> str:
    steps = _i(a, "steps", 1, 20) or 1
    studio = ctx.studio
    if not studio.store.can_undo:
        raise ToolError("nothing to undo")
    ctx.post.append(lambda: studio.undo(steps, quiet=True))
    return f"undoing {steps} change{'s' if steps > 1 else ''}"


def t_redo(ctx: Ctx, a: dict) -> str:
    studio = ctx.studio
    if not studio.store.can_redo:
        raise ToolError("nothing to redo")
    ctx.post.append(lambda: studio.redo(quiet=True))
    return "redoing"


def t_export(ctx: Ctx, a: dict) -> str:
    fmt = (_s(a, "format") or "all").lower()
    fmt = {"wav": "mix", "mixdown": "mix", "stem": "stems", "mid": "midi"}.get(fmt, fmt)
    if fmt not in ("mix", "stems", "midi", "all"):
        fmt = "all"
    if not ctx.song.tracks:
        raise ToolError("nothing to export yet")
    studio = ctx.studio
    ctx.post.append(lambda: studio.start_export(fmt))
    return f"exporting {fmt} (download links appear in the studio)"


TAKE_TOOLS = ("record_hummed_melody", "record_beatbox", "sample_voice", "record_vocal_loop")

TOOL_IMPL: dict[str, Callable[[Ctx, dict], str]] = {
    "set_session": t_set_session,
    "generate_groove_track": t_generate,
    "compose_midi_notes": t_compose,
    "change_instrument_patch": t_patch,
    "set_track_fx": t_fx,
    "mix_and_arrange": t_mix,
    "transform_notes": t_transform,
    "get_track_notes": t_get_notes,
    "record_hummed_melody": t_record_hum,
    "reread_hum": t_reread,
    "record_beatbox": t_record_beatbox,
    "sample_voice": t_sample_voice,
    "record_vocal_loop": t_record_vocal,
    "transform_vocal": t_transform_vocal,
    "keep_sung_vocal": t_keep_vocal,
    "voice_to_notes": t_voice_to_notes,
    "rearrange_vocal": t_rearrange_vocal,
    "scene": t_scene,
    "fade": t_fade,
    "set_loop_length": t_loop_length,
    "record_performance": t_performance,
    "keep_played": t_keep_played,
    "undo_last_change": t_undo,
    "redo_change": t_redo,
    "export_session": t_export,
}


def execute(studio, calls: list[tuple[str, dict]], label: str = "", coalesce: str | None = None,
            source: str = "ui") -> list[dict]:
    """Run a batch of tool calls as one transaction. Returns per-call results for the UI and
    for the model's function_result turn."""
    results = []
    with studio.edit_lock:
        song = studio.store.get()
        ctx = Ctx(song=song, studio=studio)
        for name, args in calls:
            args = args if isinstance(args, dict) else {}
            fn = TOOL_IMPL.get(name)
            if fn is None:
                results.append({"name": name, "args": args, "ok": False,
                                "result": f"unknown tool '{name}'. Available: {', '.join(TOOL_IMPL)}"})
                continue
            try:
                results.append({"name": name, "args": args, "ok": True, "result": fn(ctx, args)})
            except ToolError as e:
                results.append({"name": name, "args": args, "ok": False, "result": str(e)})
            except Exception as e:
                log.exception("tool %s failed", name)
                results.append({"name": name, "args": args, "ok": False, "result": f"internal error: {e}"})
        if ctx.dirty:
            if any(n == "scene" for n, _ in calls) and source == "ui":
                source = "scene"
            studio.fit_voices(song, ctx.post)
            studio.commit(song, on_bar=ctx.on_bar, fades=ctx.fades, label=label or (calls[0][0] if calls else "edit"),
                          coalesce=coalesce, source=source)
    for fn in ctx.post:
        try:
            fn()
        except Exception:
            log.exception("post action failed")
    return results
