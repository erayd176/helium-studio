"""Groove generators: instant, idiomatic parts derived from the session's chord progression.

`generate(style, song, ...)` returns NoteEvents (beats / MIDI pitches) for one looping clip.
Every style is deterministic for a given `variation`, so "give me another one" is just a
different seed. Drum and percussion styles use the General MIDI drum map.
"""
from __future__ import annotations

import difflib
import math
import random

from backend.ai.music_theory import Chord, ChordTimeline, bass_note, chord_tones, scale_pcs, voice_chord
from backend.audio.instruments import drum_synth as D
from backend.state.models import NoteEvent, SongState

# ------------------------------------------------------------------------------ registry
# style -> (role, engine, preset)
STYLE_INFO: dict[str, tuple[str, str, str]] = {
    # chords
    "disco_pad": ("chords", "poly_synth", "disco_pad"),
    "sustained_pad": ("chords", "poly_synth", "warm_pad"),
    "string_swells": ("chords", "poly_synth", "string_machine"),
    "organ_chops": ("chords", "organ", "hammond_b3"),
    "house_piano_stabs": ("chords", "fm_piano", "m1_house_piano"),
    "funk_chops": ("chords", "fm_piano", "clav"),
    "rhodes_comp": ("chords", "fm_piano", "rhodes"),
    "offbeat_stabs": ("chords", "poly_synth", "synth_stab"),
    "reggae_skank": ("chords", "organ", "reggae_organ"),
    "trance_gate": ("chords", "poly_synth", "supersaw"),
    "pulse_8ths": ("chords", "poly_synth", "pwm_keys"),
    "garage_stabs": ("chords", "organ", "house_organ"),
    "piano_ballad": ("chords", "struck", "grand_piano"),
    "brass_hits": ("chords", "poly_synth", "brass_stab"),
    # pianos
    "piano_pop": ("chords", "struck", "grand_piano"),
    "piano_broken_chords": ("chords", "struck", "felt_piano"),
    "piano_stride": ("chords", "struck", "upright_piano"),
    # guitars
    "guitar_strum": ("chords", "plucked", "steel_guitar"),
    "guitar_slow_strum": ("chords", "plucked", "nylon_guitar"),
    "guitar_fingerpick": ("chords", "plucked", "fingerstyle_guitar"),
    "guitar_funk_chops": ("chords", "plucked", "funk_guitar"),
    "guitar_skank": ("chords", "plucked", "clean_electric"),
    "power_chords": ("chords", "plucked", "crunch_guitar"),
    "palm_mute_chug": ("chords", "plucked", "metal_chug"),
    # bass
    "synth_bass_octaves": ("bass", "poly_synth", "synth_bass"),
    "funk_slap_bass": ("bass", "fm_piano", "slap_bass"),
    "funk_fingered": ("bass", "fm_piano", "finger_bass"),
    "root_eighths": ("bass", "poly_synth", "moog_bass"),
    "house_offbeat_bass": ("bass", "poly_synth", "synth_bass"),
    "deep_house_bass": ("bass", "fm_piano", "fm_bass"),
    "walking_bass": ("bass", "plucked", "upright_bass"),
    "picked_eighths": ("bass", "plucked", "pick_bass"),
    "sub_long": ("bass", "poly_synth", "sub_bass"),
    "acid_16th": ("bass", "poly_synth", "acid_bass"),
    "rolling_16th": ("bass", "poly_synth", "moog_bass"),
    "reggae_bass": ("bass", "fm_piano", "finger_bass"),
    "boom_bap_bass": ("bass", "poly_synth", "sub_bass"),
    "trap_808_bass": ("bass", "poly_synth", "sub_bass"),
    "motown_bass": ("bass", "fm_piano", "finger_bass"),
    "reese_long": ("bass", "poly_synth", "reese_bass"),
    # arps
    "sparkle_arp_16th": ("arp", "poly_synth", "sparkle_arp"),
    "arp_up_8th": ("arp", "poly_synth", "pluck"),
    "arp_updown_16th": ("arp", "poly_synth", "pluck"),
    "arp_octaves_16th": ("arp", "poly_synth", "pluck"),
    "arp_random_16th": ("arp", "fm_piano", "pluck_fm"),
    "pluck_sequence": ("arp", "poly_synth", "pluck"),
    "bell_ostinato": ("arp", "fm_piano", "glass_bell"),
    "music_box": ("arp", "fm_piano", "music_box"),
    "guitar_arpeggio": ("arp", "plucked", "clean_electric"),
    "harp_arpeggio": ("arp", "plucked", "concert_harp"),
    "marimba_pattern": ("arp", "struck", "concert_marimba"),
    "kalimba_pattern": ("arp", "struck", "thumb_piano"),
    "handpan_groove": ("arp", "struck", "handpan"),
    # melody
    "melody_motif": ("melody", "poly_synth", "lead_saw"),
    "lead_riff": ("melody", "poly_synth", "lead_square"),
    "counter_melody": ("melody", "poly_synth", "soft_lead"),
    "vibes_melody": ("melody", "fm_piano", "vibes"),
    "guitar_riff": ("melody", "plucked", "overdrive_guitar"),
    "piano_melody": ("melody", "struck", "bright_piano"),
    # drums
    "disco_drums": ("drums", "drum_synth", "disco_drums"),
    "house_909": ("drums", "drum_synth", "909_drums"),
    "techno_drive": ("drums", "drum_synth", "techno_drums"),
    "funk_break": ("drums", "drum_synth", "live_drums"),
    "boom_bap": ("drums", "drum_synth", "boom_bap"),
    "trap_808": ("drums", "drum_synth", "trap_drums"),
    "dnb_break": ("drums", "drum_synth", "dnb_drums"),
    "garage_2step": ("drums", "drum_synth", "garage_drums"),
    "rock_basic": ("drums", "drum_synth", "rock_drums"),
    "reggaeton": ("drums", "drum_synth", "808_drums"),
    "lofi_beat": ("drums", "drum_synth", "lofi_drums"),
    "afrobeat": ("drums", "drum_synth", "live_drums"),
    "breakbeat": ("drums", "drum_synth", "live_drums"),
    "four_on_floor": ("drums", "drum_synth", "house_drums"),
    "half_time": ("drums", "drum_synth", "live_drums"),
    "synthwave_drums": ("drums", "drum_synth", "808_drums"),
    "electro_beat": ("drums", "drum_synth", "electro_drums"),
    "minimal_techno": ("drums", "drum_synth", "minimal_drums"),
    "drill_beat": ("drums", "drum_synth", "trap_drums"),
    # percussion
    "tambourine_16th": ("percussion", "drum_synth", "tambourine"),
    "shaker_16th": ("percussion", "drum_synth", "percussion"),
    "conga_groove": ("percussion", "drum_synth", "percussion"),
    "bongo_groove": ("percussion", "drum_synth", "percussion"),
    "cowbell_disco": ("percussion", "drum_synth", "percussion"),
    "clave_son": ("percussion", "drum_synth", "percussion"),
    "clap_offbeat": ("percussion", "drum_synth", "percussion"),
    "snaps_2_4": ("percussion", "drum_synth", "percussion"),
    "triangle_16th": ("percussion", "drum_synth", "percussion"),
    "hats_16th": ("percussion", "drum_synth", "909_drums"),
}

STYLES: dict[str, list[str]] = {}
for _s, (_r, _e, _p) in STYLE_INFO.items():
    STYLES.setdefault(_r, []).append(_s)

_ROLE_DEFAULT = {"chords": "disco_pad", "bass": "root_eighths", "arp": "sparkle_arp_16th",
                 "melody": "melody_motif", "drums": "house_909", "percussion": "tambourine_16th"}


# generators shared by several styles (the style name still seeds its own variations)
_SAME_AS = {"marimba_pattern": "pluck_sequence", "handpan_groove": "pluck_sequence", "kalimba_pattern": "music_box",
            "guitar_riff": "lead_riff", "piano_melody": "melody_motif"}

_KIT_STYLE = {"disco_drums": "disco_drums", "909_drums": "house_909", "808_drums": "synthwave_drums",
              "live_drums": "funk_break", "lofi_drums": "lofi_beat", "trap_drums": "trap_808",
              "techno_drums": "techno_drive", "house_drums": "four_on_floor", "dnb_drums": "dnb_break",
              "rock_drums": "rock_basic", "boom_bap": "boom_bap", "electro_drums": "electro_beat",
              "minimal_drums": "minimal_techno", "garage_drums": "garage_2step"}


def style_for(role: str, engine: str = "", preset: str = "", cat: str = "") -> str:
    """A playing style that suits this sound in this role (used when none is asked for)."""
    p = preset or ""
    has = lambda *words: any(w in p for w in words)                       # noqa: E731
    if role == "drums":
        if p in _KIT_STYLE:
            return _KIT_STYLE[p]
        if has("jazz", "brush"):
            return "half_time"
        if has("rock", "power"):
            return "rock_basic"
        if has("808", "electronic", "dance", "house", "techno"):
            return "house_909"
        return "funk_break"
    if role == "percussion":
        return "tambourine_16th" if has("tamb") else "shaker_16th" if has("shaker") else "conga_groove"
    guitar = cat == "Guitars" or has("guitar", "banjo", "mandolin", "ukulele", "oud", "bouzouki")
    piano = has("piano", "grand", "upright") and not has("m1", "house")
    if role == "bass":
        if has("upright", "acoustic_bass", "double"):
            return "walking_bass"
        if has("slap"):
            return "funk_slap_bass"
        if has("pick"):
            return "picked_eighths"
        if has("finger", "electric_bass", "fretless", "muted_bass"):
            return "funk_fingered"
        if has("acid"):
            return "acid_16th"
        if has("reese", "neuro", "growl", "wobble"):
            return "reese_long"
        if has("808", "long"):
            return "trap_808_bass"
        if has("sub"):
            return "sub_long"
        if has("deep_house", "garage", "dx", "fm"):
            return "deep_house_bass"
        if has("synth_bass", "pulse", "rubber"):
            return "synth_bass_octaves"
        return "root_eighths"
    if role == "arp":
        if has("harp", "koto", "dulcimer"):
            return "harp_arpeggio"
        if guitar:
            return "guitar_arpeggio"
        if has("marimba", "xylo", "log", "tongue"):
            return "marimba_pattern"
        if has("thumb", "kalimba", "music_box", "tine", "toy", "celesta", "glock"):
            return "kalimba_pattern"
        if has("handpan", "steel_drum", "gamelan"):
            return "handpan_groove"
        if cat == "Bells & Mallets" or has("bell", "vibra"):
            return "bell_ostinato"
        if has("pluck", "sequence", "chip"):
            return "pluck_sequence"
        return "sparkle_arp_16th"
    if role == "melody":
        if guitar:
            return "guitar_riff"
        if piano:
            return "piano_melody"
        if has("vib", "marimba", "bell"):
            return "vibes_melody"
        if has("square", "chip", "acid", "sync"):
            return "lead_riff"
        if has("soft", "flute", "whistle", "theremin", "ooh", "choir"):
            return "counter_melody"
        return "melody_motif"
    # chords
    if guitar:
        if has("funk"):
            return "guitar_funk_chops"
        if has("metal", "chug"):
            return "palm_mute_chug"
        if has("crunch", "overdrive", "distortion", "fuzz"):
            return "power_chords"
        if has("nylon"):
            return "guitar_slow_strum"
        if has("finger", "jazz"):
            return "guitar_fingerpick"
        if has("muted", "tele"):
            return "guitar_skank"
        return "guitar_strum"
    if piano:
        return "piano_broken_chords" if has("felt", "dream") else "piano_stride" if has("honky", "tack", "upright") else "piano_pop"
    if has("m1", "house_piano"):
        return "house_piano_stabs"
    if has("clav"):
        return "funk_chops"
    if has("rhodes", "wurli", "epiano", "electric_grand", "keys"):
        return "rhodes_comp"
    if cat == "Organs" or has("organ"):
        return "reggae_skank" if has("reggae") else "garage_stabs" if has("house") else "organ_chops"
    if has("brass", "horn"):
        return "brass_hits"
    if has("stab"):
        return "offbeat_stabs"
    if has("supersaw", "trance"):
        return "trance_gate"
    if has("string"):
        return "string_swells"
    if cat in ("Leads", "Plucks & Arps"):
        return "pulse_8ths"
    if has("disco"):
        return "disco_pad"
    return "sustained_pad"


def style_list() -> list[dict]:
    """Wire format: StyleInfo[]."""
    return [{"id": k, "role": r, "engine": e, "preset": pr} for k, (r, e, pr) in STYLE_INFO.items()]


def find_style(style: str | None) -> str | None:
    """The style a name refers to, or None when it matches nothing."""
    s = (style or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not s:
        return None
    if s in STYLE_INFO:
        return s
    pool = list(STYLE_INFO)
    m = difflib.get_close_matches(s, pool, n=1, cutoff=0.6)
    if m:
        return m[0]
    for name in pool:                               # substring rescue: "slap" -> funk_slap_bass
        if s in name or name in s:
            return name
    return None


def resolve_style(style: str | None, role: str | None = None) -> str:
    return find_style(style) or _ROLE_DEFAULT.get(role or "", "disco_pad")


# ------------------------------------------------------------------------------ helpers
def _note(beat: float, dur: float, pitch: int, vel: float) -> NoteEvent:
    return NoteEvent(beat=round(beat, 4), duration=round(max(0.03, dur), 4), pitch=int(pitch),
                     velocity=int(max(1, min(127, round(vel)))))


def _hits(pattern: str, density: float):
    """16-step pattern -> [(step_position_in_16ths, velocity)].
    X accent, x hit, o ghost (density>=0.3), d extra hit (density>=0.65),
    r 32nd double, t 16th-triplet roll (both density>=0.45, else a single hit)."""
    out = []
    for i, ch in enumerate(pattern[:16]):
        if ch == "X":
            out.append((i, 116))
        elif ch == "x":
            out.append((i, 98))
        elif ch == "o":
            if density >= 0.3:
                out.append((i, 46))
        elif ch == "d":
            if density >= 0.65:
                out.append((i, 86))
        elif ch == "r":
            out.append((i, 92))
            if density >= 0.45:
                out.append((i + 0.5, 70))
        elif ch == "t":
            out.append((i, 92))
            if density >= 0.45:
                out += [(i + 1 / 3, 66), (i + 2 / 3, 78)]
    return out


# ------------------------------------------------------------------------------ drums
_K, _S, _C, _H, _O, _R = D.KICK, D.SNARE, D.CLAP, D.CHH, D.OHH, D.RIM

DRUM_PATTERNS: dict[str, list[dict[int, str]]] = {
    "disco_drums": [
        {_K: "x...x...x...x...", _S: "....X.......X...", _C: "....x.......x...", _H: "xo.oxo.oxo.oxo.o", _O: "..x...x...x...x."},
        {_K: "x...x...x...x..d", _S: "....X.......X...", _C: "....x.......x...", _H: "xo.oxo.oxo.oxo.o", _O: "..x...x...x...x."},
    ],
    "house_909": [
        {_K: "X...X...X...X...", _C: "....X.......X...", _H: "xo.oxo.oxo.oxo.o", _O: "..x...x...x...x.", _R: "..........d..d.."},
        {_K: "X...X...X...X.d.", _C: "....X.......X...", _H: "xo.oxo.oxo.oxo.o", _O: "..x...x...x...x.", _R: ".......d.....d.."},
    ],
    "techno_drive": [
        {_K: "X...X...X...X...", _C: "....x.......x...", _H: "..x...x...x...x.", D.RIDE: "d.d.d.d.d.d.d.d.", _R: "......o.......o."},
        {_K: "X...X...X...X...", _C: "....x.......x...", _H: "..x...x...x...x.", D.RIDE: "d.d.d.d.d.d.d.d.", D.TOM_LO: "..............dd"},
    ],
    "funk_break": [
        {_K: "X..x......x..x..", _S: "....X..o.o..X..o", _H: "x.x.x.x.x.x.x.x.", _O: "..............d."},
        {_K: "X..x..x...x.....", _S: "....X..o.o..X.oo", _H: "x.x.x.x.x.x.x.x."},
    ],
    "boom_bap": [
        {_K: "X.....x...x.....", _S: "....X.......X...", _H: "x.x.x.xox.x.x.xo"},
        {_K: "X......x.xx.....", _S: "....X.......X..o", _H: "x.x.x.xox.x.x.x.", _O: "..............d."},
    ],
    "trap_808": [
        {_K: "X.....x......x..", _C: "........X.......", _H: "x.x.x.xrx.x.x.t.", _O: "..........d....."},
        {_K: "X..x..x.......x.", _C: "........X.......", _S: "........x.....o.", _H: "x.x.xrx.x.x.rrtt"},
    ],
    "dnb_break": [
        {_K: "X.........x.....", _S: "....X..o.o..X...", _H: "x.x.x.x.x.x.x.x."},
        {_K: "X.........xx....", _S: "....X..o....X..o", _H: "x.x.x.x.x.x.x.x.", _O: "......d........."},
    ],
    "garage_2step": [
        {_K: "X.........x.....", _C: "....X.......X...", _H: "..x.o.x...x.o.x.", _R: ".......d......d."},
        {_K: "X......x..x.....", _C: "....X.......X...", _H: "..x.o.x...x.o.x.", _O: "..............d."},
    ],
    "rock_basic": [
        {_K: "X.......x.x.....", _S: "....X.......X...", _H: "x.x.x.x.x.x.x.x."},
        {_K: "X.x.....x.x.....", _S: "....X.......X...", _H: "x.x.x.x.x.x.x.x."},
    ],
    "reggaeton": [
        {_K: "X...X...X...X...", _S: "...x..x....x..x.", _H: "x.o.x.o.x.o.x.o."},
    ],
    "lofi_beat": [
        {_K: "X.....x..x......", _S: "....x.......x...", _H: "x.x.x.xox.x.x.x."},
        {_K: "X.......x.x.....", _S: "....x.......x..o", _H: "x.x.x.x.x.xox.x."},
    ],
    "afrobeat": [
        {_K: "X..x..x...x.x...", _R: "..x..x....x..x..", _H: "x.xxx.xxx.xxx.xx", D.CONGA_HI: "....o.x.....o.x."},
    ],
    "breakbeat": [
        {_K: "X.x.......x.....", _S: "....X..o.o..X...", _H: "x.x.x.x.x.x.x.x."},
        {_K: "X.x.......xx....", _S: "....X..o.o....X.", _H: "x.x.x.x.x.x.x.x.", _O: "..........d....."},
    ],
    "four_on_floor": [
        {_K: "X...X...X...X...", _H: "..x...x...x...x."},
    ],
    "half_time": [
        {_K: "X.........x.....", _S: "........X.......", _H: "x.x.x.x.x.x.x.x."},
        {_K: "X......x..x.....", _S: "........X.....o.", _H: "x.x.x.x.x.x.x.x.", _O: "..............d."},
    ],
    "synthwave_drums": [
        {_K: "X.......x.......", _S: "....X.......X...", _H: "x.x.x.x.x.x.x.x.", D.TOM_LO: "..............dd"},
        {_K: "X.......x.x.....", _S: "....X.......X...", _H: "x.x.x.x.x.x.x.x.", D.TOM_MID: "............d..."},
    ],
    "electro_beat": [
        {_K: "X.....x...X.....", _S: "....X.......X...", _H: "x.x.x.x.x.x.x.x.", D.COWBELL: "..d...d...d..d.."},
        {_K: "X.....x...X..x..", _S: "....X.......X...", _C: "............x...", _H: "x.x.x.xrx.x.x.x.", _O: "..............d."},
    ],
    "minimal_techno": [
        {_K: "X...X...X...X...", _R: "....x.......x...", _H: "..x...x...x...x.", D.SHAKER: "o.o.o.o.o.o.o.o."},
        {_K: "X...X...X...X...", _R: "....x......ox...", _H: "..x...x...x..dx.", D.SHAKER: "o.o.o.o.o.o.o.o.", D.TOM_LO: ".......d........"},
    ],
    "drill_beat": [
        {_K: "X......x..x.....", _S: "........X.......", _C: "............x...", _H: "x..x..x.x..x..t.", _O: "......d........."},
        {_K: "X..x......x..x..", _S: "........X.....o.", _C: "............x...", _H: "x..x..xrx..x..x."},
    ],
    # percussion
    "tambourine_16th": [{D.TAMB: "xoXoxoXoxoXoxoXo"}],
    "shaker_16th": [{D.SHAKER: "XoxoXoxoXoxoXoxo"}],
    "conga_groove": [
        {D.CONGA_MUTE: "o.o.X.o.o.o.....", D.CONGA_HI: "............x.x."},
        {D.CONGA_MUTE: "o.o.X.o.o.o.....", D.CONGA_HI: "............x...", D.CONGA_LO: "..............x."},
    ],
    "bongo_groove": [{D.BONGO_HI: "x..x..x...x.x...", D.BONGO_LO: "......x.......x."}],
    "cowbell_disco": [{D.COWBELL: "x.d.x.d.x.d.x.d."}],
    "clave_son": [{D.CLAVES: "x..x..x...x.x..."}],
    "clap_offbeat": [{D.CLAP: "....x.......x..."}],
    "snaps_2_4": [{D.SNAP: "....x.......x..."}],
    "triangle_16th": [{D.TRI_MUTE: "xoo.xoo.xoo.xoo.", D.TRI_OPEN: "...x...x...x...x"}],
    "hats_16th": [{D.CHH: "XoxoXoxoXoxoXoxo"}],
}

_FILLS = [   # (step, note, velocity) over the last beat of the phrase
    [(12, D.SNARE, 96), (13, D.SNARE, 70), (14, D.SNARE, 104), (15, D.SNARE, 116)],
    [(12, D.TOM_HI, 100), (13, D.TOM_HI, 84), (14, D.TOM_MID, 104), (15, D.TOM_LO, 112)],
    [(10, D.SNARE, 80), (12, D.SNARE, 100), (14, D.TOM_MID, 104), (15, D.TOM_LO, 114)],
    [(12, D.SNARE, 60), (13, D.SNARE, 76), (14, D.SNARE, 94), (14.5, D.SNARE, 100), (15, D.SNARE, 110), (15.5, D.SNARE, 118)],
]
_NO_FILL = {"trap_808", "lofi_beat", "techno_drive", "four_on_floor", "reggaeton", "minimal_techno", "drill_beat"}


def _drums(style: str, bars: int, density: float, rng: random.Random) -> list[NoteEvent]:
    pats = DRUM_PATTERNS[style]
    is_perc = STYLE_INFO[style][0] == "percussion"
    notes: list[NoteEvent] = []
    fill = None
    if not is_perc and bars >= 2 and density >= 0.45 and style not in _NO_FILL:
        fill = rng.choice(_FILLS)
    for bar in range(bars):
        pat = pats[bar % len(pats)]
        last = bar == bars - 1
        for drum, row in pat.items():
            for step, vel in _hits(row, density):
                if last and fill and step >= fill[0][0] and drum in (D.SNARE, D.CLAP, D.CHH, D.OHH, D.RIM):
                    continue                              # make room for the fill
                v = vel + rng.randint(-5, 5)
                if drum in (D.CHH, D.OHH, D.TAMB, D.SHAKER) and vel > 60:
                    v -= 8                                # keep the top end polite
                notes.append(_note(bar * 4 + step * 0.25, 0.12, drum, v))
        if last and fill:
            for step, drum, vel in fill:
                notes.append(_note(bar * 4 + step * 0.25, 0.12, drum, vel))
        if bar == 0 and not is_perc and bars >= 4 and density >= 0.6:
            notes.append(_note(0.0, 0.5, D.CRASH, 84))    # crash marks the top of the phrase
    return notes


# ------------------------------------------------------------------------------ chords
# style -> (bar patterns, gate in beats (None = hold to next hit), center offset, voices, velocity)
CHORD_PATTERNS: dict[str, tuple[list[str], float | None, int, int, int]] = {
    "organ_chops": (["..x...x.d.x..x..", "..x..x....x...xd"], 0.2, 2, 4, 96),
    "house_piano_stabs": (["X..x..x...x..x..", "X..x..x..x..x..."], 0.27, 4, 4, 104),
    "funk_chops": (["x..x.x..x.xx..x.", "..x.xx..x..x.x.x"], 0.11, 7, 3, 92),
    "rhodes_comp": (["x.....x.....x...", "..x.....x.x....."], None, 2, 4, 78),
    "offbeat_stabs": (["..x...x...x...x."], 0.2, 4, 4, 94),
    "reggae_skank": (["....x.......x...", "....x.......x.x."], 0.22, 4, 3, 92),
    "trance_gate": (["x.xx.xx.x.xx.xx."], 0.17, 0, 4, 90),
    "pulse_8ths": (["X.x.x.x.X.x.x.x."], 0.33, 0, 3, 88),
    "garage_stabs": (["x.....x..x....x.", "..x...x..x...x.."], 0.24, 4, 4, 98),
    "brass_hits": (["X.........x.x...", "......x.....X..."], 0.3, 5, 4, 108),
}
_SUSTAIN_STYLES = {"disco_pad": (0, 4, 84), "sustained_pad": (0, 4, 78), "string_swells": (7, 4, 80),
                   "piano_ballad": (0, 4, 82)}


def _voicings(tl: ChordTimeline, total: float, center: int, voices: int) -> list[tuple[float, float, Chord, list[int]]]:
    out, prev = [], None
    for start, dur, ch in tl.spans(total):
        v = voice_chord(ch, center, prev, voices)
        prev = v
        out.append((start, dur, ch, v))
    return out


def _chords(style: str, tl: ChordTimeline, bars: int, octave: int, density: float, rng: random.Random) -> list[NoteEvent]:
    total = bars * 4.0
    notes: list[NoteEvent] = []
    if style in _SUSTAIN_STYLES:
        off, voices, vel = _SUSTAIN_STYLES[style]
        for start, dur, ch, v in _voicings(tl, total, 60 + off + 12 * octave, voices):
            if style == "piano_ballad":                    # re-strike every bar, rolled slightly
                t = start
                while t < start + dur - 1e-6:
                    d = min(4.0, start + dur - t)
                    for i, p in enumerate(v):
                        notes.append(_note(t + i * 0.035, d - 0.1, p, vel - 4 * i + rng.randint(-4, 4)))
                    notes.append(_note(t, d - 0.1, v[0] - 12, vel - 6))
                    t += 4.0
            else:
                for p in v:
                    notes.append(_note(start, dur - 0.04, p, vel + rng.randint(-4, 4)))
                if density >= 0.7 and style != "string_swells":
                    notes.append(_note(start, dur - 0.04, v[0] + 12, vel - 14))
        return notes
    pats, gate, off, voices, vel = CHORD_PATTERNS.get(style, CHORD_PATTERNS["offbeat_stabs"])
    spans = _voicings(tl, total, 60 + off + 12 * octave, voices)

    def voicing_at(t: float) -> list[int]:
        for start, dur, _ch, v in spans:
            if start <= t < start + dur:
                return v
        return spans[-1][3]

    for bar in range(bars):
        hits = _hits(pats[bar % len(pats)], density)
        for j, (step, hv) in enumerate(hits):
            t = bar * 4 + step * 0.25
            if gate is None:
                nxt = hits[j + 1][0] * 0.25 + bar * 4 if j + 1 < len(hits) else (bar + 1) * 4.0
                d = max(0.25, (nxt - t) * 0.92)
            else:
                d = gate
            v = voicing_at(t)
            for p in v:
                notes.append(_note(t, d, p, vel * hv / 98.0 + rng.randint(-5, 5)))
    return notes


# ------------------------------------------------------------------------------ guitars
# 16 steps per bar: D / d = down-stroke (accented / normal), U / u = up-stroke, x = muted scratch
# style -> (bar patterns, ring in beats (None = until the next stroke), strings used, power chord, velocity)
STRUM_PATTERNS: dict[str, tuple[list[str], float | None, int, bool, int]] = {
    "guitar_strum": (["D...d.u...u.d.u.", "D...d.u.d.u.d.u."], None, 6, False, 92),
    "guitar_slow_strum": (["D.......d...u...", "D.....u.d......."], None, 6, False, 84),
    "guitar_funk_chops": (["x.Dx.xUx.Dx.xU.x", "D.xUx.Dx.x.DxUx."], 0.14, 4, False, 98),
    "guitar_skank": (["..U...U...U...U.", "..U...U...U..uU."], 0.2, 4, False, 94),
    "power_chords": (["D.d.d.d.D.d.d.d.", "D.d.d.d.D.d.D.D."], 0.42, 3, True, 104),
    "palm_mute_chug": (["D.ddD.ddD.ddD.d.", "D.ddD.ddD.D.DDdd"], 0.17, 3, True, 108),
}


def guitar_voicing(ch: Chord, octave: int = 0, power: bool = False) -> list[int]:
    """Six strings, low to high, the way the chord sits under the fingers (barre shape)."""
    root = 40 + (ch.root - 40) % 12 + 12 * octave          # the root on the low E or A string
    if power:
        return [root, root + 7, root + 12]
    seventh = ch.seventh
    v = [root, root + ch.fifth, root + (seventh if seventh is not None else 12), root + 12 + ch.third,
         root + 12 + ch.fifth, root + 24]
    return v


def _guitar(style: str, tl: ChordTimeline, bars: int, octave: int, density: float, rng: random.Random,
            bpm: float) -> list[NoteEvent]:
    total = bars * 4.0
    notes: list[NoteEvent] = []
    spread = 0.013 * bpm / 60.0                              # ~13 ms between strings, in beats
    if style == "guitar_fingerpick":
        # Travis picking: the thumb alternates root and fifth, the fingers answer on the off-beats
        for bar in range(bars):
            for step in range(0, 16, 2):
                t = bar * 4 + step * 0.25
                v = guitar_voicing(tl.chord_at(t), octave)
                if step % 4 == 0:
                    p = v[0] if step % 8 == 0 else v[1]
                    notes.append(_note(t, 1.9, p, 96 + rng.randint(-4, 4)))
                    if step == 0:
                        notes.append(_note(t, 3.0, v[5], 84 + rng.randint(-4, 4)))
                elif density >= 0.2 or step % 8 == 2:
                    finger = (v[3], v[4], v[5], v[4])[(step // 4 + bar) % 4]
                    notes.append(_note(t, 1.4, finger, 78 + rng.randint(-6, 6)))
                    if density >= 0.75 and step % 8 == 6:
                        notes.append(_note(t + 0.25, 1.0, v[3], 66 + rng.randint(-5, 5)))
        return notes
    pats, ring, strings, power, vel = STRUM_PATTERNS[style]
    for bar in range(bars):
        row = pats[bar % len(pats)]
        hits = [(i, c) for i, c in enumerate(row[:16]) if c != "."]
        for j, (step, c) in enumerate(hits):
            if c == "x" and density < 0.3:
                continue
            t = bar * 4 + step * 0.25
            v = guitar_voicing(tl.chord_at(t), octave, power)
            nxt = bar * 4 + hits[j + 1][0] * 0.25 if j + 1 < len(hits) else (bar + 1) * 4.0
            d = max(0.2, (nxt - t) * 0.96) if ring is None else ring
            up = c in "Uu"
            if c == "x":                                     # left hand lifts: a pitched click
                chosen, d, level = v[-3:], 0.06, 0.55
            elif up:
                chosen, level = v[-min(4, strings):], 0.8 if c == "u" else 0.92
            else:
                chosen, level = (v[:strings] if power else v[-strings:]), 1.0 if c == "D" else 0.84
            order = list(reversed(chosen)) if up else chosen
            for k, pitch in enumerate(order):
                notes.append(_note(t + k * spread, d, pitch, vel * level - 2 * k + rng.randint(-5, 5)))
    return notes


# ------------------------------------------------------------------------------ pianos
def _piano(style: str, tl: ChordTimeline, bars: int, octave: int, density: float, rng: random.Random) -> list[NoteEvent]:
    total = bars * 4.0
    notes: list[NoteEvent] = []
    spans = _voicings(tl, total, 62 + 12 * octave, 4)

    def at(t: float):
        for start, dur, ch, v in spans:
            if start <= t < start + dur:
                return ch, v
        return spans[-1][2], spans[-1][3]

    for bar in range(bars):
        b0 = bar * 4.0
        if style == "piano_pop":
            # left hand: root in octaves on 1, pushed again before 3; right hand: the chord in fours with a push
            for step, vel in ((0, 98), (6, 80), (8, 90)) + (((14, 76),) if density >= 0.6 else ()):
                ch, v = at(b0 + step * 0.25)
                low = 36 + ch.bass + 12 * octave
                notes.append(_note(b0 + step * 0.25, 1.4, low, vel + rng.randint(-4, 4)))
                if step == 0:
                    notes.append(_note(b0, 1.9, low - 12, vel - 10))
            right = "x...x...x...x.x." if bar % 2 == 0 else "x...x..x..x.x..."
            for step, hv in _hits(right, density):
                ch, v = at(b0 + step * 0.25)
                for i, pitch in enumerate(v):
                    notes.append(_note(b0 + step * 0.25 + i * 0.008, 0.95, pitch, 86 * hv / 98.0 - 3 * i + rng.randint(-5, 5)))
        elif style == "piano_stride":
            for beat in range(4):
                ch, v = at(b0 + beat)
                if beat % 2 == 0:                            # bass note (root, then fifth)
                    low = 36 + ch.bass + 12 * octave + (7 if beat == 2 else 0)
                    notes.append(_note(b0 + beat, 0.9, low, 96 + rng.randint(-4, 4)))
                    notes.append(_note(b0 + beat, 0.9, low - 12, 84))
                else:                                        # chord in the middle of the keyboard
                    for pitch in v[:3]:
                        notes.append(_note(b0 + beat, 0.45, pitch - 12 if pitch > 66 else pitch, 80 + rng.randint(-5, 5)))
                    if density >= 0.6:
                        notes.append(_note(b0 + beat + 0.5, 0.3, v[-1], 70 + rng.randint(-5, 5)))
        else:                                                # piano_broken_chords
            for step in range(8):
                t = b0 + step * 0.5
                ch, v = at(t)
                root = 48 + ch.bass + 12 * octave
                ladder = [root - 12, root - 12 + ch.fifth, root, root + ch.third, root + ch.fifth, root + ch.third, root, root - 12 + ch.fifth]
                if density < 0.3 and step % 2 == 1:
                    continue
                notes.append(_note(t, 1.6, ladder[step], (88 if step % 4 == 0 else 72) + rng.randint(-5, 5)))
            ch, v = at(b0)
            notes.append(_note(b0, 3.6, v[-1] + (12 if v[-1] < 72 else 0), 80 + rng.randint(-4, 4)))
            if density >= 0.55:
                ch2, v2 = at(b0 + 2)
                notes.append(_note(b0 + 2.5, 1.4, v2[-2] + (12 if v2[-2] < 70 else 0), 70 + rng.randint(-4, 4)))
    return notes


# ------------------------------------------------------------------------------ bass
# tokens: R root, r root +1 oct, 5 fifth, 3 third, 7 seventh (or octave-2), 6 sixth,
#         g ghost/dead note, a chromatic approach into the next chord's root
# rows: (step, token, gate in 16ths, velocity)
BASS_PATTERNS: dict[str, list[list[tuple]]] = {
    "synth_bass_octaves": [[(s, "R" if s % 4 == 0 else "r", 1.7, 108 if s % 4 == 0 else 92) for s in range(0, 16, 2)]],
    "root_eighths": [[(s, "R", 1.6, 110 if s % 4 == 0 else 92) for s in range(0, 16, 2)]],
    "funk_slap_bass": [
        [(0, "R", 1.5, 114), (3, "g", 0.5, 50), (6, "r", 0.8, 120), (8, "g", 0.5, 48), (10, "R", 1.0, 104),
         (12, "7", 1.0, 100), (14, "r", 0.8, 118), (15, "a", 0.8, 92)],
        [(0, "R", 1.5, 114), (2, "g", 0.5, 50), (3, "R", 0.8, 98), (6, "r", 0.8, 120), (9, "5", 1.0, 100),
         (10, "7", 1.0, 102), (12, "r", 0.6, 122), (14, "5", 0.8, 96), (15, "a", 0.8, 94)],
    ],
    "funk_fingered": [
        [(0, "R", 2.0, 110), (3, "R", 1.0, 92), (6, "5", 1.6, 100), (8, "g", 0.6, 50), (10, "R", 1.0, 100),
         (11, "r", 1.0, 106), (14, "7", 1.6, 98)],
        [(0, "R", 2.0, 110), (3, "5", 1.0, 92), (4, "7", 1.6, 98), (7, "r", 1.0, 106), (10, "R", 1.6, 100),
         (13, "5", 1.0, 94), (15, "a", 0.9, 92)],
    ],
    "house_offbeat_bass": [[(2, "R", 1.7, 108), (6, "R", 1.7, 104), (10, "R", 1.7, 108), (14, "R", 1.7, 104)],
                           [(2, "R", 1.7, 108), (6, "R", 1.7, 104), (10, "R", 1.7, 108), (14, "r", 1.4, 100)]],
    "deep_house_bass": [[(0, "R", 2.6, 112), (3, "R", 1.6, 96), (6, "r", 1.6, 102), (10, "R", 2.0, 104), (13, "5", 1.8, 96)],
                        [(0, "R", 2.6, 112), (3, "R", 1.6, 96), (6, "7", 1.6, 100), (10, "R", 2.0, 104), (14, "a", 1.6, 94)]],
    "walking_bass": [[(0, "R", 3.6, 104), (4, "3", 3.6, 94), (8, "5", 3.6, 98), (12, "a", 3.6, 96)],
                     [(0, "R", 3.6, 104), (4, "5", 3.6, 94), (8, "7", 3.6, 98), (12, "a", 3.6, 96)]],
    "rolling_16th": [[(s, "R", 0.8, 104 if s % 4 == 1 else 90) for s in range(16) if s % 4 != 0]],
    "picked_eighths": [[(s, "R", 1.5, 112 if s % 4 == 0 else 96) for s in range(0, 16, 2)],
                       [(0, "R", 1.5, 112), (2, "R", 1.5, 96), (4, "R", 1.5, 108), (6, "R", 1.5, 96), (8, "R", 1.5, 112),
                        (10, "R", 1.5, 96), (12, "5", 1.5, 104), (14, "a", 1.5, 100)]],
    "reggae_bass": [[(0, "R", 2.6, 108), (3, "R", 1.0, 90), (6, "5", 1.8, 98), (8, "R", 2.6, 104), (11, "3", 1.0, 92),
                     (14, "5", 1.8, 96)]],
    "boom_bap_bass": [[(0, "R", 5.0, 110), (7, "r", 1.0, 92), (10, "R", 3.0, 104), (14, "a", 1.8, 94)],
                      [(0, "R", 5.0, 110), (6, "5", 1.6, 94), (10, "R", 3.0, 104)]],
    "trap_808_bass": [[(0, "R", 6.4, 116), (6, "R", 6.6, 106), (13, "7", 3.2, 104)],
                      [(0, "R", 3.2, 116), (3, "R", 3.2, 104), (6, "R", 7.8, 108), (14, "r", 2.2, 100)]],
    "motown_bass": [[(0, "R", 2.6, 108), (3, "5", 1.0, 94), (4, "6", 1.8, 98), (6, "r", 1.8, 104), (8, "R", 2.6, 104),
                     (11, "5", 1.0, 94), (12, "3", 1.8, 98), (14, "a", 1.8, 96)]],
}
_LONG_BASS = {"sub_long": 104, "reese_long": 100}


def _bass_pitch(tok: str, ch: Chord, nxt: Chord, base: int) -> int:
    root = bass_note(ch, base)
    if tok == "R" or tok == "g":
        return root
    if tok == "r":
        return root + 12
    if tok == "5":
        return root + ch.fifth if root + ch.fifth <= base + 19 else root + ch.fifth - 12
    if tok == "3":
        return root + ch.third
    if tok == "6":
        return root + 9
    if tok == "7":
        sev = ch.seventh if ch.seventh is not None else 10
        return root + sev
    if tok == "a":
        target = bass_note(nxt, base)
        return target - 1 if target - 1 >= 28 else target + 1
    return root


def _bass(style: str, tl: ChordTimeline, bars: int, octave: int, density: float, rng: random.Random) -> list[NoteEvent]:
    base = 36 + 12 * octave
    total = bars * 4.0
    notes: list[NoteEvent] = []
    if style in _LONG_BASS:
        for start, dur, ch in tl.spans(total):
            t = start
            while t < start + dur - 1e-6:                 # re-strike on every bar line
                d = min(4.0 - (t % 4.0), start + dur - t)
                notes.append(_note(t, d - 0.06, bass_note(ch, base), _LONG_BASS[style]))
                t += d
        return notes
    if style == "acid_16th":
        prev = None
        for s in range(bars * 16):
            t = s * 0.25
            if rng.random() > 0.55 + density * 0.4 and s % 16 != 0:
                continue
            ch = tl.chord_at(t)
            tok = rng.choice("RRRRr57r3")
            p = _bass_pitch(tok, ch, tl.next_chord(t), base)
            slide = prev is not None and rng.random() < 0.25
            accent = rng.random() < 0.3
            notes.append(_note(t, 0.3 if slide else 0.17, p, 118 if accent else 88))
            prev = p
        return notes
    pats = BASS_PATTERNS.get(style, BASS_PATTERNS["root_eighths"])
    for bar in range(bars):
        for step, tok, gate, vel in pats[bar % len(pats)]:
            if tok == "g" and density < 0.3:
                continue
            t = bar * 4 + step * 0.25
            ch = tl.chord_at(t)
            p = _bass_pitch(tok, ch, tl.next_chord(t), base)
            notes.append(_note(t, 0.1 if tok == "g" else gate * 0.25, p, vel + rng.randint(-4, 4)))
    return notes


# ------------------------------------------------------------------------------ arps & melodies
def _arp(style: str, tl: ChordTimeline, bars: int, octave: int, density: float, rng: random.Random) -> list[NoteEvent]:
    total = bars * 4.0
    center = 72 + 12 * octave
    notes: list[NoteEvent] = []
    if style == "bell_ostinato" or style == "music_box":
        step = 0.75 if style == "bell_ostinato" else 0.5
        t, i = 0.0, 0
        while t < total - 1e-6:
            ch = tl.chord_at(t)
            tones = chord_tones(ch, center + 3, center + 19)
            if tones and (style == "bell_ostinato" or rng.random() < 0.55 + density * 0.45):
                p = tones[(i * 2 + (i // 3)) % len(tones)]
                notes.append(_note(t, 1.4 if style == "bell_ostinato" else 0.45, p, 82 + (14 if i % 4 == 0 else 0) + rng.randint(-6, 6)))
            t += step
            i += 1
        return notes
    if style == "guitar_arpeggio":
        order = (0, 2, 3, 4, 5, 4, 3, 2) if density < 0.7 else (0, 3, 4, 5, 2, 4, 5, 3)
        for bar in range(bars):
            for k in range(8):
                t = bar * 4 + k * 0.5
                v = guitar_voicing(tl.chord_at(t), octave + 1)
                notes.append(_note(t, 1.8, v[order[k]], (96 if k % 4 == 0 else 78) + rng.randint(-5, 5)))
        return notes
    if style == "harp_arpeggio":
        for bar in range(bars):
            tones = chord_tones(tl.chord_at(bar * 4.0), center - 22, center + 17)
            if not tones:
                continue
            run = tones + tones[-2:0:-1]
            steps = 16 if density >= 0.4 else 8
            for k in range(steps):
                t = bar * 4 + k * (4.0 / steps)
                tones_now = chord_tones(tl.chord_at(t), center - 22, center + 17) or tones
                run_now = tones_now + tones_now[-2:0:-1]
                pitch = run_now[k % len(run_now)]
                arc = math.sin(math.pi * (k % len(run_now)) / max(1, len(run_now) - 1))
                notes.append(_note(t, 2.5, pitch, 70 + 26 * arc + rng.randint(-4, 4)))
        return notes
    if style == "pluck_sequence":
        rhythm = rng.choice(["x.xx.x.x.xx.x.x.", "x..x.xx.x..x.x.x", "x.x.xx.xx.x.x.xx", "xx.x.x.xx.x.xx.x"])
        motif = [rng.randrange(0, 5) for _ in range(16)]
        for bar in range(bars):
            for step, vel in _hits(rhythm, density):
                t = bar * 4 + step * 0.25
                tones = chord_tones(tl.chord_at(t), center - 8, center + 9)
                if tones:
                    p = tones[motif[int(step) % 16] % len(tones)]
                    notes.append(_note(t, 0.2, p, 92 + (12 if step % 4 == 0 else 0) + rng.randint(-6, 6)))
        return notes

    rate = 0.5 if style == "arp_up_8th" else 0.25
    span_lo, span_hi = (center - 12, center + 12) if style != "arp_up_8th" else (center - 12, center + 5)
    i = 0
    last_sym = None
    seq: list[int] = []
    t = 0.0
    while t < total - 1e-6:
        ch = tl.chord_at(t)
        if ch.symbol != last_sym:
            tones = chord_tones(ch, span_lo, span_hi) or [center]
            if style == "arp_up_8th":
                seq = tones
            elif style == "arp_octaves_16th":
                r = min(tones, key=lambda p: (abs(p % 12 - ch.root), p))
                root = next((p for p in tones if p % 12 == ch.root), r)
                seq = [root, root + 12, root + ch.fifth, root + 12]
            elif style == "arp_random_16th":
                seq = [rng.choice(tones) for _ in range(16)]
            else:                                         # up then down ("sparkle")
                seq = tones + tones[-2:0:-1]
            last_sym, i = ch.symbol, 0
        if not (style == "arp_random_16th" and rng.random() > 0.6 + density * 0.4):
            accent = int(round(t / rate)) % 4 == 0
            notes.append(_note(t, rate * 0.85, seq[i % len(seq)], (100 if accent else 80) + rng.randint(-6, 6)))
        i += 1
        t += rate
    return notes


_CELLS = [  # one-bar rhythmic cells: (start step, length in 16ths)
    [(0, 3), (3, 3), (6, 2), (8, 6)],
    [(0, 2), (2, 2), (4, 4), (10, 2), (12, 4)],
    [(2, 2), (4, 2), (6, 4), (12, 2), (14, 2)],
    [(0, 6), (6, 2), (8, 4), (12, 4)],
    [(0, 4), (4, 2), (6, 2), (8, 2), (10, 6)],
    [(0, 3), (3, 3), (6, 4), (10, 2), (12, 2)],
]


def _melody(style: str, tl: ChordTimeline, bars: int, octave: int, density: float, rng: random.Random) -> list[NoteEvent]:
    total = bars * 4.0
    center = 72 + 12 * octave
    pcs = scale_pcs(tl.key, tl.mode)
    if style == "lead_riff":                               # pentatonic for instant attitude
        minor = 3 in [(p - pcs[0]) % 12 for p in pcs]
        pcs = [(pcs[0] + i) % 12 for i in ((0, 3, 5, 7, 10) if minor else (0, 2, 4, 7, 9))]
    ladder = [p for p in range(center - 10, center + 15) if p % 12 in pcs]
    notes: list[NoteEvent] = []
    if style == "counter_melody":
        prev = None
        for start, dur, ch in tl.spans(total):
            guides = [p for p in range(center - 7, center + 8) if (p - ch.root) % 12 in (ch.third, ch.seventh or ch.fifth)]
            guides = guides or ladder
            p = min(guides, key=lambda g: abs(g - (prev if prev is not None else center)))
            half = dur / 2 if dur >= 4 else dur
            notes.append(_note(start, half - 0.1, p, 84))
            if dur >= 4:
                step = min(ladder, key=lambda g: abs(g - (p + rng.choice((-2, 2)))))
                notes.append(_note(start + half, half - 0.1, step, 78))
            prev = p
        return notes

    def phrase(seed_bars: int) -> list[tuple[float, float, int]]:
        """(beat, dur, ladder index) motif."""
        idx = len(ladder) // 2 + rng.randint(-2, 2)
        out = []
        for b in range(seed_bars):
            for s, ln in rng.choice(_CELLS):
                if ln <= 2 and rng.random() > 0.45 + density * 0.6:
                    continue
                idx = max(0, min(len(ladder) - 1, idx + rng.choice((-2, -1, -1, 1, 1, 2, 3, -3) if ln < 4 else (-1, 1, 2, -2))))
                out.append((b * 4 + s * 0.25, ln * 0.25, idx))
        return out

    motif_bars = 1 if style == "lead_riff" else 2
    motif = phrase(motif_bars)
    for rep in range(math.ceil(bars / motif_bars)):
        answer = rep % 2 == 1
        for k, (b, d, idx) in enumerate(motif):
            t = rep * motif_bars * 4 + b
            if t >= total:
                break
            if answer and k >= len(motif) - 2:              # vary the tail of the answer phrase
                idx = max(0, min(len(ladder) - 1, idx + rng.choice((-2, -1, 1, 2))))
            p = ladder[idx]
            ch = tl.chord_at(t)
            if d >= 1.0 or (t % 4.0) < 1e-6:                # long & downbeat notes land on chord tones
                tones = chord_tones(ch, p - 3, p + 3)
                if tones:
                    p = min(tones, key=lambda c: abs(c - p))
            notes.append(_note(t, d * (0.95 if style != "vibes_melody" else 1.4), p, (104 if (t % 1.0) < 1e-6 else 90) + rng.randint(-6, 6)))
    return notes


# ------------------------------------------------------------------------------ entry point
def generate(style: str, song: SongState, role: str | None = None, length_bars: int = 4, octave: int = 0,
             density: float = 0.5, variation: int = 0) -> list[NoteEvent]:
    style = resolve_style(style, role)
    srole = STYLE_INFO[style][0]
    bars = max(1, min(32, int(length_bars)))
    density = max(0.0, min(1.0, float(density)))
    octave = max(-2, min(2, int(octave)))
    rng = random.Random(f"{style}:{variation}:{bars}")
    tl = ChordTimeline.from_song(song)
    gen = _SAME_AS.get(style, style)
    if srole in ("drums", "percussion"):
        notes = _drums(style, bars, density, rng)
    elif style in STRUM_PATTERNS or style == "guitar_fingerpick":
        notes = _guitar(style, tl, bars, octave, density, rng, float(song.bpm))
    elif style in ("piano_pop", "piano_stride", "piano_broken_chords"):
        notes = _piano(style, tl, bars, octave, density, rng)
    elif srole == "chords":
        notes = _chords(style, tl, bars, octave, density, rng)
    elif srole == "bass":
        notes = _bass(style, tl, bars, octave, density, rng)
    elif srole == "arp":
        notes = _arp(gen, tl, bars, octave, density, rng)
    else:
        notes = _melody(gen, tl, bars, octave, density, rng)
    total = bars * 4.0
    out = []
    for n in notes:
        if 0.0 <= n.beat < total:
            if n.beat + n.duration > total + 0.5 and srole not in ("drums", "percussion"):
                n = _note(n.beat, total - n.beat, n.pitch, n.velocity)
            out.append(n)
    out.sort(key=lambda n: (n.beat, n.pitch))
    return out
