"""The sound library: every engine, every preset, one catalog.

The agent, the sound browser and the engine all go through here: `sounds()` lists the library
with categories and tags, `resolve_sound()` turns whatever was asked for ("warm pad", "nylon
guitar", "something like a harp") into a concrete playable sound, `build_instrument()` makes
the instrument for a track, and `mutate()` invents variations of a sound.
"""
from __future__ import annotations

import difflib
import json
import random
import re
from pathlib import Path

import numpy as np

from backend.audio.instruments import (
    common, drum_synth, fm_piano, midi_out, organ_synth, plucked, poly_synth, sf2_engine, struck, voice_sampler,
    wavetable,
)
from backend.audio.instruments.audio_loop import AudioLoop
from backend.audio.instruments.base import NOTE_OFF, NOTE_ON, Instrument

__all__ = [
    "Instrument", "NOTE_ON", "NOTE_OFF", "CATEGORIES", "catalog", "sounds", "engine_info", "resolve",
    "resolve_sound", "patch_defaults", "patch_view", "structural_sig", "default_fx", "default_mix",
    "build_instrument", "mutate", "random_sound", "role_for", "display_name", "refresh",
]

CATEGORIES = ["Keys", "Organs", "Guitars", "Basses", "Pads", "Strings & Choir", "Brass & Winds", "Leads",
              "Plucks & Arps", "Bells & Mallets", "World", "Textures & FX", "Sampled voice", "Drums", "Percussion"]

_FM_META = {
    "m1_house_piano": ("Keys", "piano house 90s korg m1 bright stabs"),
    "rhodes": ("Keys", "electric piano rhodes tine warm soul"),
    "wurli": ("Keys", "electric piano wurlitzer reedy gritty"),
    "dx_epiano": ("Keys", "electric piano dx7 80s ballad glassy"),
    "clav": ("Keys", "clavinet funk percussive stevie"),
    "slap_bass": ("Basses", "slap funk popping bass guitar"),
    "fm_bass": ("Basses", "fm solid punchy 80s"),
    "finger_bass": ("Basses", "fingered round bass guitar"),
    "pluck_fm": ("Plucks & Arps", "fm pluck clean digital"),
    "glass_bell": ("Bells & Mallets", "bell glass fm clear"),
    "music_box": ("Bells & Mallets", "music box tiny sweet"),
    "marimba": ("Bells & Mallets", "marimba fm woody"),
    "vibes": ("Bells & Mallets", "vibraphone fm jazzy"),
    "kalimba": ("Bells & Mallets", "kalimba fm thumb piano"),
    "fm_brass": ("Brass & Winds", "brass fm synth 80s"),
}
_ORGAN_META = {
    "hammond_b3": ("Organs", "hammond drawbar classic rotary"),
    "jazz_organ": ("Organs", "jazz percussive jimmy smith"),
    "gospel_organ": ("Organs", "gospel full church soul"),
    "rock_organ": ("Organs", "rock overdriven deep purple"),
    "soul_organ": ("Organs", "soul mellow booker t"),
    "soft_organ": ("Organs", "soft flute gentle"),
    "house_organ": ("Organs", "house 90s percussive stab"),
    "reggae_organ": ("Organs", "reggae bubble skank"),
    "church_organ": ("Organs", "church pipe cathedral"),
}

_STD_SPECS: list[dict] = []
_FM_KNOBS = dict(attack="Attack", decay="Decay", sustain="Sustain", release="Release", cutoff="Brightness",
                 detune="Detune")
_ORGAN_KNOBS = dict(attack="Key click softness", release="Release", cutoff="Tone", detune="Chorus depth")

# engine -> everything the library needs to know about it
ENGINES: dict[str, dict] = {
    "poly_synth": dict(name="Analog synth", about="Two oscillators, per-voice filter, LFO: classic subtractive sounds.",
                       mod=poly_synth, cls=poly_synth.PolySynth, tag="synth analog"),
    "wavetable": dict(name="Wavetable synth", about="Morphing wavetables: evolving, vocal, glassy, digital.",
                      mod=wavetable, cls=wavetable.WavetableSynth, tag="synth wavetable digital"),
    "plucked": dict(name="String model", about="Physically modelled plucked strings: guitars, basses, harps.",
                    mod=plucked, cls=plucked.PluckedString, tag="physical acoustic string"),
    "struck": dict(name="Piano & mallet model", about="Modal synthesis: pianos, mallets, bells, bowls.",
                   mod=struck, cls=struck.StruckModal, tag="physical acoustic"),
    "fm_piano": dict(name="FM keys", about="FM synthesis: electric pianos, house piano, bells, slap bass.",
                     mod=fm_piano, cls=fm_piano.FMSynth, tag="fm electric", meta=_FM_META, knobs=_FM_KNOBS),
    "organ": dict(name="Drawbar organ", about="Tonewheel organ with percussion and scanner chorus.",
                  mod=organ_synth, cls=organ_synth.OrganSynth, tag="organ", meta=_ORGAN_META, knobs=_ORGAN_KNOBS),
    "drum_synth": dict(name="Drum machine", about="Synthesised kits on the General MIDI drum map.",
                       mod=drum_synth, cls=drum_synth.DrumSynth, tag="drums", knobs={}),
    "voice_sampler": dict(name="Voice sampler", about="Plays a note you recorded across the keyboard.",
                          mod=voice_sampler, cls=voice_sampler.VoiceSampler, tag="sampled voice"),
}
_BUILTIN = {eng: e["mod"].PRESETS for eng, e in ENGINES.items()}
_PARAM_ENGINES = ("poly_synth", "wavetable", "plucked", "struck", "voice_sampler")


def _meta(engine: str, preset: str) -> tuple[str, str]:
    e = ENGINES[engine]
    m = e.get("meta") or getattr(e["mod"], "META", {})
    return m.get(preset, ("Textures & FX", ""))


# friendly words the model (or a human) might say -> (engine, preset)
_ALIASES = {
    "hammond": ("organ", "hammond_b3"), "b3": ("organ", "hammond_b3"), "organ": ("organ", "hammond_b3"),
    "hammond_organ": ("organ", "hammond_b3"), "organ_chops": ("organ", "hammond_b3"),
    "house_piano": ("fm_piano", "m1_house_piano"), "m1_piano": ("fm_piano", "m1_house_piano"),
    "house_piano_stabs": ("fm_piano", "m1_house_piano"),
    "piano": ("struck", "grand_piano"), "acoustic_piano": ("struck", "grand_piano"), "grand": ("struck", "grand_piano"),
    "upright": ("struck", "upright_piano"), "felt": ("struck", "felt_piano"), "soft_piano": ("struck", "felt_piano"),
    "lofi_piano": ("struck", "felt_piano"), "pop_piano": ("struck", "bright_piano"),
    "electric_piano": ("fm_piano", "rhodes"), "epiano": ("fm_piano", "rhodes"), "ep": ("fm_piano", "rhodes"),
    "wurlitzer": ("fm_piano", "wurli"), "clavinet": ("fm_piano", "clav"), "bell": ("fm_piano", "glass_bell"),
    "bells": ("struck", "tubular_bells"), "chimes": ("struck", "tubular_bells"), "vibraphone": ("struck", "vibraphone"),
    "glock": ("struck", "glockenspiel"), "steel_pan": ("struck", "steel_drum"), "hang": ("struck", "handpan"),
    "slap": ("fm_piano", "slap_bass"), "funk_slap_bass": ("fm_piano", "slap_bass"),
    "live_bass": ("plucked", "electric_bass"), "bass_guitar": ("plucked", "electric_bass"),
    "double_bass": ("plucked", "upright_bass"), "jazz_bass": ("plucked", "upright_bass"),
    "bass": ("poly_synth", "synth_bass"), "synth_bass_octaves": ("poly_synth", "synth_bass"),
    "acid": ("poly_synth", "acid_bass"), "303": ("poly_synth", "acid_bass"), "sub": ("poly_synth", "sub_bass"),
    "808_bass": ("poly_synth", "long_808"), "reese": ("poly_synth", "reese_bass"),
    "guitar": ("plucked", "steel_guitar"), "acoustic_guitar": ("plucked", "steel_guitar"),
    "classical_guitar": ("plucked", "nylon_guitar"), "spanish_guitar": ("plucked", "nylon_guitar"),
    "electric_guitar": ("plucked", "clean_electric"), "clean_guitar": ("plucked", "clean_electric"),
    "rhythm_guitar": ("plucked", "funk_guitar"), "lead_guitar": ("plucked", "overdrive_guitar"),
    "rock_guitar": ("plucked", "crunch_guitar"), "distorted_guitar": ("plucked", "distortion_guitar"),
    "metal_guitar": ("plucked", "distortion_guitar"), "power_chords": ("plucked", "distortion_guitar"),
    "muted_guitar": ("plucked", "muted_electric"), "12_string": ("plucked", "twelve_string"),
    "harp": ("plucked", "concert_harp"),
    "pad": ("poly_synth", "disco_pad"), "strings": ("poly_synth", "string_machine"),
    "synth_strings": ("poly_synth", "string_machine"), "string_section": ("wavetable", "ensemble_strings"),
    "choir": ("wavetable", "space_choir"), "voices": ("wavetable", "space_choir"),
    "flute": ("wavetable", "wave_flute"), "sax": ("wavetable", "reed_lead"), "clarinet": ("wavetable", "reed_lead"),
    "horns": ("wavetable", "wave_brass"),
    "saw": ("poly_synth", "supersaw"), "brass": ("poly_synth", "brass_stab"), "lead": ("poly_synth", "lead_saw"),
    "arp": ("poly_synth", "sparkle_arp"), "sparkle_arp_16th": ("poly_synth", "sparkle_arp"),
    "stab": ("poly_synth", "synth_stab"),
    "drums": ("drum_synth", "909_drums"), "909": ("drum_synth", "909_drums"), "808": ("drum_synth", "808_drums"),
    "house_909": ("drum_synth", "909_drums"), "live_kit": ("drum_synth", "live_drums"),
    "acoustic_drums": ("drum_synth", "live_drums"), "disco_kit": ("drum_synth", "disco_drums"),
    "lofi_kit": ("drum_synth", "lofi_drums"), "trap_kit": ("drum_synth", "trap_drums"),
    "tamb": ("drum_synth", "tambourine"), "tambourine_16th": ("drum_synth", "tambourine"),
    "perc": ("drum_synth", "percussion"),
}

_ROLE_FALLBACK = {
    "chords": ("poly_synth", "disco_pad"), "bass": ("poly_synth", "synth_bass"),
    "melody": ("poly_synth", "lead_saw"), "arp": ("poly_synth", "sparkle_arp"),
    "drums": ("drum_synth", "909_drums"), "percussion": ("drum_synth", "percussion"),
    "vocal": ("audio_loop", "vocal"),
}
_ENGINE_DEFAULT = {"poly_synth": "disco_pad", "wavetable": "vowel_pad", "plucked": "steel_guitar",
                   "struck": "grand_piano", "fm_piano": "m1_house_piano", "organ": "hammond_b3",
                   "drum_synth": "909_drums", "voice_sampler": "my_voice"}
# what a role is allowed to fall back onto, by category
_ROLE_CATS = {"bass": {"Basses"}, "drums": {"Drums"}, "percussion": {"Percussion", "Drums"}}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").strip().lower()).strip("_")


def display_name(preset: str) -> str:
    return " ".join(w.upper() if w in ("fm", "dx", "pwm", "ep", "uk", "dnb") or w[:1].isdigit() else w.capitalize()
                    for w in (preset or "").split("_"))


def role_for(engine: str, cat: str, preset: str = "", drums: bool = False) -> str:
    """The natural job of a sound in a band."""
    if cat == "Drums" or drums:
        return "drums"
    if cat == "Percussion":
        return "percussion" if engine == "drum_synth" else "melody"
    if cat == "Basses":
        return "bass"
    if cat == "Leads":
        return "chords" if any(w in preset for w in ("supersaw", "trance")) else "melody"
    if cat == "Plucks & Arps":
        return "chords" if "stab" in preset else "arp"
    if cat == "Brass & Winds":
        return "chords" if any(w in preset for w in ("stab", "section", "brass")) else "melody"
    if cat in ("Bells & Mallets", "World"):
        return "arp" if cat == "Bells & Mallets" else "melody"
    return "chords"


_sounds: list[dict] | None = None
_by_id: dict[str, dict] = {}


def refresh() -> None:
    """Forget cached library data (after SoundFonts were added)."""
    global _sounds
    _sounds = None
    sf2_engine.soundfonts(refresh=True)
    sf2_engine.library(refresh=True)


def sounds() -> list[dict]:
    """The whole library as browser entries (wire format: SoundEntry)."""
    global _sounds
    if _sounds is not None:
        return _sounds
    out: list[dict] = []
    for eng, e in ENGINES.items():
        for preset in e["mod"].PRESETS:
            cat, tags = _meta(eng, preset)
            out.append({"id": f"{eng}/{preset}", "engine": eng, "preset": preset, "name": display_name(preset),
                        "cat": cat, "tags": (tags + " " + e["tag"]).split(), "role": role_for(eng, cat, preset)})
    if sf2_engine.available() is not None:
        many = len(sf2_engine.soundfonts()) > 1
        for slug, v in sf2_engine.library().items():
            tags = ["sampled", "real"] + ([_norm(Path(v["file"]).stem)] if many else [])
            out.append({"id": f"sf2/{slug}", "engine": "sf2", "preset": slug, "name": v["name"], "cat": v["cat"],
                        "tags": tags, "role": role_for("sf2", v["cat"], slug, v["drums"]),
                        "sf2_file": v["file"], "sf2_bank": v["bank"], "sf2_program": v["program"]})
    order = {c: i for i, c in enumerate(CATEGORIES)}
    out.sort(key=lambda s: (order.get(s["cat"], 99), s["engine"] == "sf2", s["name"].lower()))
    _by_id.clear()
    _by_id.update({s["id"]: s for s in out})
    _sounds = out
    return out


def catalog() -> dict[str, list[str]]:
    cat = {eng: list(presets) for eng, presets in _BUILTIN.items()}
    if sf2_engine.available() is not None:
        cat["sf2"] = list(sf2_engine.library())
    if midi_out.available():
        cat["midi_out"] = ["external"]
    cat["audio_loop"] = ["vocal"]
    return cat


def engine_info() -> list[dict]:
    """Wire format: EngineInfo[] (what the inspector shows for each engine)."""
    std = dict(attack="Attack", decay="Decay", sustain="Sustain", release="Release", cutoff="Brightness",
               resonance="Resonance", detune="Detune")
    out = []
    for eng, e in ENGINES.items():
        mod = e["mod"]
        out.append({"id": eng, "name": e["name"], "about": e["about"],
                    "knobs": e.get("knobs", getattr(mod, "KNOBS", std)), "params": getattr(mod, "SPECS", [])})
    out.append({"id": "sf2", "name": "Sampled", "about": "Real recorded instruments from the SoundFont library.",
                "knobs": {}, "params": []})
    out.append({"id": "audio_loop", "name": "Voice loop", "about": "A recorded take, locked to the bar.",
                "knobs": {}, "params": []})
    out.append({"id": "midi_out", "name": "External MIDI", "about": "Plays an instrument in another program.",
                "knobs": {}, "params": []})
    return out


# ------------------------------------------------------------------ finding a sound
def _score(entry: dict, words: list[str]) -> float:
    name = entry["preset"].split("_")
    sc = 0.0
    for w in words:
        if w in name:
            sc += 3.0
        elif any(w in n or n in w for n in name if len(n) > 2 and len(w) > 2):
            sc += 1.5
        elif w in entry["tags"]:
            sc += 1.2
        elif w in _norm(entry["cat"]).split("_"):
            sc += 1.0
    return sc - 0.01 * len(name)


def search(query: str, role: str | None = None, engine: str | None = None) -> dict | None:
    """Best library entry for a free-text description, or None when nothing fits."""
    words = [w for w in _norm(query).split("_") if w and w not in ("a", "the", "sound", "like", "with", "and", "of")]
    if not words:
        return None
    # plural / singular: "pads" finds "pad"
    words += [w[:-1] for w in words if w.endswith("s") and len(w) > 3]
    best, best_sc = None, 1.4
    want_cats = _ROLE_CATS.get(role or "")
    for s in sounds():
        if engine and s["engine"] != engine:
            continue
        sc = _score(s, words)
        if s["engine"] == "sf2":
            sc -= 0.3                                   # prefer the modelled engines on a tie
        if want_cats and s["cat"] in want_cats:
            sc += 0.6
        if sc > best_sc:
            best, best_sc = s, sc
    return best


def resolve_sound(engine: str | None, preset: str | None, role: str = "chords") -> dict:
    """Turn whatever was asked for into a concrete, playable sound:
    {engine, preset, sf2_file, sf2_bank, sf2_program}."""
    eng, pre = resolve(engine, preset, role)
    out = {"engine": eng, "preset": pre, "sf2_file": None, "sf2_bank": None, "sf2_program": None}
    if eng == "sf2":
        hit = sf2_engine.lookup(pre, role in ("drums", "percussion"))
        if hit is not None:
            out.update(preset=next((k for k, v in sf2_engine.library().items() if v is hit), pre),
                       sf2_file=hit["file"], sf2_bank=hit["bank"], sf2_program=hit["program"])
    return out


def resolve(engine: str | None, preset: str | None, role: str = "chords") -> tuple[str, str]:
    """-> (engine, preset), never failing."""
    if preset and "/" in preset:                        # a library id: "engine/preset"
        engine, preset = preset.split("/", 1)
    engine, preset = _norm(engine or ""), _norm(preset or "")
    if engine == "audio_loop":
        return "audio_loop", preset or "vocal"
    if engine == "midi_out":
        return ("midi_out", preset or "external") if midi_out.available() else _ROLE_FALLBACK.get(role, _ROLE_FALLBACK["chords"])
    if engine == "sf2":
        if sf2_engine.available() is not None:
            return "sf2", preset or ("standard_kit" if role in ("drums", "percussion") else "piano")
        engine = ""                                     # no SoundFont: find the closest modelled sound
    if engine in _BUILTIN and preset in _BUILTIN[engine]:
        return engine, preset
    for eng, presets in _BUILTIN.items():               # right preset, wrong engine
        if preset in presets:
            return eng, preset
    if preset in _ALIASES:
        return _ALIASES[preset]
    if not engine and sf2_engine.available() is not None and preset in sf2_engine.library():
        return "sf2", preset
    pool = _BUILTIN[engine] if engine in _BUILTIN else {k: None for presets in _BUILTIN.values() for k in presets}
    match = difflib.get_close_matches(preset, list(pool), n=1, cutoff=0.72) if preset else []
    if match:
        for eng, presets in _BUILTIN.items():
            if match[0] in presets and (engine not in _BUILTIN or eng == engine):
                return eng, match[0]
    hit = search(preset, role, engine if engine in _BUILTIN else None) if preset else None
    if hit is not None:
        return hit["engine"], hit["preset"]
    for word, target in _ALIASES.items():               # "funky slap bass" -> slap
        if preset and len(word) > 2 and (word in preset or preset in word):
            return target
    if engine in _BUILTIN:
        return engine, _ENGINE_DEFAULT[engine]
    return _ROLE_FALLBACK.get(role, _ROLE_FALLBACK["chords"])


def random_sound(like: dict | None = None, cat: str | None = None, role: str | None = None,
                 rng: random.Random | None = None, exclude: str = "") -> dict | None:
    """Another sound of the same category (or for the same role)."""
    rng = rng or random
    cat = cat or (like or {}).get("cat")
    pool = [s for s in sounds() if s["id"] != exclude and s["engine"] != "voice_sampler"
            and (s["cat"] == cat if cat else (role is None or s["role"] == role))]
    return rng.choice(pool) if pool else None


def entry(engine: str, preset: str) -> dict | None:
    sounds()
    return _by_id.get(f"{engine}/{preset}")


# ------------------------------------------------------------------ patches
_PATCH_KEYS = common.STD_KEYS


def patch_defaults(engine: str, preset: str) -> dict:
    """The preset's own envelope/tone values, so swapping presets resets them sensibly."""
    p = _BUILTIN.get(engine, {}).get(preset)
    if not p:
        return {}
    return {k: p[k] for k in _PATCH_KEYS if k in p}


def patch_view(patch) -> dict:
    """Effective value of every inspector control for this patch (for the UI)."""
    if patch.engine not in _PARAM_ENGINES:
        return {}
    mod = ENGINES[patch.engine]["mod"]
    base = mod.PRESETS.get(patch.preset)
    if base is None:
        return {}
    return common.view(base, patch, mod.RANGES, mod.CHOICES, mod.SPECS)


def structural_sig(patch) -> tuple:
    """Parameter values that need a new instrument when they change (voice counts, tables ...)."""
    if patch.engine not in _PARAM_ENGINES:
        return ()
    mod = ENGINES[patch.engine]["mod"]
    base = mod.PRESETS.get(patch.preset)
    if base is None:
        return ()
    return common.structural_sig(base, patch, mod.RANGES, mod.CHOICES, getattr(mod, "STRUCTURAL", ()))


def clean_params(engine: str, preset: str, params: dict) -> dict:
    """Keep only overrides this engine understands (so junk never piles up in a session)."""
    if engine not in _PARAM_ENGINES or not params:
        return {}
    mod = ENGINES[engine]["mod"]
    base = mod.PRESETS.get(preset) or {}

    class _P:
        pass
    probe = _P()
    for k in common.STD_KEYS:
        setattr(probe, k, base.get(k, 0.5))
    probe.params = params
    eff = common.effective(base, probe, mod.RANGES, mod.CHOICES)
    out = {}
    for k in params:
        if k in base and k not in common.STD_KEYS and eff.get(k) != base.get(k):
            v = eff[k]
            out[k] = "none" if v is None else v
    return out


def mutate(patch, amount: float = 0.35, rng: random.Random | None = None) -> tuple[dict, dict]:
    """A variation of the current sound: -> (standard knob updates, params overrides).

    Every continuous control moves by up to `amount` of its range; now and then a switch
    (filter type, wavetable, LFO shape, body, amp) flips too, more often at high amounts."""
    rng = rng or random
    amount = max(0.02, min(1.0, float(amount)))
    std: dict = {}
    for k, lo, hi in (("attack", 0.001, 1.5), ("decay", 0.03, 3.0), ("release", 0.02, 3.0)):
        cur = max(lo, float(getattr(patch, k)))
        std[k] = round(max(lo, min(hi, cur * 2.0 ** (rng.uniform(-1.0, 1.0) * amount * 1.6))), 4)
    for k in ("sustain", "cutoff", "resonance", "detune"):
        cur = float(getattr(patch, k))
        std[k] = round(max(0.0, min(1.0 if k != "resonance" else 0.9, cur + rng.uniform(-1.0, 1.0) * amount * 0.45)), 4)
    params: dict = dict(getattr(patch, "params", None) or {})
    if patch.engine in _PARAM_ENGINES:
        mod = ENGINES[patch.engine]["mod"]
        base = mod.PRESETS.get(patch.preset) or {}
        cur = common.effective(base, patch, mod.RANGES, mod.CHOICES)
        frozen = set(getattr(mod, "STRUCTURAL", ())) - {"table", "table2"}
        for s in mod.SPECS:
            k = s["key"]
            if k in frozen or k in ("mono", "free", "from_loop", "strings", "octave"):
                continue
            if s["kind"] == "float":
                span = s["max"] - s["min"]
                v = float(cur.get(k) or 0.0) + rng.uniform(-1.0, 1.0) * amount * 0.5 * span
                params[k] = round(max(s["min"], min(s["max"], v)), 4)
            elif s["kind"] == "int" and rng.random() < amount * 0.5:
                params[k] = int(max(s["min"], min(s["max"], round(float(cur.get(k) or 0) + rng.choice((-1, 1))))))
            elif s["kind"] == "choice" and rng.random() < amount * 0.45:
                options = [c for c in s["choices"] if c != "none"] if k not in ("osc2", "table2") else list(s["choices"])
                params[k] = rng.choice(options)
        if patch.engine == "plucked" and params.get("amp") in ("lead", "fuzz") and cur.get("amp") in ("none", "clean"):
            params["amp"] = "crunch"                    # a variation should not suddenly scream
        params = clean_params(patch.engine, patch.preset, params)
    return std, params


def default_fx(engine: str, preset: str, role: str) -> dict:
    """Tasteful starting FX per sound, so a bare request already sits in a mix."""
    cat = (entry(engine, preset) or {}).get("cat", "")
    fx: dict = {}
    if role == "bass":
        fx = dict(reverb_mix=0.0, compressor_amount=0.45, highpass_hz=30.0)
        if preset in ("slap_bass", "finger_bass", "electric_bass", "pick_bass"):
            fx.update(drive_db=3.0, compressor_amount=0.55)
        if preset == "upright_bass":
            fx.update(reverb_mix=0.08, reverb_room=0.3)
    elif role == "drums":
        fx = dict(reverb_mix=0.05, reverb_room=0.3, compressor_amount=0.4)
        if preset == "lofi_drums":
            fx.update(lowpass_hz=9000.0)
    elif role == "percussion":
        fx = dict(reverb_mix=0.12, reverb_room=0.35, highpass_hz=350.0, compressor_amount=0.15)
    elif role == "arp":
        fx = dict(delay_mix=0.26, delay_beats=0.75, reverb_mix=0.24, reverb_room=0.6, highpass_hz=260.0)
    elif role == "melody":
        fx = dict(delay_mix=0.2, delay_beats=0.75, reverb_mix=0.22, reverb_room=0.55, highpass_hz=160.0)
    elif role == "vocal":
        fx = dict(reverb_mix=0.2, reverb_room=0.55, compressor_amount=0.5, highpass_hz=90.0)
    else:  # chords
        fx = dict(reverb_mix=0.24, reverb_room=0.55, highpass_hz=140.0)

    if engine == "organ":
        fx.update(rotary_leslie=0.85, rotary_speed="slow", reverb_mix=0.16, drive_db=2.0, chorus_mix=0.0)
        if preset == "church_organ":
            fx.update(rotary_leslie=0.0, reverb_mix=0.45, reverb_room=0.85, drive_db=0.0)
    elif preset in ("wave_organ",):
        fx.update(rotary_leslie=0.7, reverb_mix=0.16)
    elif preset == "pipe_organ":
        fx.update(reverb_mix=0.45, reverb_room=0.85)
    elif preset in ("disco_pad", "warm_pad"):
        fx.update(chorus_mix=0.35, reverb_mix=0.3)
    elif preset == "string_machine":
        fx.update(chorus_mix=0.55, phaser_mix=0.15, phaser_rate_hz=0.3, reverb_mix=0.3)
    elif preset in ("rhodes", "dx_epiano", "wurli", "digital_keys", "electric_grand"):
        fx.update(chorus_mix=0.2, reverb_mix=0.2)
    elif preset == "m1_house_piano":
        fx.update(reverb_mix=0.18, compressor_amount=0.35, highpass_hz=150.0)
    elif preset == "clav":
        fx.update(phaser_mix=0.3, phaser_rate_hz=0.8, reverb_mix=0.1)
    elif preset in ("acid_bass", "reese_bass", "wobble_bass", "neuro_bass", "fm_growl", "growl_bass"):
        fx.update(drive_db=4.0)
    elif engine == "plucked" and cat == "Guitars":
        amp = plucked.PRESETS.get(preset, {}).get("amp", "none")
        if amp == "none":                               # acoustic: a little room, nothing else
            fx.update(reverb_mix=0.2, reverb_room=0.4, delay_mix=0.0, highpass_hz=80.0, compressor_amount=0.3)
        elif amp == "clean":
            fx.update(reverb_mix=0.18, reverb_room=0.45, chorus_mix=0.12, delay_mix=0.0, highpass_hz=90.0,
                      compressor_amount=0.4)
        else:                                           # driven amps already fill the space
            fx.update(reverb_mix=0.12, reverb_room=0.4, delay_mix=0.0 if role == "chords" else 0.16,
                      highpass_hz=90.0, compressor_amount=0.25)
    elif engine == "struck" and cat == "Keys":
        fx.update(reverb_mix=0.2, reverb_room=0.5, delay_mix=0.0, highpass_hz=40.0, compressor_amount=0.25)
        if preset in ("felt_piano", "dream_piano"):
            fx.update(reverb_mix=0.34, reverb_room=0.7)
    elif cat == "Bells & Mallets":
        fx.update(reverb_mix=0.3, reverb_room=0.65, delay_mix=0.12, highpass_hz=120.0)
    elif cat == "Pads" or cat == "Strings & Choir":
        fx.update(reverb_mix=0.32, reverb_room=0.7, chorus_mix=0.2 if engine == "poly_synth" else 0.0)
    elif cat == "Textures & FX":
        fx.update(reverb_mix=0.4, reverb_room=0.8, delay_mix=0.15)
    elif cat == "World":
        fx.update(reverb_mix=0.24, reverb_room=0.55, delay_mix=0.0)
    elif cat == "Sampled voice":
        fx.update(reverb_mix=0.28, reverb_room=0.6, highpass_hz=90.0, compressor_amount=0.4)
    return fx


def default_mix(role: str) -> dict:
    return {
        "drums": dict(gain=0.85, pan=0.0), "bass": dict(gain=0.8, pan=0.0),
        "chords": dict(gain=0.8, pan=0.0), "arp": dict(gain=0.72, pan=0.18),
        "melody": dict(gain=0.78, pan=-0.08), "percussion": dict(gain=0.62, pan=-0.15),
        "vocal": dict(gain=0.9, pan=0.0),
    }.get(role, dict(gain=0.7, pan=0.0))


# ------------------------------------------------------------------ building
try:
    _TRIMS: dict[str, float] = json.loads((Path(__file__).parent / "trims.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    _TRIMS = {}


def build_instrument(track, clip: np.ndarray | None = None, midi_channel: int = 1) -> Instrument:
    """Construct the sound source for a track. Runs off the audio thread (may be slow)."""
    inst = _build(track, clip, midi_channel)
    preset = getattr(inst, "preset", "")
    inst.trim = float(_TRIMS.get(f"{inst.engine}/{preset}", _TRIMS.get(f"{inst.engine}/*", 1.0)))
    return inst


def _build(track, clip: np.ndarray | None, midi_channel: int) -> Instrument:
    patch = track.patch
    eng, preset = patch.engine, patch.preset
    if eng == "audio_loop":
        return AudioLoop(clip)
    if eng == "midi_out":
        return midi_out.MidiOutInstrument(preset, patch, default_channel=midi_channel)
    if eng == "voice_sampler":
        from backend.audio.sampling import load_voice_sample
        sample = load_voice_sample(track.sample_path, track.sample_root) if track.sample_path else None
        return voice_sampler.VoiceSampler(preset, patch, sample)
    if eng == "sf2":
        try:
            return sf2_engine.SF2Instrument(preset, patch, is_drums=track.role in ("drums", "percussion"))
        except Exception:
            eng, preset = resolve("", preset, track.role)
            if eng == "sf2":
                eng, preset = _ROLE_FALLBACK.get(track.role, _ROLE_FALLBACK["chords"])
            patch = None
    e = ENGINES.get(eng) or ENGINES["poly_synth"]
    if preset not in e["mod"].PRESETS:
        preset = _ENGINE_DEFAULT.get(eng, "disco_pad")
    return e["cls"](preset, patch)
