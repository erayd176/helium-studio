"""Engine smoke test: a scripted jam, live or rendered offline.

    python -m backend.test_jam            # play it live through the sound card
    python -m backend.test_jam --offline  # render + analyse only (no audio device needed)

The scenario: a 122 BPM D-minor disco loop (Dm7 -> Fmaj7 -> G). After 4 bars the
pad is hot-swapped to a Hammond organ with Leslie + phaser; after 6 bars slap bass and
drums drop in. Every change lands on a bar line. The offline mode then checks the
render for NaNs, clipping, block-seam discontinuities and clicks at the swap points.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from backend.ai import grooves
from backend.audio.engine import AudioEngine
from backend.audio.instruments import default_fx, default_mix, patch_defaults
from backend.config import BLOCK_SIZE, EXPORTS_DIR, SAMPLE_RATE
from backend.state.models import ChordSlot, FXConfig, SongState, SynthPatch, Track


def make_track(song: SongState, tid: str, style: str, engine: str | None = None, preset: str | None = None,
               bars: int = 4, **kw) -> Track:
    role, eng, pre = grooves.STYLE_INFO[style]
    eng, pre = engine or eng, preset or pre
    patch = SynthPatch(engine=eng, preset=pre, **patch_defaults(eng, pre))
    fx = FXConfig(**default_fx(eng, pre, role))
    return Track(id=tid, role=role, patch=patch, length_bars=bars, fx=fx,
                 notes=grooves.generate(style, song, role, bars, **kw), **default_mix(role))


def scenario():
    """Yields (bar_to_apply_at, description, mutate(song) -> song)."""
    def start(song):
        song.tracks["chords"] = make_track(song, "chords", "disco_pad")
        song.playing = True
        return song

    def organ(song):
        t = song.tracks["chords"]
        t.patch = SynthPatch(engine="organ", preset="hammond_b3", **patch_defaults("organ", "hammond_b3"))
        t.fx = FXConfig(**{**default_fx("organ", "hammond_b3", "chords"), "phaser_mix": 0.35, "phaser_rate_hz": 0.5})
        return song

    def band(song):
        song.tracks["bass"] = make_track(song, "bass", "funk_slap_bass")
        song.tracks["drums"] = make_track(song, "drums", "disco_drums")
        song.tracks["perc"] = make_track(song, "perc", "tambourine_16th")
        return song

    def piano(song):
        song.tracks["piano"] = make_track(song, "piano", "house_piano_stabs")
        song.tracks["arp"] = make_track(song, "arp", "sparkle_arp_16th")
        song.tracks["chords"].fx.rotary_speed = "fast"
        song.tracks["chords"].fx.sidechain_duck = 0.5
        return song

    return [(0, "disco pad", start), (3, "pad -> Hammond + Leslie + phaser (lands on bar 5)", organ),
            (5, "slap bass + drums + tambourine drop in (bar 7)", band),
            (9, "house piano + sparkle arp, Leslie fast, sidechain pump (bar 11)", piano)]


def base_song() -> SongState:
    return SongState(bpm=122, key="D", mode="minor", swing=0.08,
                     progression=[ChordSlot(chord="Dm7", bars=2), ChordSlot(chord="Fmaj7", bars=1),
                                  ChordSlot(chord="G", bars=1)])


def run_offline(total_bars: int) -> int:
    eng = AudioEngine(offline=True)
    eng.stems = {}
    song = base_song()
    steps = scenario()
    times = []
    chunks = []
    swap_samples = []
    last_bar = -1
    while True:
        bar = eng.transport.bar if eng.transport.playing else 0
        while steps and bar >= steps[0][0]:
            _, desc, fn = steps.pop(0)
            song = fn(song.model_copy(deep=True))
            t0 = time.perf_counter()
            eng.sync(song)
            print(f"  bar {bar + 1:2d}: {desc}  (sync {1e3 * (time.perf_counter() - t0):.0f} ms)")
        if eng.transport.playing and eng.transport.bar != last_bar:
            last_bar = eng.transport.bar
            swap_samples.append(len(chunks) * BLOCK_SIZE)
        if eng.transport.playing and eng.transport.bar >= total_bars:
            break
        t0 = time.perf_counter()
        chunks.append(eng._render_block())
        times.append(time.perf_counter() - t0)
    audio = np.concatenate(chunks, axis=0)
    times = np.array(times) * 1e3
    budget = BLOCK_SIZE / SAMPLE_RATE * 1e3
    print(f"\nrendered {audio.shape[0] / SAMPLE_RATE:.1f} s in {times.sum() / 1e3:.2f} s "
          f"({audio.shape[0] / SAMPLE_RATE / (times.sum() / 1e3):.0f}x realtime)")
    print(f"block time: mean {times.mean():.2f} ms, p99 {np.percentile(times, 99):.2f} ms, "
          f"max {times.max():.2f} ms  (budget {budget:.1f} ms)")

    ok = True
    if not np.isfinite(audio).all():
        print("FAIL: non-finite samples in the mix")
        ok = False
    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio ** 2)))
    print(f"mix peak {peak:.3f}, rms {rms:.3f} ({20 * np.log10(rms + 1e-9):.1f} dBFS)")
    if peak > 1.0:
        print("FAIL: mix exceeds full scale")
        ok = False

    # block-seam check: if anything resets per block, sample-to-sample jumps at multiples of
    # BLOCK_SIZE are systematically larger than everywhere else.
    print("\nstem continuity (seam ratio ~1.0 = seamless, click ratio = worst jump vs. normal):")
    for tid, blocks in eng.stems.items():
        stem = np.concatenate(blocks, axis=1)
        mono = stem.mean(axis=0)
        d = np.abs(np.diff(mono))
        if d.max() < 1e-6:
            continue
        idx = np.arange(1, len(mono))
        seam = d[(idx % BLOCK_SIZE) == 0]
        active = d > 1e-6
        seam_ratio = float(seam[seam > 1e-6].mean() / d[active].mean()) if (seam > 1e-6).any() else 1.0
        typical = float(np.percentile(d[active], 99.9))
        worst = float(d.max())
        tonal = tid in ("chords", "bass", "piano", "arp")
        flag = ""
        if seam_ratio > 1.5:
            flag = "  <-- block seams audible?"
            ok = False
        if tonal and worst > 6.0 * typical and worst > 0.05:
            at = int(np.argmax(d))
            flag += f"  <-- click at {at / SAMPLE_RATE:.3f}s"
            ok = False
        act = np.abs(mono) > 1e-4
        rms = float(np.sqrt(np.mean(mono[act] ** 2))) if act.any() else 0.0
        print(f"  {tid:8s} peak {np.abs(stem).max():.2f}  rms {rms:.3f}  seam {seam_ratio:.2f}  "
              f"click {worst / (typical + 1e-9):.1f}x{flag}")

    out = EXPORTS_DIR / "test_jam.wav"
    import soundfile as sf
    sf.write(out, audio, SAMPLE_RATE, subtype="PCM_16")
    print(f"\nwrote {out}")
    if times.max() > budget:
        print("WARN: at least one block took longer than real time (the 3-block queue absorbs short spikes)")
    print("OFFLINE CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def run_live(total_bars: int, gain: float) -> int:
    eng = AudioEngine()
    eng.master.gain = eng.master.gain_target = gain
    song = base_song()
    steps = scenario()
    eng.start()
    if not eng.audio_ok:
        print(f"no audio device: {eng.audio_error}")
    print(f"playing {total_bars} bars at {song.bpm:g} BPM on '{eng.output_name}' ...")
    try:
        while True:
            bar = eng.transport.bar if eng.transport.playing else 0
            while steps and bar >= steps[0][0]:
                _, desc, fn = steps.pop(0)
                song = fn(song.model_copy(deep=True))
                eng.sync(song)
                print(f"  bar {bar + 1:2d}: {desc}")
            if eng.transport.playing and eng.transport.bar >= total_bars:
                break
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    song.playing = False
    eng.sync(song)
    time.sleep(0.4)
    print(f"underruns: {eng.underruns}   render load: avg {eng.cpu * 100:.0f}%, peak {eng.cpu_peak * 100:.0f}% of one block")
    eng.stop()
    return 0 if eng.underruns == 0 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="render and analyse without an audio device")
    ap.add_argument("--bars", type=int, default=16)
    ap.add_argument("--gain", type=float, default=0.9, help="master gain for the live run")
    a = ap.parse_args()
    sys.exit(run_offline(a.bars) if a.offline else run_live(a.bars, a.gain))
