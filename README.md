# Helium Studio

**A music studio you talk to.** A loop plays. You hold a key, say what you want, and it
changes on the next bar. What is hard to put into words you can hum, beatbox or sing.

![Helium Studio: tracks on the left, the audio-reactive stage in the middle, the command log on the right](docs/img/studio.jpg)

<sub>The interface in its built-in demo mode (`?mock=1`).</sub>

> [!NOTE]
> **Work in progress.** I am building this in the open and it changes quickly. The core loop
> (talk, hum, beatbox, sing, scenes, export) works and is covered by automated checks, but it
> has only been used on one Linux machine so far, and plenty is still rough or missing.
> [Status and roadmap](#status-and-roadmap) says plainly what holds up and what does not.

## What it is

Helium Studio is an attempt at an "invisible DAW": making music without operating one. There
is no piano roll and no plugin window. You describe the change, or perform it:

- *"Start a mellow disco groove in D minor around 116, slap bass and a string pad."*
- *"Make the pad a Hammond with a slow Leslie and a bit of phaser."*
- *"Drop to bass and drums and save that as the breakdown."*
- Press `H` and hum a bassline. It comes back as notes, in key, on the grid.
- Press `B` and beatbox. Low sounds become the kick, noisy ones the snare, short bright ones the hat.
- Press `V` and sing. The take becomes a loop that can be tuned, doubled and stacked into harmonies.

A language model (Gemini Helium) decides *what* to change. Everything you hear is rendered
on your machine by a real-time audio engine written in Python, and every change, whether
spoken, clicked or performed, lands on a bar line so the music never stops.

## Try it

```bash
git clone https://github.com/erayd176/helium-studio.git
cd helium-studio
./run.sh
```

The first run takes a few minutes: it creates a Python environment, builds the UI and
downloads a 32 MB bank of sampled instruments. After that it starts in seconds and opens
`http://127.0.0.1:8000`.

**You need**

- Linux (developed and tested on Ubuntu 25.04; see [status](#status-and-roadmap) for other systems)
- Python 3.11 or newer, or [uv](https://docs.astral.sh/uv/), which fetches it for you
- Node.js 20.19 or newer with pnpm or npm, once, to build the UI
- Two system libraries: `sudo apt install libportaudio2 libfluidsynth3`
- A current desktop browser (developed against Chrome), a microphone, and headphones, so the
  microphone hears you and not the loop

**No API key is needed to look around.** Without one, everything except the model works:
starter grooves, the sound library, the inspector, hummed, beatboxed and sung takes, scenes,
history and export. Typed commands then understand the basics ("house 909 drums", "add a nylon
guitar", "mute bass", "120 bpm", "scene 2").

To talk to it, put one key into `backend/.env` (created on the first run):

```
OPENROUTER_API_KEY=sk-or-...      # OpenRouter, model google/gemini-helium
# or
GEMINI_API_KEY=...                # Google directly, model gemini-helium
```

<details>
<summary><b>What leaves your machine</b></summary>

With a key set, each command you speak is sent to the model provider as a short audio clip
(16 kHz mono), together with a text description of the current session. Takes (hums, beatbox,
vocals) are analysed and processed locally and are not uploaded. Without a key, nothing is sent
anywhere. Sessions, recordings and exports live in `data/`, which git ignores.

The server has no login. It listens on `127.0.0.1` only and refuses requests that come from
pages on other sites. Do not expose it to a network you do not trust.
</details>

### Your first five minutes

1. Pick a starter ("Midnight disco", "Piano house", "Lo-fi afternoon" ...). A loop starts.
2. Hold `Space` and say *"add a funky slap bass"*, or press `/` and type it.
3. Click the sound name on a track. Arrow keys step through the library while the loop plays.
4. Press `H`, wait for the one-bar count-in, hum two bars. Your melody is now a track.
5. Press `B` and beatbox two bars. Press `V` and sing four.
6. Open the vocal track (`...`), choose *Gospel stack*, and turn up *Auto-tune*.
7. `Shift+1` saves what is playing as scene 1. Mute a few tracks, `Shift+2`. Now `1` and `2` switch between them on the bar.
8. Export the mix, the stems or the MIDI from the download button.

The full manual is a 27-page PDF: [`docs/Helium-Studio-Guide.pdf`](docs/Helium-Studio-Guide.pdf).

## What it can do

| | |
| --- | --- |
| **Talk** | Hold `Space` and say it, or tap `T` for hands-free. One command is one undo step and lands on the next bar. |
| **Sounds** | 475 sounds in 15 families: 201 synthesised or physically modelled, 274 sampled. Audition them in time with the loop. |
| **Sound design** | Every synth, string and piano model has its own controls, plus *Mutate*, *Surprise* and *Reset*. Or say "longer release, and make it wobble". |
| **Lines** | 88 playing styles (strumming, fingerpicking, stride piano, walking bass, drill drums ...), busyness, octave, length, and note edits such as quantize, humanize and double time. |
| **Hum** | Every take gets its own track and instrument. The take is kept, so grid, pitch snapping and tightness can be changed afterwards without humming again. |
| **Beatbox** | A drum pattern from your mouth, played by any of the drum kits. |
| **Sample your voice** | Sing one long note and it becomes an instrument that plays the chords. |
| **Sing** | Bar-locked vocal loops of up to 16 bars with 26 voice chains: pitch correction to the key, the chords or any note, harmony stacks, doubler, vocoder, stutter, reverse. |
| **Scenes** | Eight snapshots of who plays what. Save with `Shift+1..8`, launch with `1..8`, on the bar. |
| **History** | Every step is listed with what changed. Click one to go back there. |
| **Export** | Mix, stems, multi-track MIDI and the session file. A virtual MIDI port lets another DAW record along. |

<p>
<img src="docs/img/sounds.jpg" width="32%" alt="The sound browser with 475 sounds in 15 families">
<img src="docs/img/voice.jpg" width="32%" alt="The voice chain of a sung loop: character, pitch, auto-tune, harmonies">
<img src="docs/img/history.jpg" width="32%" alt="The history list: every step with what changed">
</p>

## Keys

| Key | What it does |
| --- | --- |
| `Space` (hold) | Talk. The loop ducks while you speak; let go to send. |
| `T` | Tap to talk, hands free. It sends itself when you pause. |
| `H` / `Shift+H` | Hum a melody: one bar of count-in, then 2 / 4 bars. |
| `B` / `Shift+B` | Beatbox a beat: 2 / 4 bars. |
| `V` / `Shift+V` / `Alt+V` | Sing a loop: 4 bars / 8 bars / as long as the loop that is playing (up to 16). |
| `1`–`8` / `Shift+1`–`8` | Launch a scene on the next bar / save what is playing as that scene. |
| `/` or `Enter` | Type a command instead. |
| `P` | Play / stop. |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo. |
| `Esc` | Cancel listening or a take. |

Takes start at the top of the loop they are played over. While the music plays, the screen counts
the bars until the loop comes round; from a standstill, the take begins after a single bar of
count-in. An 8-bar take over an 8-bar melody therefore covers the whole phrase.

<details>
<summary><b>More things to say</b></summary>

- "Add a fingerpicked nylon guitar." / "Strum it slower." / "Make the piano a felt piano, stride style."
- "Give me a variation of this bass sound." / "Longer release on the pad, and make it wobble."
- "Write a funky clav riff on top." / "Take the lead up an octave." / "Make the bass busier."
- "Put the keys underwater." / "Dub delay on the snare track." / "Crush the drums a bit."
- "Let me hum a bassline, two bars." / "Read my hum again, looser, on eighth notes."
- "Let me beatbox the drums." / "Make an instrument out of my voice."
- "Record my voice for four bars." / "Let me sing over the whole melody." / "Make it a gospel stack." / "Hard tune it to the chords."
- "Save this as the verse." / "Go to the verse." / "Undo that." / "Bounce the stems."
</details>

<details>
<summary><b>Hotkeys from anywhere on the desktop (GNOME)</b></summary>

`scripts/hotkeys.sh` triggers the same actions while another window has focus. It talks to the
running studio over HTTP.

```bash
scripts/hotkeys.sh install     # Ctrl+Alt+Space talk, +H hum, +B beatbox, +V sing, +P play/stop, +Z undo, +X cancel
scripts/hotkeys.sh uninstall
scripts/hotkeys.sh talk        # or bind this command to any key yourself
```
</details>

## How it works

```mermaid
flowchart LR
    UI["Browser UI<br/>React, three.js"]
    LLM["Gemini Helium<br/>OpenRouter or Google"]
    subgraph PY["Python process"]
        direction TB
        WS["FastAPI, one WebSocket"]
        ST["Studio<br/>song state, history, scenes"]
        AG["Agent<br/>18 tools, one transaction per command"]
        MIC["Microphone hub<br/>takes on the engine clock"]
        EN["Audio engine<br/>render thread, 3-block queue, sound card"]
    end
    UI <--> WS
    WS <--> ST
    ST <--> AG
    AG <--> LLM
    MIC --> ST
    ST -- "new plan, swapped on the bar line" --> EN
    EN -- "levels, position, 30 Hz" --> WS
```

The parts that took the most care:

- **Real-time audio in Python.** The sound-card callback only copies. A render thread keeps
  three 512-frame blocks queued ahead of it (11.6 ms each). Per-sample DSP such as filters,
  string models and modal resonators runs in Numba-compiled kernels, block maths in NumPy, and
  the effects are [Pedalboard](https://github.com/spotify/pedalboard) plugins. Anything slow,
  like building an instrument, reading a SoundFont or analysing a take, happens on other
  threads, and only the finished result is handed over.
- **Changes land on the bar.** Notes, instruments and tempo are compiled into a new plan off the
  audio thread and swapped in sample-accurately at the next bar line. Mix, effect and
  sound-shaping moves apply at the next block. The loop is rewritten while it plays.
- **One command, one transaction.** All tool calls of one model turn are applied to a private
  copy of the song and committed together: one undo step, one bar line.
- **One set of tools for everyone.** Sliders, menus, hotkeys and the model all go through the
  same 18 tools, so everything is undoable and shows up in the same history.
- **Takes are locked to the grid.** Microphone audio is stamped with the engine's clock, a
  measured latency offset lines it up, and recording starts at the top of the loop it is played
  over. *Settings → Calibrate* measures the round trip of your setup.
- **Pitch tracking that does not stall the audio.** Hums are tracked with librosa's pYIN. Its
  Viterbi decoder is compiled without `nogil`, which froze every other Python thread for up to
  2.8 s on an 8-bar take, the render thread included. Helium Studio recompiles it with the GIL
  released at startup; the longest stall is now about 15 ms and the result is identical.
- **Useful without the model.** Groove generators, starters and a small keyword parser cover the
  basics offline. That is also how the checks run: no key, no network, no sound card.

<details>
<summary><b>What is in the box</b></summary>

- **Instruments** (`backend/audio/instruments/`): analog-style poly synth (58 sounds), morphing
  wavetable synth (40), plucked-string model for guitars, basses and harps (30), modal piano and
  mallet model (27), FM keys (15), drawbar organ (9), 16 synthesised drum and percussion kits,
  voice sampler (6), a SoundFont player (274 General MIDI sounds from GeneralUser GS), MIDI out,
  and bar-locked audio loops.
- **Per-track effects** (`backend/audio/fx_rack.py`): filters, two-band EQ, drive, bitcrush,
  auto-filter, phaser, chorus, rotary speaker, tremolo, auto-pan, tempo-synced delay, reverb,
  compressor, stereo width, sidechain pump. Glue compressor and soft clip on the master.
- **Voice** (`backend/audio/vocal_fx.py`): pitch and formant shifting, pitch correction with a
  retune speed, in-key harmony stacks, doubling, vocoder, talkbox and whisper resynthesis,
  rhythmic gating.
- **Agent** (`backend/ai/`): the tool declarations and executor, groove generators for the 88
  styles, and the music theory behind them (chords, scales, voice leading).
- **State** (`backend/state/`): the song model, undo history with a description per step,
  sessions and autosave.
- **UI** (`frontend/`): React 19, three.js through react-three-fiber, Tailwind 4. Telemetry
  bypasses React and is read per frame by the stage.
</details>

## Checks

There are four checks. The first three never touch your `data/` folder, never use a key and
never play through the speakers; they "hum", "beatbox" and "sing" with synthetic voices.

```bash
.venv/bin/python -m backend.test_features         # every feature against an offline studio
.venv/bin/python -m scripts.e2e_check             # starts a sandboxed server and drives it like the UI does
.venv/bin/python -m scripts.e2e_check --takes     # hums, beatboxes and sings takes of 2 to 16 bars over a loop
.venv/bin/python -m backend.test_jam --offline    # renders a scripted jam and checks levels, seams and timing
```

What they report on the development machine (Ryzen 7 8845HS, Ubuntu 25.04):

| | |
| --- | --- |
| Rendering one 512-frame block of a full arrangement | about 1.3 ms on average, 3 ms at the 99th percentile, 5 ms at worst, of 11.6 ms available |
| An 8-bar hummed line of 32 notes | 32 of 32 on the right beat and pitch, also when hummed 40 ms early or 45 ms late |
| An 8-bar beatboxed pattern of 36 hits | 35 or 36 land as the right drum on the right beat |
| A sung loop against the beat | within 0.2 ms, through voice chain, effects and mixer |

These are synthetic voices with a known latency. Real voices, rooms and audio interfaces are
less tidy, which is what the calibration and the roadmap below are for.

## Configuration

Set in `backend/.env`, or in the shell before `./run.sh`. Most of it is also in the settings panel.

| | |
| --- | --- |
| Recording latency | Default 60 ms. If takes sit early or late against the beat, run *Settings → Calibrate* with speakers on, or adjust it by hand. |
| Microphone | `studio` uses this machine's input directly, which the desktop hotkeys need when the tab is not focused. With a Bluetooth headset as the default input it switches to the browser microphone, because opening a headset mic drops it to phone quality. |
| More sampled sounds | `.venv/bin/python -m scripts.fetch_sounds --list` shows free SoundFonts (grand pianos, guitars, a larger General MIDI set). Any `.sf2` in `assets/soundfonts/` joins the library at the next start. |
| `HELIUM_THINKING=minimal` | Faster replies, at the cost of some musical thought. |
| `HELIUM_PROVIDER=none` | Never call a model, even with a key present. |
| `HELIUM_DATA_DIR=/some/folder` | Keep sessions, takes and exports somewhere else. |
| `AUDIO_OUTPUT_DEVICE=none` | Run without a sound card. |
| `HOST`, `PORT`, `HELIUM_ALLOWED_HOSTS` | Where the server listens and which host names it answers to. |

For UI work: `cd frontend && pnpm dev` starts a dev server that proxies to the studio, and
`?mock=1` runs the whole interface against an in-browser stand-in, with no backend at all.

## Status and roadmap

**Holds up today**

- The engine, on the machine above: no underruns in the end-to-end runs, with comfortable headroom.
- Bar-accurate changes, undo and history, scenes, export.
- Take timing for humming, beatboxing and singing from 2 to 16 bars, against synthetic voices.
- Running without a key.

**Rough or missing**

- **One machine so far.** Everything was developed and tested on a single Ubuntu machine. macOS
  has not been tried (the dependencies exist there, `run.sh` should work, the desktop hotkeys
  will not). Windows has not been tried either; WSL is the likeliest route.
- **Latency is per setup.** The 60 ms default is a guess for your hardware. Calibrate before
  judging take timing. Bluetooth microphones are a poor fit.
- **Real voices are harder than test voices.** Quiet, breathy or very low humming still produces
  wrong notes at times.
- **Speaking needs a specific model.** The agent is written against Gemini Helium, which accepts
  audio directly. Other models would need a speech-to-text step that does not exist yet.
- **Scenes, not songs.** There is no arrangement timeline. Scenes are launched by hand; a whole
  song cannot yet be chained and exported in one go.
- **Python has a ceiling.** Dense arrangements on slower machines will underrun sooner than a
  native engine would.
- **Single user, no login.** It is a local tool. Keep it on localhost.

**Next**

- Song mode: chain scenes into intro, verse, chorus, and export the whole song.
- Recording a performance: scene launches and mutes captured as you play.
- Loop-pedal style overdubs on an existing take.
- Hosting VST3 instruments. Pedalboard can already do it; a trial with Surge XT worked.
- A newer pitch tracker for quiet and breathy voices.
- macOS and Windows.

## Contributing

Issues and pull requests are welcome. The most useful thing right now is a report from a
setup that is not mine: your OS, audio interface and microphone, and what happened. For code
changes, please run the first three checks above before opening a pull request; they need no
key and no sound card.

## Licence and credits

MIT, see [LICENSE](LICENSE). Third-party components and their licences are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Worth knowing: the effects use
[Pedalboard](https://github.com/spotify/pedalboard), which is GPLv3, so a redistributed bundle
that includes it falls under those terms. The sampled instruments are
[GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS) by S. Christian Collins,
downloaded on the first run and not part of this repository.

Helium Studio is an independent project and is not affiliated with or endorsed by Google.
