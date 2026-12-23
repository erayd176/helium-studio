# Helium Studio

**A music studio you talk to.** A loop plays. You hold a key, say what you want, and it
changes on the next bar. What is hard to put into words you can hum, beatbox or sing.

[![Watch the 30-second demo: three requests build a disco loop](docs/img/demo-poster.jpg)](https://cdn.jsdelivr.net/gh/erayd176/helium-studio@v2.0.0/docs/demo.mp4)

<sub>▶ Click for the 30-second demo, sound on. Three requests, one loop. They were sent as text for the recording, and the wait after the first one is shortened.</sub>

**Works today:** asking for chords, bass, drums, keys and sound changes; humming, beatboxing and singing parts in; scenes, build-ups, MIDI controllers, recording the whole set, undo and export.<br>
**Still rough:** quiet or breathy humming, and Windows and Mac, which pass the automated checks but have not been played on real machines yet. [More on both](#status-and-roadmap), or [tell me how it went](https://github.com/erayd176/helium-studio/issues).

## What got better in 2.1

| | 2.0 | 2.1 |
| --- | --- | --- |
| **Humming with the speakers on** | the bass line from the speakers became notes too | the studio takes its own sound out of the recording first |
| **Humming a little flat or late** | every note was rounded by itself, often to the wrong one | the line is read as a whole, so the tune and the beat you meant come out |
| **Holding `Space`** | for talking only | hum, beatbox or sing as well; it lands where you performed it, without a count-in |
| **Singing** | harmony presets | a choir that follows the chords, a female or male singer, and takes you can chop and move |
| **Dragging a fader in a full song** | could make the sound stutter | plays on without a gap |
| **Scenes** | parts could switch a moment apart | everything switches on the same bar line |
| **Your work** | lived in the studio's folder | survives updates, with a backup of the autosave |
| **Model key** | edit a file and restart | paste it into the start screen |

**New for playing live:** `R` records the whole set, build-ups and filter sweeps, MIDI controllers and
keyboards, tap tempo, loops of 1 to 32 bars, and `?` shows every key.

## What it is

Helium Studio is an attempt at an "invisible DAW": making music without operating one. There
is no piano roll and no plugin window. You describe the change, or perform it:

- *"Start a mellow disco groove in D minor around 116, slap bass and a string pad."*
- *"Make the pad a Hammond with a slow Leslie and a bit of phaser."*
- *"Drop to bass and drums and save that as the breakdown."*
- Press `H` and hum a bassline. It comes back as notes, in key, on the grid.
- Press `B` and beatbox. Low sounds become the kick, noisy ones the snare, short bright ones the hat.
- Press `V` and sing. The take becomes a loop, tuned to the chords, with a choir behind it.
- Or just hold `Space` and hum, beatbox or sing over the loop. It lands where you performed it, without a count-in.

A language model (Gemini Helium) decides *what* to change. Everything you hear is rendered
on your machine by a real-time audio engine written in Python, and every change, whether
spoken, clicked or performed, lands on a bar line so the music never stops.

## Try it

Get it, start it, add a key. The key is only needed for talking to it.

### 1. Get it and start it

**Windows 10 or 11 (64-bit Intel/AMD), beta**

1. [Download `helium-studio.zip`](https://github.com/erayd176/helium-studio/releases/latest/download/helium-studio.zip)
   and unpack it (right-click, *Extract All*).
2. Double-click `Helium Studio.bat`. If Windows warns about an unknown publisher, choose
   *More info → Run anyway*; the files are not signed.

**Mac with Apple Silicon (M1 or newer), beta**

1. For the sampled instruments, install [Homebrew](https://brew.sh) first. Without it you get the
   201 synthesised sounds.
2. [Download the same zip](https://github.com/erayd176/helium-studio/releases/latest/download/helium-studio.zip) and unpack it.
3. Double-click `Helium Studio.command`. macOS blocks it the first time because it is not signed:
   open *System Settings → Privacy & Security* and choose *Open Anyway*. Or open Terminal, type
   `bash ` and a space, drag `run.sh` onto the window and press Enter.

**Linux**

```bash
sudo apt install libportaudio2 libfluidsynth3      # Debian/Ubuntu names
git clone https://github.com/erayd176/helium-studio.git
cd helium-studio
./run.sh
```

The first start takes a few minutes and needs the internet: it sets up Python and its packages,
and downloads a 32 MB bank of sampled instruments. After that it starts in seconds and opens
`http://127.0.0.1:8000`. Keep the terminal window open while you play; closing it stops the studio.

**You also need** a current desktop browser (developed against Chrome), a microphone, and
headphones for singing, so the microphone hears you and not the loop. For humming and beatboxing the
speakers may stay on.

### 2. Add a key to talk to it

Get a key from [OpenRouter](https://openrouter.ai/keys) or [Google AI Studio](https://aistudio.google.com/apikey)
and paste it into the field on the start screen, or later into *Settings → Model key*. The studio checks
it and keeps it in your data folder, in a file only your user account can read. No restart needed.

If you prefer a file, set `OPENROUTER_API_KEY` or `GEMINI_API_KEY` in `backend/.env` (created on the
first start) and start the studio again. A key typed into the app wins over that file.

**Without a key**, everything except the model works: starter grooves, the sound library, the
inspector, hummed, beatboxed and sung takes, scenes, MIDI, live recording, history and export. Typed
commands then understand the basics ("house 909 drums", "add a nylon guitar", "mute bass", "120 bpm", "scene 2").

<details>
<summary><b>Details: what gets installed, and running from a git clone</b></summary>

- Python packages go into `.venv` in the studio's folder. If you do not have
  [uv](https://docs.astral.sh/uv/), it is put into `.uv` there and downloads Python 3.11 to its own
  folder in your user account. On Linux, an installed Python 3.11 or 3.12 is used instead if there is one.
- On Windows, FluidSynth is downloaded from its project page into `assets\bin`. If the Visual C++
  runtime is missing, the launcher stops and gives you Microsoft's link.
- On a Mac, `run.sh` installs FluidSynth with Homebrew.
- The zip contains the built UI. A git clone does not, so building it needs Node.js 20.19 or newer
  once. From a clone, start with `Helium Studio.bat` on Windows and `./run.sh` elsewhere.
- Intel Macs and Windows on ARM are not supported: Numba and Pedalboard have no builds for them.
</details>

<details>
<summary><b>What leaves your machine</b></summary>

With a key set, each command you speak is sent to the model provider as a short audio clip
(16 kHz mono), together with a text description of the current session. That includes what you hum or
sing while you hold the talk button, because the model decides what becomes of it. Takes recorded with
`H`, `B` and `V` are analysed and processed locally and are not uploaded. A recording with nothing in it
is not sent. Without a key, nothing is sent anywhere. Plain commands such as "mute the bass" are carried
out on your machine: typed ones are not sent, spoken ones are sent to be written down. The next request
then mentions what was done.

Sessions, recordings, exports and the key live in a folder of your user account, so an update or a
deleted download does not take them along: `~/.local/share/helium-studio` on Linux, `~/Library/Application
Support/Helium Studio` on a Mac, `%LOCALAPPDATA%\Helium Studio` on Windows. If the studio's own `data/`
folder already holds work from an earlier version, that one stays in use. The settings show which.

The server has no login. It listens on `127.0.0.1` only and refuses requests that come from
pages on other sites. Do not expose it to a network you do not trust.
</details>

### 3. Your first five minutes

1. Pick a starter ("Midnight disco", "Piano house", "Lo-fi afternoon" ...). A loop starts.
2. Hold `Space` and say *"add a funky slap bass"*, or press `/` and type it. Hold it again and hum a line.
3. Click the sound name on a track. Arrow keys step through the library while the loop plays.
4. Press `H`, wait for the one-bar count-in, hum two bars. Your melody is now a track.
5. Press `B` and beatbox two bars. Press `V` and sing four.
6. Open the vocal track (`...`), try another *Choir* or *Singer*, and turn up *Auto-tune*.
7. `Shift+1` saves what is playing as scene 1. Mute a few tracks, `Shift+2`. Now `1` and `2` switch between them on the bar.
8. Press `R`, play with the scenes and the build-up button, and press `R` again: the whole set is a WAV in the download menu.
   The mix, the stems and the MIDI of the loop are there too.

Before your very first take the studio offers to measure the delay of your sound card. It takes five
seconds, and takes then sit on the beat.

The full manual is a 27-page PDF: [`docs/Helium-Studio-Guide.pdf`](docs/Helium-Studio-Guide.pdf). It was
written for version 2.0, so what is newer is only described here.

## What it can do

| | |
| --- | --- |
| **Talk** | Hold `Space` and say it, or tap `T` for hands-free. One command is one undo step and lands on the next bar. |
| **Sounds** | 475 sounds in 15 families: 201 synthesised or physically modelled, 274 sampled. Audition them in time with the loop. |
| **Sound design** | Every synth, string and piano model has its own controls, plus *Mutate*, *Surprise* and *Reset*. Or say "longer release, and make it wobble". |
| **Lines** | 88 playing styles (strumming, fingerpicking, stride piano, walking bass, drill drums ...), busyness, octave, length, and note edits such as quantize, humanize and double time. |
| **Hum** | With `H`, or while you hold `Space`, alone or with words: *"make this the bass line: dum dum da dum"*. The take is kept, so grid, pitch snapping and tightness can be changed afterwards. Works without a key. |
| **Beatbox** | A drum pattern from your mouth, played by any of the drum kits. |
| **Sample your voice** | Sing one long note and it becomes an instrument that plays the chords. |
| **Sing** | Bar-locked vocal loops of up to 16 bars with 26 voice chains: pitch correction to the key, the chords or any note, doubler, vocoder, stutter, reverse. |
| **Choir and cuts** | Eight harmonies that follow the chords, and *Female* or *Male* for another singer. Chop, stutter or move the take as often as you like; what you sang is always kept. |
| **Song** | Click the key for key, mode, swing, loop length (1 to 32 bars), tap tempo and metronome. Click a chord to change it, its length, or add one. A new key takes chords, written lines and sung loops along. |
| **Scenes** | Eight snapshots of who plays what, in which key and over which chords. Save with `Shift+1..8`, launch with `1..8`, on the next bar or the next 2, 4 or 8. |
| **Moves** | Build-ups, filter sweeps, drops and fades over 1 to 16 bars, for the whole mix or one track. |
| **Record the set** | `R` records everything the room hears to a 24-bit WAV, from bar line to bar line. Clicks and talk-over ducking stay out of it. |
| **MIDI in** | Plug in a controller, click a fader, mute, solo or scene in the settings, move the control. A keyboard plays the track you choose, and *Keep* turns what you just played into notes. |
| **History** | Every step is listed with what changed. Click one to go back there. |
| **Export** | Mix, stems, multi-track MIDI and the session file. A virtual MIDI port lets another DAW record along (on Windows, create one with [loopMIDI](https://www.tobias-erichsen.de/software/loopmidi.html) first). |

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
| `1`–`8` / `Shift+1`–`8` | Launch a scene / save what is playing as that scene. A second press calls a waiting scene off. |
| `M` or `S` (hold) + `1`–`9` | Mute or solo the track with that number. |
| `R` | Record the performance; press again to stop. |
| `G` | Tap the tempo, four times or more. |
| `C` | Metronome. |
| `/` or `Enter` | Type a command instead. |
| `P` | Play / stop. |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo. |
| `Esc` | Cancel listening or a take. |
| `?` | Show all keys. |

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
- "Record my voice for four bars." / "Let me sing over the whole melody." / "Make it a gospel choir." / "Hard tune it to the chords."
- Sing, then: "Keep that as a vocal." / "Make it female." / "No harmonies." / "Chop my last vocal."
- "Save this as the verse." / "Go to the verse." / "Undo that." / "Bounce the stems."
- "Build up over eight bars." / "Fade the pad out." / "Close the filter, four bars."
- "Make it twelve bars." / "Up a tone." / "Record the set."
</details>

<details>
<summary><b>Hotkeys from anywhere on the desktop</b></summary>

With the studio running, these work while another window has focus: `Ctrl+Alt+Space` to talk, and
`Ctrl+Alt` with `H`, `B`, `V`, `P`, `Z` and `X` to hum, beatbox, sing, play/stop, undo and cancel.

**Windows:** double-click `Helium Hotkeys.bat` and keep its window open.

**Linux (GNOME):** `scripts/hotkeys.sh` triggers the same actions while another window has focus. It talks to the
running studio over HTTP, and `install` binds the keys above.

```bash
scripts/hotkeys.sh install
scripts/hotkeys.sh uninstall
scripts/hotkeys.sh talk        # or bind this command to any key yourself
```

**macOS:** in the Shortcuts app, make a shortcut with the action *Run Shell Script* and one of these
commands, then give it a keyboard shortcut in its details:

```bash
curl -X POST http://127.0.0.1:8000/api/hotkey/talk          # or hum, beatbox, toggle, record, undo, cancel
curl -X POST "http://127.0.0.1:8000/api/hotkey/vocal?bars=loop"
```

On Windows and macOS the studio listens through the browser tab by default, so keep that tab open
with its microphone on, or switch *Settings → Microphone* to *Studio*.
</details>

## How it works

![How the parts fit together: browser UI, one Python process with server, studio, agent, audio engine and microphone hub, and the model](docs/img/architecture.svg)

The parts that took the most care:

- **Real-time audio in Python.** The sound-card callback only copies. A render thread keeps
  three 512-frame blocks queued ahead of it (11.6 ms each), or one with *Low delay* on, for
  playing on a keyboard. Per-sample DSP such as filters,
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
  same 25 tools, so everything is undoable and shows up in the same history.
- **Takes are locked to the grid.** Microphone audio is stamped with the engine's clock, a
  measured latency offset lines it up, and recording starts at the top of the loop it is played
  over. *Settings → Calibrate* measures the round trip of your setup.
- **Your voice sits where you heard yourself.** The engine keeps a ledger of which beat it played at
  which sample, so what goes into the microphone is matched to the loop to the sample, also when the
  browser delivers late. Delay is remembered per microphone and output.
- **The microphone may hear the loop.** The engine remembers what it sent to the speakers. After a hum or
  a beat it finds that sound in the recording, learns how speakers and room changed it, and subtracts it.
  On headphones the recording is not touched.
- **Pitch tracking that does not stall the audio.** The tracker (McLeod's method with a Viterbi path
  against octave jumps) runs in compiled code that releases Python's lock. Of 588 synthetic test notes it
  finds all, on average 3 ms from their start, in 0.05 s per 9 s take; librosa's pYIN, used before, found
  569, 17 ms off, in 1.1 s.
- **Nothing is baked twice, nothing stale comes in.** A sung loop is rendered from the untouched take
  under a name made of everything it depends on. Undo finds the old one, and a result that is no
  longer wanted is ignored.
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
- **Voice** (`backend/audio/voice/`, `backend/voice_desk.py`): pitch tracking, telling singing from
  talking and beatboxing, removing the loop from a microphone without headphones, cutting between
  words, pitch-synchronous resynthesis with separate formants, chord-aware tuning and choirs.
- **Voice chains** (`backend/audio/vocal_fx.py`): doubling, vocoder, talkbox and whisper
  resynthesis, rhythmic gating and the 26 presets.
- **Agent** (`backend/ai/`): the tool declarations and executor, groove generators for the 88
  styles, and the music theory behind them (chords, scales, voice leading).
- **State** (`backend/state/`): the song model, undo history with a description per step,
  sessions and autosave.
- **UI** (`frontend/`): React 19, three.js through react-three-fiber, Tailwind 4. Telemetry
  bypasses React and is read per frame by the stage.
</details>

## Checks

There are six checks. None of them touches your sessions, uses a key or plays through the
speakers; they "hum", "beatbox" and "sing" with synthetic voices.

```bash
.venv/bin/python -m backend.test_features        # every feature, offline
.venv/bin/python -m scripts.e2e_check            # a sandboxed server, driven like the UI
.venv/bin/python -m scripts.e2e_check --takes    # takes of 2 to 16 bars over a loop
.venv/bin/python -m backend.test_voice           # humming and singing at the talk button, choirs, timing
.venv/bin/python -m backend.test_jam --offline   # a scripted jam: levels, seams, timing
.venv/bin/python -m backend.test_live            # playing live: edits, scenes, keys, fades, MIDI, saved sessions
```

On Windows, write `.venv\Scripts\python` instead of `.venv/bin/python`. GitHub Actions runs all six
on Linux, Windows and macOS for every push, after starting the download zip with each system's
launcher. Those shared machines have no microphone and uneven speed, so there underruns are
reported but do not fail the run.

What they report on the development machine (Ryzen 7 8845HS, Ubuntu 25.04):

| | |
| --- | --- |
| Rendering one 512-frame block of a full arrangement | about 1.3 ms on average, 3 ms at the 99th percentile, 5 ms at worst, of 11.6 ms available |
| An 8-bar hummed line of 32 notes | 32 of 32 on the right beat and pitch, also when hummed 40 ms early or 45 ms late |
| An 8-bar beatboxed pattern of 36 hits | 35 or 36 land as the right drum on the right beat |
| Humming with the loop 12 dB below the voice, or as loud as it | 7 of 7 notes, nothing else; at equal loudness at most one missed or invented |
| A sung loop against the beat | within 0.2 ms, through voice chain, effects and mixer |
| Singing while holding the talk button | cut to within 1 ms of where it was sung, heard within 10 ms of it, with 0 to 143 ms of delay |
| The loop while a choir is rendered | 99% of blocks in under 5 to 9 ms, of 11.6 ms available; no underruns |

These are synthetic voices with a known latency. Real voices, rooms and audio interfaces are
less tidy, which is what the calibration and the roadmap below are for.

## Configuration

Set in `backend/.env`, or in the shell before starting the launcher. Most of it is also in the settings panel.

| | |
| --- | --- |
| Recording latency | Taken from what your devices report, or 60 ms when they say nothing. If takes sit early or late against the beat, run *Settings → Calibrate* with speakers on, or adjust it by hand. |
| Microphone | `studio` uses this machine's input directly, so takes and desktop hotkeys do not depend on the browser tab. On Windows and macOS, *Auto* means the browser microphone. On Linux it means `studio`; with a Bluetooth headset as the default input it switches to the browser microphone, because opening a headset mic drops it to phone quality. |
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
- Bar-accurate changes, undo and history, scenes, moves over several bars, live recording, export.
- Take timing for humming, beatboxing and singing from 2 to 16 bars, against synthetic voices.
- Running without a key.

**Rough or missing**

- **Windows and macOS are in beta.** The automated checks pass there, on machines without real
  speakers or a microphone. Nobody has played it on a real PC or Mac yet, so sound, microphone and
  latency are the things to watch. Reports are very welcome.
- **Latency is per setup.** What the devices report, or the 60 ms default, is a guess for your hardware. Let the studio measure
  it before judging take timing. Bluetooth microphones are a poor fit.
- **Real voices are harder than test voices.** Quiet, breathy or very low humming still produces
  wrong notes at times. Telling talk from song can go wrong on monotonous speech.
- **Speaking needs a specific model.** The agent is written against Gemini Helium, which accepts
  audio directly. Other models would need a speech-to-text step that does not exist yet.
- **MIDI input is new.** It is tested with a virtual port, not with a shelf of real controllers.
- **Scenes, not songs.** There is no arrangement timeline. Scenes are launched by hand; a whole
  song cannot yet be chained and exported in one go.
- **Python has a ceiling.** Dense arrangements on slower machines will underrun sooner than a
  native engine would.
- **Single user, no login.** It is a local tool. Keep it on localhost.

**Next**

- Song mode: chain scenes into intro, verse, chorus, and export the whole song.
- Keeping a performance as an arrangement: scene launches and mutes captured as you play, not only the sound.
- Loop-pedal style overdubs on an existing take.
- Hosting VST3 instruments. Pedalboard can already do it; a trial with Surge XT worked.
- Better reading of quiet and breathy voices, tested with recordings of real people.
- A signed desktop app for Windows and macOS, without a terminal window.

## Contributing

Issues and pull requests are welcome. The most useful thing right now is a report from a
setup that is not mine: your OS, audio interface and microphone, and what happened. For code
changes, please run the checks above before opening a pull request; they need no
key and no sound card.

## Licence and credits

MIT, see [LICENSE](LICENSE). Third-party components and their licences are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Worth knowing: the effects use
[Pedalboard](https://github.com/spotify/pedalboard), which is GPLv3, so a redistributed bundle
that includes it falls under those terms. The sampled instruments are
[GeneralUser GS](https://github.com/mrbumpy409/GeneralUser-GS) by S. Christian Collins,
downloaded on the first run and not part of this repository.

Helium Studio is an independent project and is not affiliated with or endorsed by Google.
