# Third-party notices

Helium Studio's own code is under the MIT licence (see `LICENSE`). It builds on the work
below. None of the Python or JavaScript packages are copied into this repository; they are
installed by the launchers from PyPI and npm under their own licences. The release zip also contains
the built UI, which includes the JavaScript packages below.

## Worth knowing before you redistribute

- **Pedalboard** (Spotify) provides the audio effects and is licensed under **GPLv3**. This
  repository only imports it. If you ship a bundle that contains Pedalboard, the bundle as a
  whole falls under the GPLv3.
- **FluidSynth**, **libsoxr** and **libsndfile** are LGPL libraries, used unmodified through
  their Python bindings. On Windows, `scripts/fetch_fluidsynth.py` downloads the FluidSynth
  project's own build on the first start; it is not part of this repository or the release zip.

## Sampled instruments

**GeneralUser GS** by S. Christian Collins is downloaded on the first run by
`scripts/fetch_sounds.py` and is not part of this repository. Its licence is kept in
`assets/soundfonts/GeneralUser-GS-LICENSE.txt`. The other SoundFonts that script can fetch are
listed there with their licences (`python -m scripts.fetch_sounds --list`).

## Fonts

`docs/guide-src/fonts/` contains the three typefaces the PDF guide is set in, each under the
SIL Open Font License 1.1 (licence texts next to the files). The UI loads the same faces from
the Fontsource packages.

| Typeface | Copyright |
| --- | --- |
| Instrument Sans | 2022 The Instrument Sans Project Authors |
| Martian Mono | 2020 The Martian Mono Project Authors |
| Unbounded | 2022 The Unbounded Project Authors |

## Python packages

| Package | Licence |
| --- | --- |
| FastAPI, Pydantic, sounddevice, pyFluidSynth, Mido, python-rtmidi | MIT |
| Uvicorn, websockets, NumPy, SciPy, soundfile, python-dotenv | BSD-3-Clause |
| Numba | BSD-2-Clause |
| librosa | ISC |
| google-genai, python-multipart | Apache-2.0 |
| soxr | LGPL-2.1-or-later |
| Pedalboard | GPL-3.0 |

## JavaScript packages

| Package | Licence |
| --- | --- |
| React, three.js, @react-three/fiber, @react-three/drei, Vite, Tailwind CSS | MIT |
| TypeScript | Apache-2.0 |
| @fontsource-variable/instrument-sans, martian-mono, unbounded | OFL-1.1 |

## Names

Hammond, Leslie, Rhodes, Wurlitzer, DX7, M1, 808, 909 and similar names appear in preset names
and descriptions only to say what a sound is modelled after. They belong to their owners. No
samples or code from those products are included. "Gemini" is a trademark of Google; Helium
Studio is an independent project and is not affiliated with or endorsed by Google.
