# Helium Studio frontend

Vite + React + TypeScript, three.js via @react-three/fiber, Tailwind CSS v4.

```bash
pnpm install
pnpm dev        # http://localhost:5173, proxies /ws /api /exports to http://127.0.0.1:8000
pnpm build      # type-checks, then writes dist/ (the backend serves it at /)
```

Point the dev proxy somewhere else with `HELIUM_BACKEND=http://host:port pnpm dev`.

## Mock mode

`?mock=1` runs the whole UI against an in-browser stand-in for the backend
(`src/lib/mock.ts`): demo song, 30 Hz telemetry, canned Helium replies. Extra flags:

| flag | shows |
| --- | --- |
| `&empty=1` | no tracks yet (starters + example prompts) |
| `&stopped=1` | transport stopped |
| `&ptt=1` | push-to-talk held (stage "listening" state) |
| `&nokey=1` | no model key yet: the form on the start screen (with `&empty=1`) or in a banner |
| `&uncal=1` | recording delay not measured: the first take asks for it |
| `&nomidi=1` | no MIDI controller plugged in |
| `&count=count_in` / `recording` / `processing` | recording overlay |

## Layout of the code

- `src/lib/studio.ts` WebSocket link (auto-reconnect) and message routing; `src/types.ts` is the wire contract.
- `src/lib/live.ts` 30 Hz telemetry kept outside React; the stage reads it per frame, HUD meters write to the DOM.
- `src/lib/mic.ts` browser-microphone streaming (mono Float32 PCM frames) for `mic_source: "browser"`.
- `src/stage/` the 3D stage: `shared.ts` (per-frame conductor), `systems.ts` (tunnel, bass road, chord slabs, ribbons, shockwaves, sparks, voice ring).
- `src/components/` HUD: `TopBar`, `Mixer` + `TrackStrip`, `CommandHUD` (feed + prompt), `TalkOrb`, overlays and menus.
