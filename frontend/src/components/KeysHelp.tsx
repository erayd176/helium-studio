import { setState, useStore } from "../lib/store";
import { Dialog } from "./Dialog";

export function Key({ children }: { children: string }) {
  return (
    <kbd className="rounded-[6px] border border-white/15 bg-white/[0.05] px-1.5 py-px font-sans text-[11px] text-mid">{children}</kbd>
  );
}

const mac = /Mac|iPhone|iPad/.test(navigator.platform);

const GROUPS: { title: string; keys: [string[], string][] }[] = [
  {
    title: "Talk",
    keys: [
      [["space"], "hold to talk, let go to send"],
      [["T"], "tap to talk, sends when you pause"],
      [["/"], "type a command"],
      [["esc"], "drop what is listening or recording"],
    ],
  },
  {
    title: "Takes",
    keys: [
      [["H"], "hum a melody, 2 bars (shift: 4)"],
      [["B"], "beatbox a beat, 2 bars (shift: 4)"],
      [["V"], "sing a loop, 4 bars (shift: 8)"],
      [["alt", "V"], "sing for as long as the loop"],
    ],
  },
  {
    title: "Play",
    keys: [
      [["P"], "play or stop"],
      [["1–8"], "launch a scene"],
      [["shift", "1–8"], "save a scene"],
      [["M", "1–9"], "hold M: mute that track"],
      [["S", "1–9"], "hold S: solo that track"],
    ],
  },
  {
    title: "Studio",
    keys: [
      [["R"], "record what you play to a WAV"],
      [["G"], "tap the tempo, four times or more"],
      [["C"], "metronome on or off"],
      [[mac ? "⌘Z" : "Ctrl Z"], "undo (with shift: redo)"],
      [["?"], "this list"],
    ],
  },
];

export function KeysHelp() {
  const open = useStore((s) => s.keysOpen);
  if (!open) return null;
  const close = () => setState({ keysOpen: false });
  return (
    <Dialog label="All keys" onClose={close} width={680}>
      <div className="flex items-center justify-between">
        <h2 className="m-0 text-[16px] font-semibold text-hi">Keys</h2>
        <button type="button" className="btn btn-sm" onClick={close}>
          Close
        </button>
      </div>
      <div className="mt-3 grid gap-x-8 gap-y-4 sm:grid-cols-2">
        {GROUPS.map((g) => (
          <section key={g.title} aria-label={g.title}>
            <h3 className="m-0 mb-1.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-low">{g.title}</h3>
            <dl className="m-0 space-y-1.5">
              {g.keys.map(([keys, what]) => (
                <div key={what} className="grid grid-cols-[86px_minmax(0,1fr)] items-baseline gap-2">
                  <dt className="flex gap-1">
                    {keys.map((k) => (
                      <Key key={k}>{k}</Key>
                    ))}
                  </dt>
                  <dd className="m-0 text-[13px] leading-snug text-mid">{what}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </Dialog>
  );
}
