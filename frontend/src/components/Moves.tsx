import { useRef, useState } from "react";
import { live, useLive } from "../lib/live";
import { tool } from "../lib/studio";
import type { FadeInfo } from "../types";
import { RampIcon } from "./icons";
import { Floating } from "./Menu";

const LENGTHS = [1, 2, 4, 8, 16];
const NAME: Record<FadeInfo["kind"], string> = {
  in: "Fading in",
  out: "Fading out",
  open: "Filter opening",
  close: "Filter closing",
  sweep: "Filter sweep",
  build: "Build-up",
};

interface Move {
  label: string;
  note: string;
  run: (bars: number) => void;
}

const fade = (action: string, ids?: string[]) => (bars: number) => tool("fade", { action, bars, ...(ids ? { track_ids: ids } : {}) });

const MIX_MOVES: Move[] = [
  { label: "Build up", note: "lows drain out, then slam back", run: fade("build_up") },
  { label: "Filter sweep", note: "down and back up", run: fade("filter_sweep") },
  { label: "Close the filter", note: "stays muffled", run: fade("close_filter") },
  { label: "Open the filter", note: "back to bright", run: fade("open_filter") },
  { label: "Drop to bass and drums", note: "the rest comes back", run: (bars) => tool("mix_and_arrange", { action: "drop_to_bass_and_drums", for_bars: bars }) },
  { label: "Fade in", note: "from silence", run: fade("fade_in") },
  { label: "Fade out", note: "then stop", run: fade("fade_out") },
];

const trackMoves = (id: string): Move[] => [
  { label: "Fade in", note: "unmutes it", run: fade("fade_in", [id]) },
  { label: "Fade out", note: "then muted", run: fade("fade_out", [id]) },
  { label: "Filter sweep", note: "down and back up", run: fade("filter_sweep", [id]) },
  { label: "Close the filter", note: "stays muffled", run: fade("close_filter", [id]) },
  { label: "Open the filter", note: "back to bright", run: fade("open_filter", [id]) },
];

let lastBars = 4;

function MovePanel({ anchor, moves, title, running, onClose }: { anchor: HTMLElement; moves: Move[]; title: string; running: string; onClose: () => void }) {
  const [bars, setBars] = useState(lastBars);
  return (
    <Floating anchor={anchor} label={title} width={286} onClose={onClose}>
      <div className="flex items-center justify-between gap-3 px-2 pb-1.5 pt-1">
        <span className="text-[12px] text-low">Takes</span>
        <div className="seg seg-sm" role="group" aria-label="How many bars it takes">
          {LENGTHS.map((n) => (
            <button
              key={n}
              type="button"
              className="min-w-[30px]"
              aria-pressed={bars === n}
              aria-label={`${n} ${n === 1 ? "bar" : "bars"}`}
              onClick={() => {
                lastBars = n;
                setBars(n);
              }}
            >
              {n}
            </button>
          ))}
        </div>
        <span className="text-[12px] text-low">{bars === 1 ? "bar" : "bars"}</span>
      </div>
      {running && (
        <button
          type="button"
          role="menuitem"
          className="menu-item !text-glow"
          onClick={() => {
            onClose();
            tool("fade", { action: "stop" });
          }}
        >
          <span>Stop it now</span>
          <small>{running}</small>
        </button>
      )}
      {moves.map((m) => (
        <button
          key={m.label}
          type="button"
          role="menuitem"
          className="menu-item"
          onClick={() => {
            onClose();
            m.run(bars);
          }}
        >
          <span>{m.label}</span>
          <small>{m.note}</small>
        </button>
      ))}
    </Floating>
  );
}

const left = (f: FadeInfo) => Math.max(1, Math.ceil(f.bars * (1 - f.progress) - 0.001));

/** Build-ups, sweeps and fades for the whole mix. While one runs, the button counts its bars down. */
export function MixMoves() {
  const btn = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const running = useLive((l) => (l.fades.length ? `${NAME[l.fades[0].kind]}, ${left(l.fades[0])} to go` : ""));
  const count = useLive((l) => (l.fades.length ? left(l.fades[0]) : 0));
  return (
    <>
      <button
        ref={btn}
        type="button"
        className="pad pad-tool w-[36px]"
        data-on={count ? "1" : "0"}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={running ? `Moves over several bars. ${running}` : "Moves over several bars: build-ups, sweeps and fades"}
        title={running || "Build-ups, sweeps and fades"}
        onClick={() => setOpen(!open)}
      >
        {count ? <span className="tnum">{count}</span> : <RampIcon size={16} />}
      </button>
      {open && btn.current && <MovePanel anchor={btn.current} moves={MIX_MOVES} title="Moves for the whole mix" running={running} onClose={() => setOpen(false)} />}
    </>
  );
}

/** The same for one track, in its inspector. */
export function TrackMoves({ id }: { id: string }) {
  const btn = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const find = () => live.fades.find((f) => f.track === id);
  const running = useLive(() => {
    const f = find();
    return f ? `${NAME[f.kind]}, ${left(f)} to go` : "";
  });
  return (
    <>
      <button ref={btn} type="button" className="btn btn-sm" aria-haspopup="menu" aria-expanded={open} title={running || "Fade it in or out, or move its filter, over several bars"} onClick={() => setOpen(!open)}>
        Fade
      </button>
      {open && btn.current && <MovePanel anchor={btn.current} moves={trackMoves(id)} title={`Fades for ${id}`} running={running} onClose={() => setOpen(false)} />}
    </>
  );
}
