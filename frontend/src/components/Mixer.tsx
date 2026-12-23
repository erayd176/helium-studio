import { useCallback, useRef, useState, type ReactNode } from "react";
import { useTelemetry } from "../lib/live";
import { loopBars } from "../lib/loop";
import { quickTake } from "../lib/ptt";
import { setState, useStore } from "../lib/store";
import { groupTracks } from "../lib/strips";
import type { Track } from "../types";
import { ChevronIcon, PlusIcon } from "./icons";
import { MenuButton } from "./Menu";
import { KeyboardRow } from "./MidiPanel";
import { LoopLength } from "./SongPanel";
import { TrackStrip } from "./TrackStrip";

function MasterMeter() {
  const bar = useRef<HTMLDivElement>(null);
  const shown = useRef(0);
  useTelemetry((l) => {
    const raw = Math.min(1, Math.sqrt(Math.max(0, l.master)));
    shown.current = raw > shown.current ? raw : shown.current + (raw - shown.current) * 0.25;
    if (bar.current) bar.current.style.transform = `scaleX(${shown.current.toFixed(3)})`;
  });
  return (
    <div className="h-[3px] w-14 overflow-hidden rounded-full bg-white/10" title="Master level" aria-hidden="true">
      <div ref={bar} className="h-full origin-left bg-glow" style={{ transform: "scaleX(0)" }} />
    </div>
  );
}

interface GroupProps {
  title: string;
  /** shown on the header line while the group is empty */
  hint: string;
  tracks: Track[];
  add: ReactNode;
  children: (t: Track) => ReactNode;
}

/** A family of tracks. An empty one is just its header line, with the way to fill it. */
function Group({ title, hint, tracks, add, children }: GroupProps) {
  return (
    <section aria-label={title}>
      <header className="flex h-8 items-center gap-2 pl-2 pr-0.5">
        <h3 className="m-0 text-[11.5px] font-semibold tracking-[0.02em] text-mid">{title}</h3>
        {tracks.length > 0 && <span className="tnum text-[11.5px] text-low">{tracks.length}</span>}
        <span className="min-w-0 flex-1 truncate text-[11.5px] text-low">{tracks.length === 0 ? hint : ""}</span>
        {add}
      </header>
      {tracks.length > 0 && <ul className="m-0 list-none p-0">{tracks.map(children)}</ul>}
    </section>
  );
}

/**
 * The tracks, grouped by where they came from: the band Helium (or the library) plays,
 * the parts made from your own mouth, and sung loops. `sheet` = inside the small-screen drawer.
 */
export function Mixer({ sheet = false }: { sheet?: boolean }) {
  const song = useStore((s) => s.song);
  const midi = useStore((s) => !!s.config?.midi_out);
  const [collapsed, setCollapsed] = useState(false);
  const [openId, setOpenId] = useState<string | null>(null);
  const toggle = useCallback((id: string) => setOpenId((cur) => (cur === id ? null : id)), []);

  const tracks = song ? Object.values(song.tracks) : [];
  const anySolo = tracks.some((t) => t.solo);
  const { band, hummed, voice } = groupTracks(song);
  const order = [...band, ...hummed, ...voice].map((t) => t.id);
  const loopLen = loopBars(song);
  const open = sheet || !collapsed;

  const strip = (t: Track) => (
    <TrackStrip key={t.id} track={t} number={order.indexOf(t.id) + 1} midiAvailable={midi} open={openId === t.id} audible={!t.muted && (!anySolo || t.solo)} onToggle={toggle} />
  );

  return (
    <section
      aria-label="Tracks"
      data-keep-browser
      className={`pointer-events-auto flex min-h-0 flex-col rounded-[var(--radius-panel)] ${
        sheet ? "glass-strong h-[min(64dvh,calc(100dvh-350px-var(--safe-t)-var(--safe-b)))] min-h-[240px] w-full" : "glass max-h-[calc(100dvh-108px)] w-[372px] min-[1440px]:w-[424px]"
      }`}
    >
      <header className="flex h-11 shrink-0 items-center gap-3 pl-4 pr-2">
        <h2 className="m-0 text-[13px] font-semibold text-hi">Tracks</h2>
        <span className="tnum text-[12px] text-low">{tracks.length}</span>
        <span className="flex-1" />
        {tracks.length > 0 && (
          <label className="flex items-center gap-1.5 text-[12px] text-low" title="Length of the whole loop: shorter parts repeat, longer ones are cut">
            Loop
            <LoopLength className="!h-6 !w-[84px]" />
          </label>
        )}
        <MasterMeter />
        {!sheet && (
          <button
            type="button"
            className="icon-btn h-8 w-8"
            aria-label={collapsed ? "Show tracks" : "Hide tracks"}
            aria-expanded={!collapsed}
            onClick={() => setCollapsed(!collapsed)}
          >
            <ChevronIcon size={16} style={{ transform: collapsed ? undefined : "rotate(180deg)", transition: "transform .18s" }} />
          </button>
        )}
      </header>

      {open && (
        <div data-scroller className="thin-scroll min-h-0 overflow-y-auto px-2 pb-2">
          <Group
            title="Band"
            hint="ask for a part, or pick a sound"
            tracks={band}
            add={
              <button type="button" className="icon-btn h-7 w-7" aria-label="Add a sound" title="Add a track from the sound library" onClick={() => setState({ browser: { mode: "add" } })}>
                <PlusIcon size={15} />
              </button>
            }
          >
            {strip}
          </Group>

          <Group
            title="Hummed"
            hint="hum a melody, beatbox a beat"
            tracks={hummed}
            add={
              <MenuButton
                label="Hum, beatbox or sample"
                title="Make a track with your mouth"
                items={[
                  { label: "Hum a melody", note: "2 bars · H", onSelect: () => quickTake("hum", 2) },
                  { label: "Hum a melody", note: "4 bars · shift H", onSelect: () => quickTake("hum", 4) },
                  { label: "Hum a melody", note: "8 bars", onSelect: () => quickTake("hum", 8) },
                  "divider",
                  { label: "Beatbox a beat", note: "2 bars · B", onSelect: () => quickTake("beatbox", 2) },
                  { label: "Beatbox a beat", note: "4 bars · shift B", onSelect: () => quickTake("beatbox", 4) },
                  { label: "Beatbox a beat", note: "8 bars", onSelect: () => quickTake("beatbox", 8) },
                  "divider",
                  { label: "Sample my voice", note: "1 bar, becomes an instrument", onSelect: () => quickTake("sample", 1) },
                ]}
              >
                <PlusIcon size={15} />
              </MenuButton>
            }
          >
            {strip}
          </Group>

          <Group
            title="Voice"
            hint="sing a loop"
            tracks={voice}
            add={
              <MenuButton
                label="Sing a loop"
                title="Record a sung loop"
                items={[
                  { label: "Sing a loop", note: "4 bars · V", onSelect: () => quickTake("vocal", 4) },
                  { label: "Sing a loop", note: "8 bars · shift V", onSelect: () => quickTake("vocal", 8) },
                  "divider",
                  {
                    label: "Sing the whole loop",
                    note: loopLen ? `as long as what is playing: ${loopLen} bars · alt V` : "as long as what is playing · alt V",
                    onSelect: () => quickTake("vocal", "loop"),
                  },
                ]}
              >
                <PlusIcon size={15} />
              </MenuButton>
            }
          >
            {strip}
          </Group>
        </div>
      )}
      {open && <KeyboardRow />}
    </section>
  );
}
