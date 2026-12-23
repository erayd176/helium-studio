import { useEffect, useRef, useState } from "react";
import { SCENE_SLOTS, launchScene, saveScene } from "../lib/scenes";
import { useLive, useTelemetry } from "../lib/live";
import { useStore } from "../lib/store";
import { send, tool } from "../lib/studio";
import type { SceneInfo } from "../types";
import { Floating, MenuButton, MenuItems } from "./Menu";
import { MixMoves } from "./Moves";

/** `waits`: bars until this scene comes in, 0 = it is not on its way */
function Pad({ slot, info, on, waits, every }: { slot: string; info: SceneInfo | undefined; on: boolean; waits: number; every: number }) {
  const n = Number(slot);
  const btn = useRef<HTMLButtonElement>(null);
  const [menu, setMenu] = useState<null | "menu" | "rename">(null);
  const [name, setName] = useState("");
  const hold = useRef(0);
  const held = useRef(false);

  useEffect(() => () => window.clearTimeout(hold.current), []);

  const named = !!info && !!info.name?.trim() && !/^scene\s*\d*$/i.test(info.name.trim());
  const title = info
    ? `${named ? info.name : `Scene ${slot}`}: ${info.tracks} ${info.tracks === 1 ? "track" : "tracks"}. ${waits ? `Comes in ${waits === 1 ? "on the next bar" : `${waits} bars from now`}. Click again to call it off.` : `Click or press ${slot} to launch ${every === 1 ? "on the next bar" : `on the next ${every} bars`}. Right-click for more.`}`
    : `Save what is playing as scene ${slot} (Shift+${slot})`;

  const openMenu = () => {
    if (!info) return;
    setName(named ? info.name : "");
    setMenu("menu");
  };

  return (
    <>
      <button
        ref={btn}
        type="button"
        className={`pad ${waits ? "lamp-blink" : ""}`}
        data-filled={info ? "1" : "0"}
        data-on={on ? "1" : "0"}
        aria-pressed={info ? on : undefined}
        aria-label={info ? `Scene ${slot}${named ? `, ${info.name}` : ""}${on ? ", playing" : ""}` : `Scene ${slot}, empty. Save what is playing`}
        aria-haspopup={info ? "menu" : undefined}
        title={title}
        onClick={() => {
          if (held.current) {
            held.current = false;
            return;
          }
          if (info) launchScene(n);
          else saveScene(n);
        }}
        onContextMenu={(e) => {
          if (!info) return;
          e.preventDefault();
          openMenu();
        }}
        onPointerDown={(e) => {
          held.current = false;
          if (!info || e.button !== 0) return;
          window.clearTimeout(hold.current);
          hold.current = window.setTimeout(() => {
            held.current = true;
            openMenu();
          }, 520);
        }}
        onPointerUp={() => window.clearTimeout(hold.current)}
        onPointerLeave={() => window.clearTimeout(hold.current)}
        onPointerCancel={() => window.clearTimeout(hold.current)}
      >
        <span className={`tnum ${named ? "opacity-55" : ""}`}>{slot}</span>
        {named && waits < 2 && <span className="truncate">{info.name}</span>}
        {waits > 1 && <span className="tnum text-glow">in {waits}</span>}
      </button>

      {menu === "menu" && info && btn.current && (
        <Floating anchor={btn.current} label={`Scene ${slot}`} onClose={() => setMenu(null)}>
          <MenuItems
            close={() => setMenu(null)}
            items={[
              {
                label: "Launch",
                note: `key ${slot}`,
                onSelect: () => launchScene(n),
              },
              { label: "Save over it", note: `shift ${slot}`, onSelect: () => saveScene(n) },
              // close() runs first, so this lands last: the menu turns into the name field
              { label: "Rename", onSelect: () => setMenu("rename") },
              "divider",
              { label: "Clear", danger: true, onSelect: () => tool("scene", { action: "clear", slot: n }) },
            ]}
          />
        </Floating>
      )}

      {menu === "rename" && btn.current && (
        <Floating anchor={btn.current} label={`Rename scene ${slot}`} role="dialog" onClose={() => setMenu(null)}>
          <form
            className="flex gap-1.5 p-1"
            onSubmit={(e) => {
              e.preventDefault();
              const v = name.trim();
              if (v) tool("scene", { action: "rename", slot: n, name: v });
              setMenu(null);
              btn.current?.focus({ preventScroll: true });
            }}
          >
            <input
              className="field field-sm w-[150px]"
              placeholder={`Scene ${slot}`}
              aria-label={`Name for scene ${slot}`}
              maxLength={18}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
            <button type="submit" className="btn btn-sm btn-glow" disabled={!name.trim()}>
              Rename
            </button>
          </form>
        </Floating>
      )}
    </>
  );
}

const EVERY = [1, 2, 4, 8];

/** When a launched scene comes in: on the next bar, or on the next 2, 4 or 8. */
function LaunchBars({ every }: { every: number }) {
  const says = (n: number) => (n === 1 ? "On the next bar" : `On the next ${n} bars`);
  return (
    <MenuButton
      className="pad pad-tool w-[42px]"
      label={`Scenes start: ${says(every).toLowerCase()}`}
      items={EVERY.map((n) => ({
        label: says(n),
        note: n === every ? "now" : undefined,
        onSelect: () => send({ type: "setting", key: "launch_bars", value: n }),
      }))}
    >
      <span className="tnum">{every === 1 ? "1 bar" : `${every} bars`}</span>
    </MenuButton>
  );
}

/**
 * Eight scene pads. A scene remembers what every track plays and which ones are muted;
 * launching it swaps the whole band on the next bar. Empty pads save what is playing now.
 */
export function Scenes() {
  const scenes = useStore((s) => s.song?.scenes);
  const current = useStore((s) => s.song?.scene ?? null);
  const hasTracks = useStore((s) => !!s.song && Object.keys(s.song.tracks).length > 0);
  const every = useStore((s) => s.config?.launch_bars ?? 1);
  const playing = useStore((s) => !!s.song?.playing);
  // two ways to wait: queued for a later bar, or already prepared for the very next one
  const queued = useLive((l) => (l.queued ? `${l.queued.slot}:${l.queued.bars}` : ""));
  const [landing, setLanding] = useState<{ slot: string; until: number } | null>(null);
  const before = useRef(current);
  useEffect(() => {
    if (current !== before.current && current !== null && playing) setLanding({ slot: String(current), until: performance.now() + 250 });
    before.current = current;
  }, [current, playing]);
  useTelemetry((l) => {
    if (landing && !l.pending && performance.now() > landing.until) setLanding(null);
  });
  const waits = (slot: string) => {
    const [q, bars] = queued.split(":");
    return q === slot ? Number(bars) : landing?.slot === slot ? 1 : 0;
  };
  if (!hasTracks && !scenes?.length) return null;
  const by = new Map((scenes ?? []).map((s) => [String(s.slot), s]));
  return (
    <div className="pointer-events-auto mx-auto mt-1.5 flex w-full max-w-[460px] items-center gap-[3px] min-[1440px]:max-w-[540px]" role="group" aria-label="Scenes">
      <LaunchBars every={every} />
      {SCENE_SLOTS.map((slot) => (
        <Pad key={slot} slot={slot} info={by.get(slot)} on={current !== null && String(current) === slot} waits={waits(slot)} every={every} />
      ))}
      <MixMoves />
    </div>
  );
}
