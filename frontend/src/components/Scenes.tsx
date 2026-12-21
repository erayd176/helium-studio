import { useEffect, useRef, useState } from "react";
import { SCENE_SLOTS, launchScene, saveScene } from "../lib/scenes";
import { useStore } from "../lib/store";
import { tool } from "../lib/studio";
import type { SceneInfo } from "../types";
import { Floating, MenuItems } from "./Menu";

function Pad({ slot, info, on }: { slot: string; info: SceneInfo | undefined; on: boolean }) {
  const n = Number(slot);
  const btn = useRef<HTMLButtonElement>(null);
  const [menu, setMenu] = useState<null | "menu" | "rename">(null);
  const [name, setName] = useState("");
  const [queued, setQueued] = useState(false);
  const hold = useRef(0);
  const held = useRef(false);

  // a launch lands on the next bar: the pad blinks until the studio says it is the one playing
  useEffect(() => {
    if (!queued) return;
    const t = window.setTimeout(() => setQueued(false), 5000);
    return () => window.clearTimeout(t);
  }, [queued]);
  useEffect(() => {
    if (on) setQueued(false);
  }, [on]);
  useEffect(() => () => window.clearTimeout(hold.current), []);

  const named = !!info && !!info.name?.trim() && !/^scene\s*\d*$/i.test(info.name.trim());
  const title = info
    ? `${named ? info.name : `Scene ${slot}`}: ${info.tracks} ${info.tracks === 1 ? "track" : "tracks"}. Click or press ${slot} to launch on the next bar. Right-click for more.`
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
        className={`pad ${queued && !on ? "lamp-blink" : ""}`}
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
          if (info) {
            setQueued(true);
            launchScene(n);
          } else saveScene(n);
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
        {named && <span className="truncate">{info.name}</span>}
      </button>

      {menu === "menu" && info && btn.current && (
        <Floating anchor={btn.current} label={`Scene ${slot}`} onClose={() => setMenu(null)}>
          <MenuItems
            close={() => setMenu(null)}
            items={[
              {
                label: "Launch",
                note: `key ${slot}`,
                onSelect: () => {
                  setQueued(true);
                  launchScene(n);
                },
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

/**
 * Eight scene pads. A scene remembers what every track plays and which ones are muted;
 * launching it swaps the whole band on the next bar. Empty pads save what is playing now.
 */
export function Scenes() {
  const scenes = useStore((s) => s.song?.scenes);
  const current = useStore((s) => s.song?.scene ?? null);
  const hasTracks = useStore((s) => !!s.song && Object.keys(s.song.tracks).length > 0);
  if (!hasTracks && !scenes?.length) return null;
  const by = new Map((scenes ?? []).map((s) => [String(s.slot), s]));
  return (
    <div className="pointer-events-auto mx-auto mt-1.5 flex w-full max-w-[460px] items-center gap-[3px]" role="group" aria-label="Scenes">
      {SCENE_SLOTS.map((slot) => (
        <Pad key={slot} slot={slot} info={by.get(slot)} on={current !== null && String(current) === slot} />
      ))}
    </div>
  );
}
