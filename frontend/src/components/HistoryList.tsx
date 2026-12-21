import { useEffect, useRef, useState } from "react";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { ago } from "../lib/theme";
import type { HistoryEntry } from "../types";
import { FlagIcon, KeysIcon, MicIcon, RecIcon, ScenesIcon, SlidersIcon } from "./icons";

function useNow(everyMs: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), everyMs);
    return () => window.clearInterval(t);
  }, [everyMs]);
  return now;
}

const SOURCE_TEXT: Record<HistoryEntry["source"], string> = {
  voice: "spoken",
  text: "typed",
  ui: "done by hand",
  take: "recorded",
  scene: "scene",
  system: "studio",
};

function Glyph({ source }: { source: HistoryEntry["source"] }) {
  const size = 14;
  if (source === "voice") return <MicIcon size={size} />;
  if (source === "text") return <KeysIcon size={size} />;
  if (source === "ui") return <SlidersIcon size={size} />;
  if (source === "take") return <RecIcon size={size} />;
  if (source === "scene") return <ScenesIcon size={size} />;
  return <i className="block h-1.5 w-1.5 rounded-full bg-current" />;
}

const NODE = "relative z-[1] grid h-[22px] w-[22px] place-items-center rounded-full bg-[rgba(26,21,41,0.94)]";

/**
 * The session as a timeline, newest at the bottom. Everything above the marker is in the
 * loop; what is below it was undone. Click any point to take the loop there.
 */
export function HistoryList({ fill }: { fill: boolean }) {
  const entries = useStore((s) => s.history);
  const index = useStore((s) => s.historyIndex);
  const now = useNow(20000);
  const scroller = useRef<HTMLDivElement>(null);

  // keep "you are here" in view as the timeline grows or the position moves
  useEffect(() => {
    const el = scroller.current;
    const here = el?.querySelector<HTMLElement>("[aria-current='true']");
    if (!el || !here) return;
    const r = here.getBoundingClientRect();
    const R = el.getBoundingClientRect();
    if (r.bottom > R.bottom - 4) el.scrollTop += r.bottom - R.bottom + 8;
    else if (r.top < R.top + 4) el.scrollTop -= R.top - r.top + 8;
    el.dataset.fade = el.scrollTop > 2 ? "1" : "0";
  }, [index, entries.length]);

  const jump = (to: number) => {
    if (to !== index) send({ type: "history_jump", index: to });
  };

  return (
    <div
      ref={scroller}
      className={`thin-scroll feed-fade min-h-0 overflow-y-auto p-2 ${fill ? "flex-1" : ""}`}
      onScroll={(e) => (e.currentTarget.dataset.fade = e.currentTarget.scrollTop > 2 ? "1" : "0")}
    >
      <ol className="relative m-0 list-none p-0 before:absolute before:bottom-4 before:left-[14.5px] before:top-4 before:w-px before:bg-white/10" aria-label="Session history">
        <li>
          <button
            type="button"
            className="hist-row"
            aria-current={index === 0 ? "true" : undefined}
            title={index === 0 ? "You are here" : "Undo everything: back to how the session started"}
            onClick={() => jump(0)}
          >
            <span className={`${NODE} ${index === 0 ? "text-glow" : "text-low"}`}>
              <FlagIcon size={14} />
            </span>
            <span className="self-center text-[13px] text-mid">Session start</span>
            <span />
          </button>
        </li>
        {entries.map((e, i) => {
          const here = i + 1 === index;
          const undone = i >= index;
          return (
            <li key={i}>
              <button
                type="button"
                className="hist-row"
                data-undone={undone ? "1" : "0"}
                aria-current={here ? "true" : undefined}
                title={here ? "You are here" : undone ? "Undone. Click to redo up to here" : "Click to go back to this point"}
                onClick={() => jump(i + 1)}
              >
                <span className={`${NODE} ${here ? "text-glow" : "text-low"}`} title={SOURCE_TEXT[e.source] ?? e.source}>
                  <Glyph source={e.source} />
                </span>
                <span className="min-w-0 leading-snug">
                  <span className="line-clamp-2 text-[13px] text-hi">{e.label || "Change"}</span>
                  {e.detail && (
                    <span className="block truncate text-[11.5px] text-low" title={e.detail}>
                      {e.detail}
                    </span>
                  )}
                </span>
                <span className="tnum flex items-center gap-1.5 whitespace-nowrap pt-[3px] text-[11px] text-low">
                  {ago(e.t, now)}
                  {here && <i className="block h-1.5 w-1.5 rounded-full bg-glow shadow-[0_0_8px_1px_rgba(255,177,153,0.7)]" aria-hidden="true" />}
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      {entries.length === 0 && (
        <p className="m-0 px-2 pb-2 pt-1 text-[13px] leading-snug text-low">
          Nothing has changed yet. Every change lands here, and one click takes the loop back to any of them.
        </p>
      )}
    </div>
  );
}
