import { memo, useEffect, useRef, useState, type CSSProperties } from "react";
import { useTelemetry } from "../lib/live";
import { soundLabel } from "../lib/sounds";
import { setState, useStore } from "../lib/store";
import { send } from "../lib/studio";
import { humanize, roleColor } from "../lib/theme";
import type { Track } from "../types";
import { ClipLane } from "./ClipLane";
import { Inspector, fxInUse, tabsFor, type InspectorTab } from "./Inspector";
import { MoreIcon } from "./icons";

const MAX_GAIN = 1.5;

interface Props {
  track: Track;
  /** 1 = the top strip: M+1 mutes it, S+1 solos it */
  number: number;
  midiAvailable: boolean;
  /** its inspector is showing */
  open: boolean;
  /** false when muted, or when another track is soloed */
  audible: boolean;
  onToggle: (id: string) => void;
}

function TrackStripInner({ track, number, midiAvailable, open, audible, onToggle }: Props) {
  const color = roleColor(track.role);
  const catalog = useStore((s) => s.catalog);
  const [gain, setGain] = useState(track.gain);
  const [tab, setTab] = useState<InspectorTab>(() => tabsFor(track)[0]);
  const dragging = useRef(false);
  const lastSent = useRef(0);
  const root = useRef<HTMLLIElement>(null);
  const level = useRef<HTMLDivElement>(null);
  const spine = useRef<HTMLSpanElement>(null);
  const ride = useRef<HTMLDivElement>(null);
  const shown = useRef(0);

  useEffect(() => {
    if (!dragging.current) setGain(track.gain);
  }, [track.gain]);

  // An opened inspector must be reachable without hunting for it: bring its end into the panel.
  useEffect(() => {
    if (!open) return;
    const el = root.current;
    const sc = el?.closest<HTMLElement>("[data-scroller]");
    if (!el || !sc) return;
    const r = el.getBoundingClientRect();
    const R = sc.getBoundingClientRect();
    if (r.bottom > R.bottom) sc.scrollTop += Math.min(r.top - R.top, r.bottom - R.bottom + 6);
  }, [open, tab]);

  useTelemetry((l) => {
    const raw = Math.min(1, Math.sqrt(Math.max(0, l.levels[track.id] ?? 0)));
    // fast attack, slower fall: reads like a meter, not a flicker
    shown.current = raw > shown.current ? raw : shown.current + (raw - shown.current) * 0.3;
    const v = shown.current < 0.004 ? 0 : shown.current;
    if (ride.current) {
      // a fade or filter move in progress: a thin line fills up over the fader
      const f = l.fades.find((x) => x.track === track.id || (x.track === "" && !track.muted));
      ride.current.style.transform = `scaleX(${f ? Math.max(0.02, f.progress).toFixed(3) : 0})`;
    }
    if (level.current) level.current.style.transform = `scaleX(${v.toFixed(3)})`;
    if (spine.current) {
      spine.current.style.opacity = (0.4 + v * 0.6).toFixed(2);
      spine.current.style.boxShadow = v > 0.05 ? `0 0 ${Math.round(4 + v * 12)}px ${color}` : "none";
    }
  });

  const mix = (patch: { gain?: number; muted?: boolean; solo?: boolean }, force = false) => {
    const now = performance.now();
    if (!force && now - lastSent.current < 33) return;
    lastSent.current = now;
    send({ type: "mix", track_id: track.id, ...patch });
  };

  const show = (t: InspectorTab) => {
    setTab(t);
    if (!open) onToggle(track.id);
  };

  const isLoop = track.patch.engine === "audio_loop";
  const isVoice = track.role === "vocal";
  const drums = track.role === "drums" || track.role === "percussion";
  const name = humanize(track.id);
  const sound = soundLabel(catalog, track);
  const used = fxInUse(track.fx, track.pan);
  const hasFx = used.tone || used.move || used.space || used.dyn;
  const barsText = `${track.length_bars} ${track.length_bars === 1 ? "bar" : "bars"}`;
  const laneLabel = isLoop ? `${name}: recorded loop, ${barsText}` : `${name}: ${track.notes.length} ${track.notes.length === 1 ? "note" : "notes"} over ${barsText}`;

  return (
    <li
      ref={root}
      className="rounded-[12px] transition-colors hover:bg-white/[0.035] data-[open='1']:bg-white/[0.045]"
      data-open={open ? "1" : "0"}
      style={{ "--tint": color } as CSSProperties}
    >
      <div className="transition-opacity duration-200 data-[dim='1']:opacity-45" data-dim={audible ? "0" : "1"}>
        <div className="flex h-[42px] items-center gap-2 pr-1.5">
          <span className="tnum -mr-1 w-[13px] shrink-0 text-right text-[10px] text-low" title={number < 10 ? `Hold M or S and press ${number}: mute or solo` : undefined}>
            {number}
          </span>
          <span ref={spine} className="h-7 w-[3px] shrink-0 rounded-full" style={{ background: color, opacity: 0.4 }} aria-hidden="true" />
          <div className="min-w-0 flex-1 leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="truncate text-[13.5px] font-medium text-hi">{name}</span>
              {hasFx && (
                <button
                  type="button"
                  className="shrink-0 rounded-[5px] border-none bg-white/[0.07] px-1 text-[9.5px] font-semibold uppercase leading-[15px] tracking-[0.06em] text-mid hover:bg-white/[0.14] hover:text-hi"
                  title="Effects are shaping this track. Open them"
                  aria-label={`${name} effects`}
                  onClick={() => show("fx")}
                >
                  fx
                </button>
              )}
            </div>
            {isLoop && !isVoice ? (
              <div className="truncate text-[11.5px] text-low">{sound}</div>
            ) : (
              <button
                type="button"
                className="block max-w-full truncate border-none bg-transparent p-0 text-left text-[11.5px] text-low transition-colors hover:text-glow"
                title={isVoice ? "Change the voice character" : "Change the sound"}
                aria-label={`${name} sound: ${sound}. Change`}
                onClick={() => (isVoice ? show("voice") : setState({ browser: { mode: "swap", trackId: track.id } }))}
              >
                {sound}
              </button>
            )}
          </div>

          <div className="fader w-[92px] shrink-0 min-[1440px]:w-[116px]" title={`Volume ${Math.round(gain * 100)}%`}>
            <div className="fader-groove">
              <div ref={level} className="fader-level" />
            </div>
            <div ref={ride} className="fader-ride" />
            <div className="fader-gain" style={{ left: `${(gain / MAX_GAIN) * 100}%` }} />
            <input
              type="range"
              min={0}
              max={MAX_GAIN}
              step={0.01}
              value={gain}
              aria-label={`${name} volume`}
              onPointerDown={() => (dragging.current = true)}
              onPointerUp={() => {
                dragging.current = false;
                mix({ gain }, true);
              }}
              onChange={(e) => {
                const v = Number(e.target.value);
                setGain(v);
                mix({ gain: v });
              }}
              onDoubleClick={() => {
                setGain(0.8);
                mix({ gain: 0.8 }, true);
              }}
            />
          </div>

          <button
            type="button"
            className="toggle"
            style={{ "--on": "#ff8a9c" } as CSSProperties}
            aria-pressed={track.muted}
            aria-label={`Mute ${name}`}
            title={number < 10 ? `Mute (hold M, press ${number})` : "Mute"}
            onClick={() => mix({ muted: !track.muted }, true)}
          >
            M
          </button>
          <button
            type="button"
            className="toggle"
            style={{ "--on": "#ffd45e" } as CSSProperties}
            aria-pressed={track.solo}
            aria-label={`Solo ${name}`}
            title={number < 10 ? `Solo (hold S, press ${number})` : "Solo"}
            onClick={() => mix({ solo: !track.solo }, true)}
          >
            S
          </button>
          <button
            type="button"
            className={`toggle ${open ? "border-white/20 bg-white/10 text-hi" : "border-transparent bg-transparent"}`}
            aria-expanded={open}
            aria-label={`${name}: sound, line and effects`}
            title={isVoice ? "Voice and effects" : "Sound, line and effects"}
            onClick={() => onToggle(track.id)}
          >
            <MoreIcon size={16} />
          </button>
        </div>

        <div className="flex items-center gap-2 pb-1.5 pl-[24px] pr-2">
          <ClipLane notes={track.notes} bars={track.length_bars} color={color} audio={isLoop} drums={drums} label={laneLabel} />
          <span className="tnum w-[38px] shrink-0 text-right text-[10.5px] text-low">{barsText}</span>
        </div>
      </div>

      {open && <Inspector track={track} color={color} midiAvailable={midiAvailable} tab={tab} onTab={setTab} />}
    </li>
  );
}

export const TrackStrip = memo(TrackStripInner);
