import { memo, useEffect, useRef, useState } from "react";
import { livePos, useTelemetry } from "../lib/live";
import type { NoteEvent } from "../types";

interface Props {
  notes: NoteEvent[];
  bars: number;
  color: string;
  /** an audio loop has no notes to draw: it shows how far through the take it is */
  audio?: boolean;
  /** drum lanes get one row per drum instead of a pitch scale */
  drums?: boolean;
  label: string;
}

function draw(canvas: HTMLCanvasElement, w: number, h: number, { notes, bars, color, audio, drums }: Props): void {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(1, Math.round(w * dpr));
  const H = Math.max(1, Math.round(h * dpr));
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const g = canvas.getContext("2d");
  if (!g) return;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);

  const beats = Math.max(1, bars) * 4;
  // bar lines, and beat ticks once there is room for them
  const perBeat = w / beats;
  for (let b = 1; b < beats; b++) {
    const bar = b % 4 === 0;
    if (!bar && perBeat < 9) continue;
    g.fillStyle = bar ? "rgba(255,255,255,0.13)" : "rgba(255,255,255,0.05)";
    g.fillRect(Math.round(b * perBeat) - 0.5, bar ? 0 : h * 0.3, 1, bar ? h : h * 0.4);
  }
  if (audio || !notes.length) return;

  // vertical placement: drums by instrument, everything else by pitch within its own range
  let rowOf: (pitch: number) => number;
  let rows: number;
  if (drums) {
    const kit = [...new Set(notes.map((n) => n.pitch))].sort((a, b) => a - b);
    rows = kit.length;
    const at = new Map(kit.map((p, i) => [p, i]));
    rowOf = (p) => at.get(p) ?? 0;
  } else {
    let lo = Infinity;
    let hi = -Infinity;
    for (const n of notes) {
      if (n.pitch < lo) lo = n.pitch;
      if (n.pitch > hi) hi = n.pitch;
    }
    rows = hi - lo + 1;
    rowOf = (p) => p - lo;
  }
  const pad = 2.5;
  const nh = Math.min(4, Math.max(1.6, (h - pad * 2) / rows));
  const span = h - pad * 2 - nh;

  g.fillStyle = color;
  for (const n of notes) {
    const x = ((n.beat % beats) / beats) * w;
    const len = drums ? Math.min(n.duration, 0.2) : n.duration;
    const nw = Math.max(1.6, (len / beats) * w - 0.8);
    const y = rows <= 1 ? (h - nh) / 2 : pad + (1 - rowOf(n.pitch) / (rows - 1)) * span;
    g.globalAlpha = 0.42 + 0.58 * Math.min(1, Math.max(0, n.velocity / 127));
    g.fillRect(x, y, Math.min(nw, w - x), nh);
  }
  g.globalAlpha = 1;
}

/**
 * The track's clip at a glance: its notes as a tiny piano roll in the role colour, with the
 * playhead running through it. Shows what is actually looping, including its length.
 */
function ClipLaneInner(props: Props) {
  const { notes, bars, color, audio, drums, label } = props;
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const fill = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const width = useRef(0);
  const shown = useRef(false);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const measure = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      width.current = w;
      setSize((s) => (s.w === w && s.h === h ? s : { w, h }));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (canvas.current && size.w > 0) draw(canvas.current, size.w, size.h, props);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [notes, bars, color, audio, drums, size]);

  useTelemetry((l) => {
    const h = head.current;
    if (!h) return;
    if (!l.playing) {
      if (shown.current) {
        shown.current = false;
        h.style.opacity = "0";
        if (fill.current) fill.current.style.transform = "scaleX(0)";
      }
      return;
    }
    const beats = Math.max(1, bars) * 4;
    const at = (livePos(performance.now()) % beats) / beats;
    h.style.transform = `translateX(${(at * width.current).toFixed(1)}px)`;
    if (fill.current) fill.current.style.transform = `scaleX(${at.toFixed(4)})`;
    if (!shown.current) {
      shown.current = true;
      h.style.opacity = "1";
    }
  });

  return (
    <div ref={box} className="lane" role="img" aria-label={label} title={label}>
      {audio && <div ref={fill} className="lane-fill" />}
      <canvas ref={canvas} />
      <div ref={head} className="lane-head" />
    </div>
  );
}

export const ClipLane = memo(ClipLaneInner);
