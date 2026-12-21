// The small controls every inspector tab is built from. One row height, one label column,
// one value column, so a tab reads as a table instead of a pile of widgets.

import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { MinusIcon, PlusIcon } from "./icons";

/** label | control | value. Without `value` the control spans both right-hand columns. */
export function Row({ label, hint, value, children }: { label: string; hint?: string; value?: ReactNode; children: ReactNode }) {
  return (
    <div className="grid min-h-[30px] grid-cols-[92px_minmax(0,1fr)_50px] items-center gap-x-2.5">
      <span className="truncate text-[12px] text-mid" title={hint ?? label}>
        {label}
      </span>
      <div className={`flex min-w-0 items-center ${value === undefined ? "col-span-2" : ""}`}>{children}</div>
      {value !== undefined && <span className="tnum truncate text-right text-[11.5px] text-low">{value}</span>}
    </div>
  );
}

export function Section({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <div className="mt-3 first:mt-0">
      {title && <h4 className="m-0 mb-0.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-low">{title}</h4>}
      {children}
    </div>
  );
}

// ------------------------------------------------------------------ slider

export const pct = (v: number) => `${Math.round(v * 100)}%`;
export const signed = (v: number, unit = "") => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(Math.round(v * 10) / 10)}${unit}`;
export const hz = (v: number) => (v >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)} kHz` : `${Math.round(v)} Hz`);
export const secs = (v: number) => (v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(v < 3 ? 2 : 1)} s`);

interface SliderProps {
  label: string;
  hint?: string;
  /** the studio's value, in real units */
  value: number;
  min: number;
  max: number;
  step?: number;
  /** "log" spreads frequencies and times evenly for the ear */
  scale?: "lin" | "log";
  format?: (v: number) => string;
  /** `final` is true when the gesture ended (pointer released, key let go) */
  onSend: (v: number, final: boolean) => void;
  /** minimum ms between sends while dragging; 0 = only send when the hand pauses or lets go */
  interval?: number;
  /** double-click returns here */
  reset?: number;
  tint?: string;
  disabled?: boolean;
}

const RES = 1000;

/**
 * Slider that feels instant locally and trickles its value to the studio. While it is being
 * moved (and for a moment after) it ignores what the studio echoes back, so it never fights
 * the hand that is on it.
 */
export function ParamSlider({ label, hint, value, min, max, step, scale = "lin", format = pct, onSend, interval = 40, reset, tint, disabled }: SliderProps) {
  const [v, setV] = useState(value);
  const cur = useRef(value);
  const latest = useRef(value);
  latest.current = value;
  const send = useRef(onSend);
  send.current = onSend;
  const dragging = useRef(false);
  const dirty = useRef(false);
  const touched = useRef(-1e9);
  const lastSent = useRef(0);
  const trail = useRef(0);
  const settle = useRef(0);

  useEffect(() => {
    if (dragging.current || performance.now() - touched.current < 500) return;
    cur.current = value;
    setV(value);
  }, [value]);

  useEffect(
    () => () => {
      window.clearTimeout(trail.current);
      window.clearTimeout(settle.current);
      if (dirty.current) send.current(cur.current, true);
    },
    [],
  );

  const log = scale === "log" && min > 0;
  const toPos = (x: number) => {
    const c = Math.min(max, Math.max(min, x));
    return log ? Math.log(c / min) / Math.log(max / min) : (c - min) / (max - min || 1);
  };
  const fromPos = (p: number) => {
    const raw = log ? min * Math.pow(max / min, p) : min + p * (max - min);
    if (log) return Number(raw.toPrecision(3));
    const s = step ?? (max - min) / 200;
    return Number((Math.round(raw / s) * s).toFixed(6));
  };

  const nudge = (dir: 1 | -1) => {
    const raw = log ? cur.current * Math.pow(max / min, dir / 200) : cur.current + dir * (step ?? (max - min) / 200);
    return Number(Math.min(max, Math.max(min, raw)).toPrecision(6));
  };

  const push = (n: number, final: boolean) => {
    touched.current = performance.now();
    window.clearTimeout(settle.current);
    settle.current = window.setTimeout(() => {
      if (dragging.current) return;
      cur.current = latest.current;
      setV(latest.current);
    }, 800);
    window.clearTimeout(trail.current);
    const now = performance.now();
    if (final || (interval > 0 && now - lastSent.current >= interval)) {
      lastSent.current = now;
      dirty.current = !final;
      send.current(n, final);
      return;
    }
    trail.current = window.setTimeout(
      () => {
        lastSent.current = performance.now();
        send.current(n, false);
      },
      interval > 0 ? interval : 240,
    );
  };

  const move = (n: number) => {
    cur.current = n;
    dirty.current = true;
    setV(n);
    push(n, false);
  };
  const finish = () => {
    dragging.current = false;
    if (dirty.current) push(cur.current, true);
  };

  const pos = toPos(v);
  return (
    <Row label={label} hint={hint} value={format(v)}>
      <input
        type="range"
        className="slider"
        min={0}
        max={RES}
        step={1}
        value={Math.round(pos * RES)}
        disabled={disabled}
        aria-label={label}
        aria-valuetext={format(v)}
        title={hint}
        style={{ "--pct": `${pos * 100}%`, ...(tint ? { "--tint": tint } : null) } as CSSProperties}
        onPointerDown={() => {
          dragging.current = true;
          // the release can land outside the slider: listen for it on the window
          const up = () => {
            window.removeEventListener("pointerup", up);
            window.removeEventListener("pointercancel", up);
            finish();
          };
          window.addEventListener("pointerup", up);
          window.addEventListener("pointercancel", up);
        }}
        onKeyUp={finish}
        onBlur={finish}
        onChange={(e) => {
          const p = Number(e.target.value) / RES;
          let n = fromPos(p);
          if (n === cur.current) {
            if (dragging.current) return;
            // a key press must always move, even where one notch is finer than the rounding
            n = nudge(p > toPos(cur.current) ? 1 : -1);
          }
          move(n);
        }}
        onDoubleClick={() => {
          if (reset === undefined) return;
          cur.current = reset;
          dirty.current = true;
          setV(reset);
          push(reset, true);
        }}
      />
    </Row>
  );
}

// ------------------------------------------------------------------ select / stepper / switch

export interface Option {
  value: string;
  label: string;
}

export function Select({ label, value, options, onChange, className = "" }: { label: string; value: string; options: Option[]; onChange: (v: string) => void; className?: string }) {
  const known = options.some((o) => o.value === value);
  return (
    <select className={`field field-sm ${className}`} aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
      {!known && <option value={value}>{value}</option>}
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

/** Select for a beat length (a number); a value outside the list is shown as it is. */
export function BeatSelect({ label, value, options, onChange }: { label: string; value: number; options: [number, string][]; onChange: (v: number) => void }) {
  const hit = options.find(([n]) => Math.abs(n - value) < 1e-4);
  const opts: Option[] = options.map(([n, l]) => ({ value: String(n), label: l }));
  if (!hit) opts.unshift({ value: String(value), label: `${Math.round(value * 100) / 100} beats` });
  return <Select label={label} value={String(hit ? hit[0] : value)} options={opts} onChange={(s) => onChange(Number(s))} />;
}

export function Stepper({ label, value, min, max, format = String, onChange }: { label: string; value: number; min: number; max: number; format?: (v: number) => string; onChange: (v: number) => void }) {
  return (
    <div className="flex items-center gap-1.5" role="group" aria-label={label}>
      <button type="button" className="toggle" aria-label={`${label} down`} disabled={value <= min} onClick={() => onChange(Math.max(min, value - 1))}>
        <MinusIcon size={13} />
      </button>
      <span className="tnum min-w-[34px] text-center text-[12.5px] text-hi" aria-live="polite">
        {format(value)}
      </span>
      <button type="button" className="toggle" aria-label={`${label} up`} disabled={value >= max} onClick={() => onChange(Math.min(max, value + 1))}>
        <PlusIcon size={13} />
      </button>
    </div>
  );
}

export function Switch({ label, on, onChange, tint }: { label: string; on: boolean; onChange: (v: boolean) => void; tint?: string }) {
  return (
    <button
      type="button"
      role="switch"
      className="switch"
      aria-checked={on}
      aria-label={label}
      style={tint ? ({ "--tint": tint } as CSSProperties) : undefined}
      onClick={() => onChange(!on)}
    />
  );
}

/** Two to four exclusive choices, in the house segmented style. */
export function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="seg seg-sm w-full" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
