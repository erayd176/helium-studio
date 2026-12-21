import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";

interface Props {
  label: string;
  icon: ReactNode;
  children: (close: () => void) => ReactNode;
  width?: number;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  badge?: boolean;
}

const EDGE = 12;

/**
 * Icon button + glass panel anchored under it. The panel is portalled to <body> so that
 * blurred ancestors (which trap position: fixed) can never clip it; on phones it spans
 * the screen. Closes on outside press and Escape.
 */
export function Popover({ label, icon, children, width = 320, open: controlled, onOpenChange, badge }: Props) {
  const [inner, setInner] = useState(false);
  const open = controlled ?? inner;
  const setOpen = (v: boolean) => {
    setInner(v);
    onOpenChange?.(v);
  };
  const trigger = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<CSSProperties | null>(null);
  const id = useId();

  useLayoutEffect(() => {
    if (!open) {
      setPos(null);
      return;
    }
    const place = () => {
      const r = trigger.current?.getBoundingClientRect();
      if (!r) return;
      const top = Math.round(r.bottom + 10);
      const vw = window.innerWidth;
      const maxHeight = `calc(100dvh - ${top + EDGE}px)`;
      if (vw < 640) setPos({ top, left: EDGE, right: EDGE, maxHeight });
      else setPos({ top, right: Math.max(EDGE, Math.round(vw - r.right)), width: Math.min(width, vw - EDGE * 2), maxHeight });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [open, width]);

  useEffect(() => {
    if (!open) return;
    const down = (e: PointerEvent) => {
      const t = e.target as Node;
      if (trigger.current?.contains(t) || panel.current?.contains(t)) return;
      setOpen(false);
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        setOpen(false);
        trigger.current?.focus();
      }
    };
    window.addEventListener("pointerdown", down, true);
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("pointerdown", down, true);
      window.removeEventListener("keydown", key, true);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  return (
    <>
      <button
        ref={trigger}
        type="button"
        className="icon-btn relative"
        aria-label={label}
        title={label}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen(!open)}
      >
        {icon}
        {badge && <span className="absolute right-1.5 top-1.5 h-1.5 w-1.5 rounded-full bg-glow" />}
      </button>
      {open &&
        pos &&
        createPortal(
          <div
            ref={panel}
            id={id}
            role="dialog"
            aria-label={label}
            style={pos}
            className="glass-solid pop-in thin-scroll fixed z-50 overflow-y-auto rounded-[var(--radius-panel)] p-4"
          >
            {children(() => setOpen(false))}
          </div>,
          document.body,
        )}
    </>
  );
}
