import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";

const EDGE = 10;

interface FloatingProps {
  /** the element it belongs to: it opens under it, or above when there is no room */
  anchor: HTMLElement;
  onClose: () => void;
  label: string;
  role?: "menu" | "dialog";
  width?: number;
  children: ReactNode;
}

/**
 * A small panel pinned to an element, portalled to <body> so blurred ancestors cannot clip it.
 * Closes on outside press and Escape, hands focus back to the anchor, and walks its
 * [role=menuitem] children with the arrow keys.
 */
export function Floating({ anchor, onClose, label, role = "menu", width, children }: FloatingProps) {
  const panel = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<CSSProperties>({ left: 0, top: 0, visibility: "hidden" });
  const close = useRef(onClose);
  close.current = onClose;

  useLayoutEffect(() => {
    const place = () => {
      const el = panel.current;
      if (!el) return;
      const a = anchor.getBoundingClientRect();
      const w = el.offsetWidth;
      const h = el.offsetHeight;
      const vw = window.innerWidth;
      const vh = window.innerHeight;
      const below = a.bottom + 6 + h <= vh - EDGE;
      const top = below ? a.bottom + 6 : Math.max(EDGE, a.top - 6 - h);
      const left = Math.min(Math.max(EDGE, a.left + a.width / 2 - w / 2), Math.max(EDGE, vw - w - EDGE));
      setPos({ left: Math.round(left), top: Math.round(top), maxHeight: vh - EDGE * 2 });
    };
    place();
    window.addEventListener("resize", place);
    return () => window.removeEventListener("resize", place);
  }, [anchor]);

  useEffect(() => {
    const el = panel.current;
    const first = el?.querySelector<HTMLElement>("[autofocus], input, [role='menuitem']:not(:disabled)");
    first?.focus({ preventScroll: true });
    const down = (e: PointerEvent) => {
      const t = e.target as Node;
      if (el?.contains(t) || anchor.contains(t)) return;
      close.current();
    };
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        e.preventDefault();
        close.current();
        anchor.focus({ preventScroll: true });
        return;
      }
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "Home" && e.key !== "End") return;
      const items = Array.from(el?.querySelectorAll<HTMLElement>("[role='menuitem']:not(:disabled)") ?? []);
      if (!items.length || (document.activeElement instanceof HTMLInputElement && e.key !== "ArrowDown")) return;
      e.preventDefault();
      const i = items.indexOf(document.activeElement as HTMLElement);
      const next = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1 : (i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[next]?.focus();
    };
    window.addEventListener("pointerdown", down, true);
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("pointerdown", down, true);
      window.removeEventListener("keydown", key, true);
    };
  }, [anchor]);

  return createPortal(
    <div
      ref={panel}
      role={role}
      aria-label={label}
      style={{ ...pos, width }}
      className="glass-solid pop-in thin-scroll fixed z-[60] overflow-y-auto rounded-[14px] p-1.5"
      onContextMenu={(e) => e.preventDefault()}
    >
      {children}
    </div>,
    document.body,
  );
}

export interface MenuEntry {
  label: string;
  /** right-aligned note: a length, a shortcut */
  note?: string;
  onSelect: () => void;
  disabled?: boolean;
  danger?: boolean;
}

export function MenuItems({ items, close }: { items: (MenuEntry | "divider")[]; close: () => void }) {
  return (
    <>
      {items.map((it, i) =>
        it === "divider" ? (
          <div key={i} className="mx-2 my-1 h-px bg-white/10" role="separator" />
        ) : (
          <button
            key={i}
            type="button"
            role="menuitem"
            className={`menu-item ${it.danger ? "!text-[#ffc2cb]" : ""}`}
            disabled={it.disabled}
            onClick={() => {
              close();
              it.onSelect();
            }}
          >
            <span>{it.label}</span>
            {it.note && <small>{it.note}</small>}
          </button>
        ),
      )}
    </>
  );
}

/** A button that opens a menu of actions. */
export function MenuButton({
  label,
  items,
  children,
  className = "icon-btn h-7 w-7",
  title,
}: {
  label: string;
  items: (MenuEntry | "divider")[];
  children: ReactNode;
  className?: string;
  title?: string;
}) {
  const btn = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  return (
    <>
      <button ref={btn} type="button" className={className} aria-label={label} title={title ?? label} aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        {children}
      </button>
      {open && btn.current && (
        <Floating anchor={btn.current} label={label} onClose={() => setOpen(false)}>
          <MenuItems
            items={items}
            close={() => {
              setOpen(false);
              btn.current?.focus({ preventScroll: true });
            }}
          />
        </Floating>
      )}
    </>
  );
}
