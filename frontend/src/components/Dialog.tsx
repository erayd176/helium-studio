import { useEffect, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";

/** A question or a sheet in the middle of the screen. Escape and a press outside close it. */
export function Dialog({ label, onClose, width = 420, children }: { label: string; onClose: () => void; width?: number; children: ReactNode }) {
  const panel = useRef<HTMLDivElement>(null);
  const close = useRef(onClose);
  close.current = onClose;

  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    const first = panel.current?.querySelector<HTMLElement>("[data-autofocus], button, input");
    first?.focus({ preventScroll: true });
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      e.preventDefault();
      close.current();
    };
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("keydown", key, true);
      before?.focus?.({ preventScroll: true });
    };
  }, []);

  return createPortal(
    <div
      className="fixed inset-0 z-[70] grid place-items-center bg-[rgba(7,6,13,0.55)] p-4"
      onPointerDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={panel}
        role="dialog"
        aria-modal="true"
        aria-label={label}
        className="glass-solid pop-in thin-scroll max-h-full w-full overflow-y-auto rounded-[var(--radius-panel)] p-5"
        style={{ maxWidth: width }}
      >
        {children}
      </div>
    </div>,
    document.body,
  );
}
