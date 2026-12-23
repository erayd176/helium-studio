import { useEffect, useState } from "react";
import { dismissToast, useStore } from "../lib/store";
import { KeyForm, KeyLinks } from "./ApiKey";
import { CloseIcon } from "./icons";

const TONE: Record<string, string> = {
  info: "bg-white/40",
  success: "bg-ok",
  warn: "bg-warn",
  error: "bg-err",
};

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  if (!toasts.length) return null;
  return (
    <div className="pointer-events-none absolute inset-x-3 top-[156px] z-40 flex flex-col items-center gap-2 lg:inset-x-auto lg:right-5 lg:top-[84px] lg:items-end" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className="glass-strong pop-in pointer-events-auto flex max-w-[380px] items-start gap-3 rounded-[14px] py-2.5 pl-3.5 pr-2">
          <i className={`mt-[7px] block h-1.5 w-1.5 shrink-0 rounded-full ${TONE[t.level]}`} aria-hidden="true" />
          <p className="selectable m-0 flex-1 text-[13px] leading-snug text-hi">{t.message}</p>
          <button type="button" className="icon-btn -my-0.5 h-7 w-7" aria-label="Dismiss" onClick={() => dismissToast(t.id)}>
            <CloseIcon size={14} />
          </button>
        </div>
      ))}
    </div>
  );
}

/** Standing problems that block the core loop. Each one says what to do about it. */
export function Banners() {
  const conn = useStore((s) => s.conn);
  const config = useStore((s) => s.config);
  // with an empty studio the start screen asks for the key itself
  const empty = useStore((s) => !!s.song && Object.keys(s.song.tracks).length === 0);
  const [slow, setSlow] = useState(false);

  // Don't flash "reconnecting" during the first half second of a normal page load.
  useEffect(() => {
    if (conn === "open") {
      setSlow(false);
      return;
    }
    const t = window.setTimeout(() => setSlow(true), 900);
    return () => window.clearTimeout(t);
  }, [conn]);

  const items: { tone: string; text: React.ReactNode }[] = [];
  if (conn !== "open" && slow) {
    items.push({
      tone: "bg-err lamp-blink",
      text: (
        <>
          Can't reach the studio. Start the backend and this page reconnects by itself.
        </>
      ),
    });
  } else if (config) {
    if (!config.audio_ok) {
      items.push({ tone: "bg-err", text: <>No audio output. Pick an output device in settings, or check that another app isn't holding it.</> });
    }
    if (!config.has_api_key && !empty) {
      items.push({
        tone: "bg-warn",
        text: (
          <>
            To talk to Helium, paste a key from <KeyLinks />. Without one you can still hum and beatbox, and starters, the mixer and plain commands such as “mute the bass” work.
            <span className="mt-2 block">
              <KeyForm />
            </span>
          </>
        ),
      });
    }
  }
  if (!items.length) return null;
  return (
    <div className="pointer-events-none absolute inset-x-3 top-[158px] z-20 flex flex-col items-center gap-2 lg:top-[150px]">
      {items.map((b, i) => (
        <div key={i} className="glass-strong pointer-events-auto flex max-w-[620px] lg:max-w-[460px] items-start gap-3 rounded-[14px] px-4 py-2.5" role="alert">
          <i className={`mt-[7px] block h-1.5 w-1.5 shrink-0 rounded-full ${b.tone}`} aria-hidden="true" />
          <div className="m-0 text-[13px] leading-snug text-mid">{b.text}</div>
        </div>
      ))}
    </div>
  );
}
