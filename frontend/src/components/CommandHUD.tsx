import { Fragment, memo, useEffect, useRef, useState, type ReactNode } from "react";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { clock } from "../lib/theme";
import type { AiAction, ToolCall } from "../types";
import { HistoryList } from "./HistoryList";
import { KeysIcon, MicIcon, RedoIcon, SendIcon, UndoIcon } from "./icons";

// ------------------------------------------------------------------ JSON, compact and tinted

const P = ({ children }: { children: ReactNode }) => <span className="j-punc">{children}</span>;

function num(n: number): string {
  return Number.isInteger(n) ? String(n) : String(Math.round(n * 1000) / 1000);
}

function plural(key: string | undefined, n: number): string {
  const word = key && /s$/.test(key) ? key : "items";
  return `${n} ${n === 1 && word.endsWith("s") ? word.slice(0, -1) : word}`;
}

function Value({ v, k, depth }: { v: unknown; k?: string; depth: number }): ReactNode {
  if (v === null || v === undefined) return <span className="j-bool">null</span>;
  if (typeof v === "string") return <span className="j-str">"{v.length > 64 ? `${v.slice(0, 61)}…` : v}"</span>;
  if (typeof v === "number") return <span className="j-num">{num(v)}</span>;
  if (typeof v === "boolean") return <span className="j-bool">{String(v)}</span>;
  if (Array.isArray(v)) {
    const simple = v.every((x) => typeof x !== "object" || x === null);
    if ((simple && v.length > 8) || (!simple && (v.length > 4 || depth > 0))) {
      return (
        <>
          <P>[</P>
          <span className="j-punc italic">{plural(k, v.length)}</span>
          <P>]</P>
        </>
      );
    }
    return (
      <>
        <P>[</P>
        {v.map((x, i) => (
          <span key={i}>
            {i > 0 && <P>, </P>}
            <Value v={x} depth={depth + 1} />
          </span>
        ))}
        <P>]</P>
      </>
    );
  }
  if (typeof v === "object") {
    const entries = Object.entries(v as Record<string, unknown>);
    if (depth > 1) return <P>{"{…}"}</P>;
    return (
      <>
        <P>{"{"}</P>
        {entries.map(([key, val], i) => (
          <span key={key}>
            {i > 0 && <P>, </P>}
            <span className="j-key">{key}</span>
            <P>: </P>
            <Value v={val} k={key} depth={depth + 1} />
          </span>
        ))}
        <P>{"}"}</P>
      </>
    );
  }
  return <span>{String(v)}</span>;
}

function Call({ call }: { call: ToolCall }) {
  const entries = Object.entries(call.args ?? {});
  return (
    <div className="mono text-[11px] leading-[1.6]">
      <div className="selectable break-words">
        <span className={call.ok ? "text-glow" : "text-err"}>{call.name}</span>
        <P>(</P>
        {entries.map(([key, val], i) => (
          <span key={key}>
            {i > 0 && <P>, </P>}
            <span className="j-key">{key}</span>
            <P>: </P>
            <Value v={val} k={key} depth={0} />
          </span>
        ))}
        <P>)</P>
      </div>
      {call.result && (
        <div className={`selectable break-words pl-3 ${call.ok ? "text-low" : "text-err"}`}>
          {call.ok ? "" : "failed: "}
          {call.result}
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ one command

const STATUS_TEXT: Record<string, string> = {
  listening: "Listening",
  thinking: "Helium is thinking",
  acting: "Changing the loop",
};

const Entry = memo(function Entry({ a, fresh }: { a: AiAction; fresh: boolean }) {
  const live = a.status === "listening" || a.status === "thinking" || a.status === "acting";
  const Icon = a.source === "voice" ? MicIcon : KeysIcon;
  const said = a.transcript.trim();
  const fallback = a.source === "voice" ? (a.status === "listening" ? "" : "Voice command") : "";
  return (
    <li className={`relative pl-7 ${fresh ? "rise-in" : ""} ${a.old ? "opacity-55" : ""}`}>
      {a.t ? (
        <time className="tnum float-right ml-2 pt-[2px] text-[11px] leading-snug text-low" dateTime={new Date(a.t * 1000).toISOString()}>
          {clock(a.t)}
        </time>
      ) : null}
      {a.source !== "ui" && (
        <Icon size={15} className={`absolute left-0 top-[3px] ${live ? "text-glow" : "text-low"}`} />
      )}
      {a.source === "ui" && <span className="absolute left-[5px] top-[9px] h-1.5 w-1.5 rounded-full bg-white/25" aria-hidden="true" />}

      {(said || fallback) && (
        <p className="selectable m-0 text-[14px] leading-snug text-hi">
          {said ? (a.source === "ui" ? said : `“${said}”`) : <span className="text-mid">{fallback}</span>}
        </p>
      )}

      {a.tool_calls.length > 0 && (
        <div className={`space-y-1.5 ${said || fallback ? "mt-1.5" : ""}`}>
          {a.tool_calls.map((c, i) => (
            <Call key={i} call={c} />
          ))}
        </div>
      )}

      {live && (
        <p className="m-0 mt-1.5 flex items-center gap-2 text-[12.5px] text-glow" role="status">
          <span className="dots" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
          {STATUS_TEXT[a.status]}
        </p>
      )}

      {a.status === "error" && (
        <p className="selectable m-0 mt-1.5 text-[12.5px] leading-snug text-err">{a.error || "That command failed."}</p>
      )}

      {a.reply && (
        <p className="selectable m-0 mt-1.5 text-[13px] leading-snug text-mid">
          {a.reply}
          {a.latency_ms != null && a.status === "done" && (
            <span className="tnum ml-2 whitespace-nowrap text-[11.5px] text-low">{(a.latency_ms / 1000).toFixed(1)} s</span>
          )}
        </p>
      )}
    </li>
  );
});

// ------------------------------------------------------------------ feed

function Divider({ children }: { children: string }) {
  return (
    <li className="flex items-center gap-3 text-[11px] text-low" role="separator">
      <span className="h-px flex-1 bg-white/10" />
      {children}
      <span className="h-px flex-1 bg-white/10" />
    </li>
  );
}

/** Live console of what was asked and which studio tools Helium called. Newest at the bottom. */
function Commands({ fill }: { fill: boolean }) {
  const actions = useStore((s) => s.actions);
  const scroller = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLOListElement>(null);
  const mounted = useRef(false);
  const pinned = useRef(true);

  // Stay glued to the newest line (unless the user scrolled up), and only fade the top
  // edge when there is something above it.
  const settle = () => {
    const el = scroller.current;
    if (!el) return;
    if (pinned.current) el.scrollTop = el.scrollHeight;
    el.dataset.fade = el.scrollTop > 2 ? "1" : "0";
  };

  useEffect(() => {
    settle();
    mounted.current = true;
  }, [actions]);

  useEffect(() => {
    if (!list.current) return;
    const ro = new ResizeObserver(settle);
    ro.observe(list.current);
    return () => ro.disconnect();
  }, [actions.length === 0]);

  if (actions.length === 0) {
    return (
      <p className={`m-0 p-4 text-[13px] leading-snug text-low ${fill ? "flex-1" : ""}`}>
        Nothing asked yet. Every command lands here with the studio tools Helium called for it.
      </p>
    );
  }
  return (
    <div
      ref={scroller}
      className={`thin-scroll feed-fade min-h-0 overflow-y-auto p-4 ${fill ? "flex-1" : ""}`}
      onScroll={(e) => {
        const el = e.currentTarget;
        pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
        el.dataset.fade = el.scrollTop > 2 ? "1" : "0";
      }}
    >
      <ol ref={list} className="m-0 list-none space-y-5 p-0" aria-live="polite">
        {actions.map((a, i) => (
          <Fragment key={a.id}>
            {a.old && i === 0 && <Divider>earlier</Divider>}
            {!a.old && i > 0 && actions[i - 1].old && <Divider>this session</Divider>}
            <Entry a={a} fresh={mounted.current && i === actions.length - 1} />
          </Fragment>
        ))}
      </ol>
    </div>
  );
}

type FeedTab = "commands" | "history";

/**
 * The right-hand panel: what was asked (commands) and what it did to the loop (history).
 * The tabs sit on its bottom edge, the edge that never moves, so switching never jumps.
 */
export function CommandFeed({ sheet = false }: { sheet?: boolean }) {
  const [tab, setTab] = useState<FeedTab>("commands");
  const steps = useStore((s) => s.history.length);
  const index = useStore((s) => s.historyIndex);
  const canUndo = useStore((s) => s.canUndo);
  const canRedo = useStore((s) => s.canRedo);

  return (
    <section
      aria-label="Commands and history"
      className={`pointer-events-auto flex min-h-0 flex-col overflow-hidden rounded-[var(--radius-panel)] ${
        sheet ? "glass-strong h-[min(64dvh,calc(100dvh-350px-var(--safe-t)-var(--safe-b)))] min-h-[240px] w-full" : "glass max-h-[min(62dvh,calc(100dvh-230px))] w-[380px]"
      }`}
    >
      {tab === "commands" ? <Commands fill={sheet} /> : <HistoryList fill={sheet} />}

      <footer className="flex h-[46px] shrink-0 items-center gap-2 border-t border-white/[0.07] pl-2 pr-1.5">
        <div className="seg w-[196px]" role="tablist" aria-label="Panel">
          <button type="button" role="tab" aria-selected={tab === "commands"} onClick={() => setTab("commands")}>
            Commands
          </button>
          <button type="button" role="tab" aria-selected={tab === "history"} onClick={() => setTab("history")}>
            History
          </button>
        </div>
        <span className="tnum min-w-0 flex-1 truncate text-right text-[11.5px] text-low">
          {steps > 0 ? (index === steps ? `${steps} ${steps === 1 ? "step" : "steps"}` : `step ${index} of ${steps}`) : ""}
        </span>
        <button type="button" className="icon-btn h-8 w-8" aria-label="Undo" title="Undo (Ctrl/Cmd+Z)" disabled={!canUndo} onClick={() => send({ type: "undo" })}>
          <UndoIcon size={16} />
        </button>
        <button type="button" className="icon-btn h-8 w-8" aria-label="Redo" title="Redo (Shift+Ctrl/Cmd+Z)" disabled={!canRedo} onClick={() => send({ type: "redo" })}>
          <RedoIcon size={16} />
        </button>
      </footer>
    </section>
  );
}

// ------------------------------------------------------------------ prompt

let promptInput: HTMLInputElement | null = null;

export function focusPrompt(): void {
  promptInput?.focus();
}

export function PromptBox() {
  const [text, setText] = useState("");
  const ready = useStore((s) => s.conn === "open");
  const submit = () => {
    const t = text.trim();
    if (!t || !ready) return;
    send({ type: "prompt", text: t });
    setText("");
  };
  return (
    <form
      className="glass pointer-events-auto flex h-12 w-full items-center gap-1 rounded-full pl-5 pr-1.5 focus-within:border-glow/50"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <input
        ref={(el) => {
          promptInput = el;
        }}
        className="h-full min-w-0 flex-1 border-none bg-transparent text-[14px] text-hi placeholder:text-low focus-visible:outline-none"
        placeholder="or type it: add a funky slap bass"
        aria-label="Type a command for Helium"
        autoComplete="off"
        spellCheck={false}
        enterKeyHint="send"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") e.currentTarget.blur();
        }}
      />
      <button
        type="submit"
        className="grid h-9 w-9 shrink-0 place-items-center rounded-full border-none bg-white/10 text-hi transition-colors hover:bg-glow/30 disabled:opacity-30"
        aria-label="Send command"
        disabled={!text.trim() || !ready}
      >
        <SendIcon size={17} />
      </button>
    </form>
  );
}
