import { useEffect, useState } from "react";
import { setState, useStore } from "../lib/store";
import { send } from "../lib/studio";

/** Paste a model key: the studio checks it with its service and keeps it on this computer. */
export function KeyForm({ label = "Save" }: { label?: string }) {
  const result = useStore((s) => s.keyResult);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!result) return;
    setBusy(false);
    if (result.ok) setKey("");
  }, [result]);
  useEffect(() => () => setState({ keyResult: null }), []);
  useEffect(() => {
    if (!busy) return;
    const t = window.setTimeout(() => setBusy(false), 20000);
    return () => window.clearTimeout(t);
  }, [busy]);

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!key.trim() || busy) return;
        setBusy(true);
        setState({ keyResult: null });
        send({ type: "api_key", key: key.trim() });
      }}
    >
      <div className="flex gap-2">
        <input
          className="field"
          type="password"
          autoComplete="off"
          spellCheck={false}
          placeholder="sk-or-… or AIza…"
          aria-label="OpenRouter or Google AI Studio key"
          value={key}
          onChange={(e) => setKey(e.target.value)}
        />
        <button type="submit" className="btn btn-glow" disabled={!key.trim() || busy}>
          {busy ? "Checking…" : label}
        </button>
      </div>
      {result && !result.ok && (
        <p className="mb-0 mt-1.5 text-[12px] leading-snug text-err" role="alert">
          {result.message}
        </p>
      )}
    </form>
  );
}

export function KeyLinks() {
  return (
    <>
      <a className="text-glow underline underline-offset-2" href="https://openrouter.ai/keys" target="_blank" rel="noreferrer">
        OpenRouter
      </a>{" "}
      or{" "}
      <a className="text-glow underline underline-offset-2" href="https://aistudio.google.com/apikey" target="_blank" rel="noreferrer">
        Google AI Studio
      </a>
    </>
  );
}
