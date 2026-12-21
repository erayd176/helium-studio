import { useState } from "react";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { SessionIcon } from "./icons";
import { Popover } from "./Popover";

export function SessionBody({ close }: { close?: () => void }) {
  const sessions = useStore((s) => s.sessions);
  const hasTracks = useStore((s) => !!s.song && Object.keys(s.song.tracks).length > 0);
  const [name, setName] = useState("");
  const [confirm, setConfirm] = useState(false);

  const save = () => {
    const n = name.trim();
    if (!n) return;
    send({ type: "session", action: "save", name: n });
    setName("");
  };

  return (
    <div>
      <h2 className="m-0 text-[15px] font-semibold text-hi">Sessions</h2>
      <form
        className="mt-3 flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          save();
        }}
      >
        <input
          className="field"
          placeholder="Name this session"
          aria-label="Session name"
          value={name}
          maxLength={60}
          onChange={(e) => setName(e.target.value)}
        />
        <button type="submit" className="btn btn-glow" disabled={!name.trim()}>
          Save
        </button>
      </form>

      {sessions.length > 0 ? (
        <ul className="thin-scroll m-0 mt-3 max-h-[220px] list-none space-y-0.5 overflow-y-auto p-0">
          {sessions.map((s) => (
            <li key={s}>
              <button
                type="button"
                className="flex w-full items-center justify-between rounded-lg border-none bg-transparent px-2 py-1.5 text-left text-[13px] text-hi hover:bg-white/[0.07]"
                onClick={() => {
                  send({ type: "session", action: "load", name: s });
                  close?.();
                }}
              >
                <span className="truncate">{s}</span>
                <span className="text-[11.5px] text-low">Load</span>
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mb-0 mt-3 text-[12.5px] text-low">Saved sessions appear here.</p>
      )}

      <div className="mt-3 border-t border-white/10 pt-3">
        {confirm ? (
          <div className="flex items-center gap-2">
            <span className="flex-1 text-[12.5px] text-mid">Clear every track and start over?</span>
            <button type="button" className="btn" onClick={() => setConfirm(false)}>
              Keep
            </button>
            <button
              type="button"
              className="btn border-err/40 bg-err/15 text-[#ffd5db] hover:bg-err/25"
              onClick={() => {
                send({ type: "session", action: "new" });
                setConfirm(false);
                close?.();
              }}
            >
              Clear
            </button>
          </div>
        ) : (
          <button
            type="button"
            className="btn w-full"
            onClick={() => {
              if (hasTracks) setConfirm(true);
              else {
                send({ type: "session", action: "new" });
                close?.();
              }
            }}
          >
            New session
          </button>
        )}
      </div>
    </div>
  );
}

export function SessionMenu() {
  return (
    <Popover label="Sessions" icon={<SessionIcon />} width={316}>
      {(close) => <SessionBody close={close} />}
    </Popover>
  );
}
