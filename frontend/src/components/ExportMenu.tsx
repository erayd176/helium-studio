import { useEffect, useState } from "react";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { DownloadIcon, ExportIcon } from "./icons";
import { Popover } from "./Popover";
import { toggleRecording, useRecording } from "./RecordButton";

const FORMATS = [
  { id: "mix", label: "Mix", hint: "one stereo WAV" },
  { id: "stems", label: "Stems", hint: "a WAV per track" },
  { id: "midi", label: "MIDI", hint: "multi-track .mid" },
  { id: "all", label: "Everything", hint: "mix, stems and MIDI" },
] as const;

const KIND: Record<string, string> = { mix: "mix", stem: "stem", midi: "MIDI", session: "session", live: "live" };

export function ExportBody() {
  const files = useStore((s) => s.exports);
  const rev = useStore((s) => s.exportsRev);
  const hasTracks = useStore((s) => !!s.song && Object.keys(s.song.tracks).length > 0);
  const [busy, setBusy] = useState<string | null>(null);
  const rec = useRecording();

  useEffect(() => setBusy(null), [rev]);
  useEffect(() => {
    if (!busy) return;
    const t = window.setTimeout(() => setBusy(null), 60000);
    return () => window.clearTimeout(t);
  }, [busy]);

  return (
    <div>
      <h2 className="m-0 text-[15px] font-semibold text-hi">Export</h2>
      <p className="mb-3 mt-1 text-[12.5px] text-low">Bounces the loop offline, so it never interrupts playback.</p>
      <div className="grid grid-cols-2 gap-2">
        {FORMATS.map((f) => (
          <button
            key={f.id}
            type="button"
            className="btn h-auto flex-col items-start gap-0 py-2 text-left"
            disabled={!hasTracks || busy !== null}
            onClick={() => {
              setBusy(f.id);
              send({ type: "export", format: f.id });
            }}
          >
            <span>{busy === f.id ? "Bouncing…" : f.label}</span>
            <span className="text-[11.5px] font-normal text-low">{f.hint}</span>
          </button>
        ))}
      </div>
      <button type="button" className={`btn mt-2 h-auto w-full flex-col items-start gap-0 py-2 text-left ${rec ? "!border-err/50 !bg-err/15" : ""}`} aria-pressed={!!rec} onClick={toggleRecording}>
        <span>{rec === "waiting" ? "Ready, starts with the next bar" : rec ? `Recording ${rec}. Stop` : "Record live"}</span>
        <span className="text-[11.5px] font-normal text-low">everything you do from now on, as one WAV</span>
      </button>
      {!hasTracks && <p className="mb-0 mt-3 text-[12.5px] text-low">Nothing to export yet. Add a track first.</p>}
      {files.length > 0 && (
        <ul className="m-0 mt-3 list-none space-y-1 border-t border-white/10 p-0 pt-3">
          {files.map((f) => (
            <li key={f.url + f.name}>
              <a
                href={f.url}
                download={f.name}
                className="flex items-center gap-2 rounded-lg px-2 py-1.5 text-[13px] text-hi no-underline hover:bg-white/[0.07]"
              >
                <DownloadIcon size={15} className="shrink-0 text-glow" />
                <span className="selectable min-w-0 flex-1 truncate">{f.name}</span>
                <span className="text-[11.5px] text-low">{KIND[f.kind] ?? f.kind}</span>
              </a>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function ExportMenu() {
  const rev = useStore((s) => s.exportsRev);
  const [open, setOpen] = useState(false);
  const [seen, setSeen] = useState(0);
  // Fresh files arrived while the panel was closed: mark the button.
  useEffect(() => {
    if (open) setSeen(rev);
  }, [open, rev]);
  return (
    <Popover label="Export" icon={<ExportIcon />} width={316} open={open} onOpenChange={setOpen} badge={rev > seen}>
      {() => <ExportBody />}
    </Popover>
  );
}
