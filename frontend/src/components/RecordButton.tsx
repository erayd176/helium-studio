import { useLive } from "../lib/live";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import { RecIcon } from "./icons";

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s) % 60).padStart(2, "0")}`;

/** "" = off, "waiting" for the bar line, else the running time */
export const useRecording = () => useLive((l) => (!l.liveRec ? "" : l.liveRec.on ? clock(l.liveRec.seconds) : "waiting"));

export const toggleRecording = () => send({ type: "hotkey", action: "record" });

/** Records what the room hears, straight to a WAV. */
export function RecordButton() {
  const rec = useRecording();
  const open = useStore((s) => s.conn === "open");
  return (
    <button
      type="button"
      className={`flex h-8 shrink-0 items-center gap-1.5 rounded-full border px-1.5 transition-colors disabled:opacity-40 ${
        rec ? "border-err/50 bg-err/15 pr-2.5 text-[#ffc2cb]" : "border-transparent bg-transparent text-mid hover:bg-white/[0.07] hover:text-hi"
      }`}
      disabled={!open}
      aria-pressed={!!rec}
      aria-label={rec ? "Stop recording the performance" : "Record the performance"}
      title={rec ? "Stop recording (R)" : "Record what you play to a WAV, from the next bar (R)"}
      onClick={toggleRecording}
    >
      <RecIcon size={19} className={rec === "waiting" ? "lamp-blink" : ""} />
      {rec && <span className="tnum min-w-[30px] text-[12.5px] font-medium">{rec === "waiting" ? "ready" : rec}</span>}
    </button>
  );
}
