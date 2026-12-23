import { useEffect, useRef } from "react";
import { startTake } from "../lib/ptt";
import { setState, toast, useStore, type PendingTake } from "../lib/store";
import { send } from "../lib/studio";
import { Dialog } from "./Dialog";

const AGAIN: Record<PendingTake["kind"], string> = { hum: "Press H to hum", vocal: "Press V to sing", beatbox: "Press B to beatbox", sample: "Go ahead" };

/** Before the first take on a set of devices: measure how late the sound comes back. */
export function CalibrateAsk() {
  const take = useStore((s) => s.askCalibrate);
  const calibrated = useStore((s) => s.config?.calibrated);
  const browserMic = useStore((s) => s.config?.mic_source === "browser");
  const waiting = useRef<PendingTake | null>(null);

  useEffect(() => {
    if (!calibrated || !waiting.current) return;
    toast("success", `Takes will sit on the beat now. ${AGAIN[waiting.current.kind]}.`);
    waiting.current = null;
  }, [calibrated]);

  if (!take) return null;
  const close = () => setState({ askCalibrate: null });
  return (
    <Dialog label="Measure the recording delay" onClose={close}>
      <h2 className="m-0 text-[16px] font-semibold text-hi">Measure the delay first?</h2>
      <p className="mb-0 mt-2 text-[13.5px] leading-snug text-mid">
        What you sing reaches the studio a little late, and every {browserMic ? "browser and headset" : "sound card"} is late by a different amount. The studio
        plays a few clicks and listens for them. After that your takes sit on the beat.
      </p>
      <p className="mb-0 mt-2 text-[13.5px] leading-snug text-mid">On headphones the microphone cannot hear the clicks: clap along with them instead.</p>
      <div className="mt-4 flex flex-wrap gap-2">
        <button
          type="button"
          data-autofocus
          className="btn btn-glow"
          onClick={() => {
            waiting.current = take;
            close();
            send({ type: "calibrate" });
          }}
        >
          Measure it, 5 seconds
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => {
            waiting.current = null;
            close();
            send({ type: "setting", key: "calibrated", value: true });
            startTake(take);
          }}
        >
          Not now, just record
        </button>
      </div>
      <p className="mb-0 mt-3 text-[12px] text-low">You can do this any time in the settings.</p>
    </Dialog>
  );
}
