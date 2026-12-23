import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { startMic, stopMic } from "../lib/mic";
import { useStore } from "../lib/store";
import { send } from "../lib/studio";
import type { DeviceInfo, MicSourceSetting, SettingKey } from "../types";
import { KeyForm, KeyLinks } from "./ApiKey";
import { SettingsIcon } from "./icons";
import { MidiPanel } from "./MidiPanel";
import { Popover } from "./Popover";

function Row({ label, hint, children }: { label: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <div className="py-2.5">
      <div className="mb-1.5 flex items-baseline justify-between gap-3">
        <span className="text-[13px] font-medium text-hi">{label}</span>
        {hint && <span className="text-right text-[12px] text-low">{hint}</span>}
      </div>
      {children}
    </div>
  );
}

/** Slider that feels instant locally and trickles the value to the backend. */
function LiveSlider({
  value,
  min,
  max,
  step,
  label,
  onSend,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  label: string;
  onSend: (v: number) => void;
}) {
  const [v, setV] = useState(value);
  const dragging = useRef(false);
  const timer = useRef(0);
  useEffect(() => {
    if (!dragging.current) setV(value);
  }, [value]);
  const pct = `${((v - min) / (max - min)) * 100}%`;
  return (
    <input
      type="range"
      className="slider"
      aria-label={label}
      min={min}
      max={max}
      step={step}
      value={v}
      style={{ "--pct": pct } as CSSProperties}
      onPointerDown={() => (dragging.current = true)}
      onPointerUp={() => (dragging.current = false)}
      onChange={(e) => {
        const n = Number(e.target.value);
        setV(n);
        window.clearTimeout(timer.current);
        timer.current = window.setTimeout(() => onSend(n), 60);
      }}
    />
  );
}

function DeviceSelect({ k, label, devices, current }: { k: SettingKey; label: string; devices: DeviceInfo[]; current: string | null }) {
  const match = devices.find((d) => d.name === current || String(d.id) === current);
  return (
    <select
      className="field"
      aria-label={label}
      value={match ? String(match.id) : ""}
      onChange={(e) => send({ type: "setting", key: k, value: e.target.value === "" ? null : Number(e.target.value) })}
    >
      <option value="">System default</option>
      {devices.map((d) => (
        <option key={d.id} value={d.id}>
          {d.name}
        </option>
      ))}
    </select>
  );
}

const MIC_OPTIONS: { id: MicSourceSetting; label: string }[] = [
  { id: "auto", label: "Auto" },
  { id: "studio", label: "Studio" },
  { id: "browser", label: "Browser" },
];

export function SettingsBody() {
  const config = useStore((s) => s.config);
  const devices = useStore((s) => s.devices);
  const mic = useStore((s) => s.mic);
  const version = useStore((s) => s.version);
  const busy = useStore((s) => s.countdown !== null);

  if (!config) return <p className="m-0 text-[13px] text-low">Waiting for the studio…</p>;

  const micLine =
    config.mic_source === "browser"
      ? mic === "on"
        ? "Using this browser's microphone."
        : mic === "denied"
          ? "The browser blocked the microphone."
          : "Uses this browser's microphone. It is off."
      : config.has_studio_mic
        ? `Using the studio microphone${config.input_device ? ` (${config.input_device})` : ""}.`
        : "The studio has no microphone. Switch to Browser.";

  return (
    <div>
      <h2 className="m-0 text-[15px] font-semibold text-hi">Settings</h2>

      <Row label="Master volume" hint={`${Math.round(config.master_gain * 100)}%`}>
        <LiveSlider label="Master volume" value={config.master_gain} min={0} max={1.2} step={0.01} onSend={(v) => send({ type: "setting", key: "master_gain", value: v })} />
      </Row>

      <Row label="Recording latency" hint={`${Math.round(config.latency_ms)} ms`}>
        <LiveSlider label="Recording latency in milliseconds" value={config.latency_ms} min={0} max={400} step={1} onSend={(v) => send({ type: "setting", key: "latency_ms", value: v })} />
        <div className="mt-2 flex items-center gap-3">
          <button type="button" className="btn" disabled={busy} onClick={() => send({ type: "calibrate" })}>
            Calibrate
          </button>
          <span className="text-[12px] leading-snug text-low">
            {config.calibrated ? "Measured for these devices. " : "Not measured for these devices yet. "}
            It plays a click and listens. On headphones, clap along instead.
          </span>
        </div>
      </Row>

      <Row label="Microphone">
        <div className="seg" role="group" aria-label="Microphone source">
          {MIC_OPTIONS.map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={config.mic_source_setting === o.id}
              onClick={() => {
                send({ type: "setting", key: "mic_source", value: o.id });
                if (o.id === "studio") stopMic();
              }}
            >
              {o.label}
            </button>
          ))}
        </div>
        <div className="mt-2 flex items-center gap-3">
          <span className="flex-1 text-[12px] leading-snug text-low">{micLine}</span>
          {config.mic_source === "browser" && mic !== "on" && (
            <button type="button" className="btn btn-glow" disabled={mic === "starting"} onClick={() => void startMic(config.sample_rate)}>
              Turn on
            </button>
          )}
        </div>
      </Row>

      {config.mic_source === "studio" && devices.inputs.length > 0 && (
        <Row label="Studio input">
          <DeviceSelect k="input_device" label="Studio input device" devices={devices.inputs} current={config.input_device} />
        </Row>
      )}
      {devices.outputs.length > 0 && (
        <Row label="Output">
          <DeviceSelect k="output_device" label="Output device" devices={devices.outputs} current={config.output_device} />
        </Row>
      )}

      <Row label="MIDI" hint={config.midi_out ? "output is on" : "no output"}>
        <MidiPanel />
      </Row>

      <Row label="Model key" hint={config.key_source === "app" ? "kept on this computer" : config.key_source === "env" ? "set outside the app" : "none yet"}>
        <KeyForm label={config.has_api_key ? "Replace" : "Save"} />
        <p className="mb-0 mt-1.5 text-[12px] leading-snug text-low">
          {config.key_source === "app" ? (
            <button type="button" className="border-none bg-transparent p-0 text-[12px] text-mid underline underline-offset-2 hover:text-hi" onClick={() => send({ type: "api_key", key: "" })}>
              Remove the key from this computer
            </button>
          ) : (
            <>
              From <KeyLinks />. It is stored on this computer only.
            </>
          )}
        </p>
      </Row>

      <Row label="Helium" hint={config.model}>
        <div className="flex items-center gap-3">
          <button type="button" className="btn" onClick={() => send({ type: "ai", action: "reset" })}>
            Forget conversation
          </button>
          <span className="text-[12px] leading-snug text-low">
            {config.has_api_key ? "Starts the next command with a clean memory." : "Needs a model key first."}
          </span>
        </div>
      </Row>

      <p className="selectable mb-0 mt-2 border-t border-white/10 pt-3 text-[12px] leading-relaxed text-low">
        {config.sample_rate / 1000} kHz, {config.block_size}-sample blocks
        <br />
        SoundFont: {config.sf2 ?? "none"}
        <br />
        Your files: {config.data_dir}
        {version ? (
          <>
            <br />
            Studio {version}
          </>
        ) : null}
      </p>
    </div>
  );
}

export function SettingsPanel() {
  return (
    <Popover label="Settings" icon={<SettingsIcon />} width={348}>
      {() => <SettingsBody />}
    </Popover>
  );
}
