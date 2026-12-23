import { useStore } from "../lib/store";
import { send, tool } from "../lib/studio";
import { humanize } from "../lib/theme";
import { Select, Switch } from "./controls";

const NUMBERS = [1, 2, 3, 4, 5, 6, 7, 8];
const ROWS: { label: string; target: string; what: string }[] = [
  { label: "Faders", target: "fader", what: "volume of track" },
  { label: "Mute", target: "mute", what: "mute of track" },
  { label: "Solo", target: "solo", what: "solo of track" },
  { label: "Scenes", target: "scene", what: "scene" },
];
const SINGLES: [string, string][] = [
  ["master", "Master"],
  ["play", "Play"],
  ["talk", "Talk"],
  ["record", "Record"],
  ["metronome", "Click"],
];

const say = (target: string): string => {
  const [name, n] = target.split(":");
  const row = ROWS.find((r) => r.target === name);
  return row ? `${row.what} ${n}` : (SINGLES.find(([t]) => t === name)?.[1].toLowerCase() ?? target);
};

/** "cc:0:7" → "control 7", "note:9:36" → "pad 36" */
const control = (key: string): string => {
  const [kind, ch, n] = key.split(":");
  return `${kind === "cc" ? "control" : kind === "note" ? "pad or key" : kind} ${n}, channel ${Number(ch) + 1}`;
};

/** Teach a controller: click a target, move a control. */
export function MidiPanel() {
  const midi = useStore((s) => s.midi);
  const lowDelay = useStore((s) => !!s.config?.low_delay);
  const taught = new Map(Object.entries(midi.map).map(([key, target]) => [target, key]));
  const learn = (target: string | null) => send({ type: "midi", action: "learn", target });

  const cell = (target: string, text: string, wide = false) => {
    const key = taught.get(target);
    const waiting = midi.learning === target;
    return (
      <button
        key={target}
        type="button"
        className={`toggle ${wide ? "!w-auto px-2" : "!w-full"} ${waiting ? "lamp-blink !border-glow !text-glow" : ""}`}
        aria-pressed={!!key}
        aria-label={`${say(target)}${key ? `, on ${control(key)}` : ", not taught"}`}
        title={key ? `${say(target)}: ${control(key)}. Click to teach it again` : `Teach ${say(target)}`}
        onClick={() => learn(waiting ? null : target)}
      >
        {text}
      </button>
    );
  };

  return (
    <div>
      <p className="m-0 text-[12px] leading-snug text-low">
        {midi.inputs.length ? midi.inputs.join(", ") : "Nothing is plugged in. Connect a controller or a keyboard and it shows up here."}
      </p>

      {(midi.inputs.length > 0 || taught.size > 0) && (
        <>
          <p className={`mb-1.5 mt-2.5 text-[12px] leading-snug ${midi.learning ? "text-glow" : "text-mid"}`} aria-live="polite">
            {midi.learning ? `Now move the control for ${say(midi.learning)}.` : "Click a target, then move a fader, knob or pad."}
            {midi.learning && taught.has(midi.learning) && (
              <button
                type="button"
                className="ml-2 border-none bg-transparent p-0 text-[12px] text-mid underline underline-offset-2 hover:text-hi"
                onClick={() => {
                  send({ type: "midi", action: "forget", target: midi.learning });
                  learn(null);
                }}
              >
                Forget it
              </button>
            )}
          </p>
          <div className="space-y-1">
            {ROWS.map((r) => (
              <div key={r.target} className="grid grid-cols-[52px_repeat(8,minmax(0,1fr))] items-center gap-1">
                <span className="text-[12px] text-mid">{r.label}</span>
                {NUMBERS.map((n) => cell(`${r.target}:${n}`, String(n)))}
              </div>
            ))}
            <div className="flex flex-wrap items-center gap-1 pt-0.5">{SINGLES.map(([t, label]) => cell(t, label, true))}</div>
          </div>
        </>
      )}

      <div className="mt-3 flex items-center gap-3">
        <Switch label="Low delay" on={lowDelay} onChange={(on) => send({ type: "setting", key: "low_delay", value: on })} />
        <span className="text-[12px] leading-snug text-low">
          <span className="text-mid">Low delay</span> for playing on a keyboard. Turn it off if you hear dropouts.
        </span>
      </div>
    </div>
  );
}

/** Under the tracks while a keyboard is plugged in: what it plays, and keeping what was played. */
export function KeyboardRow() {
  const plugged = useStore((s) => s.midi.inputs.length > 0);
  const armed = useStore((s) => s.midi.armed);
  const song = useStore((s) => s.song);
  if (!plugged || !song) return null;
  const tracks = Object.values(song.tracks).filter((t) => t.patch.engine !== "audio_loop" && t.patch.engine !== "midi_out");
  if (!tracks.length) return null;
  const value = armed && tracks.some((t) => t.id === armed) ? armed : "";
  const keep = (mode: "add" | "replace") => tool("keep_played", { mode, ...(value ? { track_id: value } : {}) });
  return (
    <div className="flex shrink-0 items-center gap-1.5 border-t border-white/[0.07] px-3 py-2">
      <span className="text-[12px] text-mid">Keyboard</span>
      <Select
        label="Track the keyboard plays"
        className="min-w-0 flex-1"
        value={value}
        options={[...(value ? [] : [{ value: "", label: "newest part" }]), ...tracks.map((t) => ({ value: t.id, label: humanize(t.id) }))]}
        onChange={(id) => id && send({ type: "midi", action: "arm", target: id })}
      />
      <button type="button" className="btn btn-sm" title="Add what you just played to the line" onClick={() => keep("add")}>
        Keep
      </button>
      <button type="button" className="btn btn-sm" title="What you just played becomes the whole line" onClick={() => keep("replace")}>
        Replace
      </button>
    </div>
  );
}
