import { useStore } from "../lib/store";
import { send } from "../lib/studio";

const EXAMPLES = [
  "D minor, 122 BPM disco pad",
  "add a funky slap bass and disco drums",
  "make the pad a Hammond with a Leslie",
  "record a 4-bar vocal loop with harmonies",
];

/** Shown while the song has no tracks: one line of direction, then ways to start. */
export function EmptyState() {
  const starters = useStore((s) => s.catalog?.starters);
  const hasKey = useStore((s) => s.config?.has_api_key ?? true);
  const list = starters ?? [];

  return (
    <div className="relative mx-auto w-full max-w-[720px] px-2 text-center">
      {/* soft scrim so the words stay readable over the rings without boxing them in */}
      <div
        className="pointer-events-none absolute -inset-x-6 -inset-y-6 rounded-[90px]"
        style={{ background: "rgba(7,6,13,0.8)", filter: "blur(34px)" }}
        aria-hidden="true"
      />
      <div className="pointer-events-auto relative">
        <h2 className="display m-0 text-balance text-[clamp(22px,3.4vw,36px)] font-light leading-[1.15] text-hi">
          Say what you hear in your head.
        </h2>
        <p className="mx-auto mb-0 mt-3 max-w-[46ch] text-[14.5px] leading-snug text-mid">
          Hold space, describe a groove, let go. It starts playing on the next bar.
          {list.length > 0 ? " Or begin from a starter." : ""}
        </p>

        {list.length > 0 && (
          <div className="mt-5 flex flex-wrap justify-center gap-2">
            {list.map((s) => (
              <button
                key={s.id}
                type="button"
                className="glass-strong group flex h-11 items-baseline gap-2 rounded-full px-4 transition-colors hover:border-glow/70"
                onClick={() => send({ type: "starter", id: s.id })}
              >
                <span className="text-[14px] font-medium text-hi">{s.label}</span>
                <span className="text-[12px] text-low group-hover:text-mid">{s.hint}</span>
              </button>
            ))}
          </div>
        )}

        {hasKey && (
          <ul className="mx-auto mb-0 mt-5 hidden max-w-[620px] list-none grid-cols-2 gap-x-6 gap-y-1.5 p-0 sm:grid">
            {EXAMPLES.map((ex, i) => (
              <li key={ex} className={i % 2 ? "text-left" : "text-right"}>
                <button
                  type="button"
                  className="border-none bg-transparent p-0 text-[13px] leading-snug text-low transition-colors hover:text-glow"
                  title="Send this as a command"
                  onClick={() => send({ type: "prompt", text: ex })}
                >
                  “{ex}”
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
