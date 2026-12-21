import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { useMediaQuery } from "../hooks/useMediaQuery";
import { engineName, findSound, soundArgs, toggleFavourite, useFavourites } from "../lib/sounds";
import { setState, useStore, type BrowserTarget } from "../lib/store";
import { previewIfStopped, tool } from "../lib/studio";
import { humanize, roleColor } from "../lib/theme";
import type { Catalog, SoundEntry } from "../types";
import { CloseIcon, DiceIcon, SearchIcon, StarIcon } from "./icons";

const ALL = "\u0000all";
const FAV = "\u0000fav";
const MAX_ROWS = 300;

const close = () => setState({ browser: null });

/** Lower-cased text each sound is searched by, built once per catalog. */
const haystacks = new WeakMap<Catalog, Map<string, string>>();
function haystack(c: Catalog): Map<string, string> {
  let m = haystacks.get(c);
  if (!m) {
    m = new Map();
    for (const s of c.sounds ?? []) m.set(s.id, `${s.name} ${(s.tags ?? []).join(" ")} ${s.cat} ${engineName(c, s.engine)} ${s.role}`.toLowerCase());
    haystacks.set(c, m);
  }
  return m;
}

function Panel({ target, catalog }: { target: BrowserTarget; catalog: Catalog }) {
  const wide = useMediaQuery("(min-width: 1280px)");
  const touch = useMediaQuery("(pointer: coarse)");
  const swapId = target.mode === "swap" ? target.trackId : null;
  const track = useStore((s) => (swapId && s.song ? s.song.tracks[swapId] : undefined));
  const favs = useFavourites();
  const current = track ? findSound(catalog, track.patch) : undefined;

  const [q, setQ] = useState("");
  const [cat, setCat] = useState<string>(() => current?.cat ?? ALL);
  const [active, setActive] = useState(-1);
  // the row the user chose last: lights up before the studio confirms it
  const [chosen, setChosen] = useState<string | null>(null);
  const original = useRef(current?.name ?? null);
  const panel = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const nav = useRef<HTMLElement>(null);
  const applyTimer = useRef(0);
  const pickedAt = useRef(-1e9);
  const [place, setPlace] = useState<CSSProperties | null>(null);

  const sounds = catalog.sounds ?? [];
  const terms = q.toLowerCase().split(/\s+/).filter(Boolean);

  // what matches the search, before the category narrows it: the counts come from this
  const matching = useMemo(() => {
    if (!terms.length) return sounds;
    const hay = haystack(catalog);
    return sounds.filter((s) => {
      const h = hay.get(s.id) ?? "";
      return terms.every((t) => h.includes(t));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [catalog, q]);

  const counts = useMemo(() => {
    const m = new Map<string, number>();
    let fav = 0;
    for (const s of matching) {
      m.set(s.cat, (m.get(s.cat) ?? 0) + 1);
      if (favs.has(s.id)) fav++;
    }
    return { by: m, fav };
  }, [matching, favs]);

  const results = useMemo(
    () => (cat === ALL ? matching : cat === FAV ? matching.filter((s) => favs.has(s.id)) : matching.filter((s) => s.cat === cat)),
    [matching, cat, favs],
  );
  const rows = results.length > MAX_ROWS ? results.slice(0, MAX_ROWS) : results;

  const cats = useMemo(() => {
    const known = catalog.categories ?? [];
    const extra = [...new Set(sounds.map((s) => s.cat))].filter((c) => !known.includes(c));
    return [...known, ...extra];
  }, [catalog, sounds]);

  const currentId = chosen ?? current?.id ?? null;

  // ---------------------------------------------------------------- acting on a sound

  const use = (s: SoundEntry) => {
    if (target.mode === "add") {
      tool("generate_groove_track", { new: true, role: s.role, ...soundArgs(s) });
      close();
      return;
    }
    setChosen(s.id);
    pickedAt.current = performance.now();
    // Holding an arrow key walks the list faster than sounds can load: only the one you
    // stop on is sent. The whole audition is one undo step.
    window.clearTimeout(applyTimer.current);
    applyTimer.current = window.setTimeout(() => {
      tool("change_instrument_patch", { track_id: target.trackId, ...soundArgs(s) }, { now: true, quiet: true, coalesce: `browse:${target.trackId}` });
      previewIfStopped(target.trackId);
    }, 70);
  };

  const step = (dir: 1 | -1) => {
    if (!rows.length) return;
    const from = active >= 0 && active < rows.length ? active : rows.findIndex((s) => s.id === currentId);
    const next = from < 0 ? (dir > 0 ? 0 : rows.length - 1) : Math.min(rows.length - 1, Math.max(0, from + dir));
    setActive(next);
    if (target.mode === "swap" && rows[next].id !== currentId) use(rows[next]);
  };

  const surprise = () => {
    if (!results.length) return;
    const pool = results.length > 1 ? results.filter((s) => s.id !== currentId) : results;
    const pick = pool[Math.floor(Math.random() * pool.length)];
    const i = rows.indexOf(pick);
    setActive(i);
    use(pick);
  };

  // ---------------------------------------------------------------- lifecycle

  // focus goes to the search field, and back to where it came from on close
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    return () => {
      window.clearTimeout(applyTimer.current);
      if (before?.isConnected) before.focus({ preventScroll: true });
    };
  }, []);
  const placed = place !== null;
  useEffect(() => {
    if (placed) input.current?.focus({ preventScroll: true });
  }, [placed]);

  // the sound changed from somewhere else (undo, a spoken command): believe the studio again
  useEffect(() => {
    if (performance.now() - pickedAt.current > 500) setChosen(null);
  }, [current?.id]);

  // the track was removed while we were browsing for it
  useEffect(() => {
    if (swapId && !track) close();
  }, [swapId, track]);

  // a search looks everywhere: if the open category has no match but another one does, widen
  useEffect(() => {
    if (terms.length && cat !== ALL && results.length === 0 && matching.length > 0) setCat(ALL);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q]);

  // on a phone the categories are one scrolling row: keep the chosen one in sight
  useEffect(() => {
    nav.current?.querySelector<HTMLElement>("[aria-pressed='true']")?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [cat, placed]);

  // a new search or category starts from the top (or from the sound that is playing)
  useEffect(() => {
    setActive(rows.findIndex((s) => s.id === currentId));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q, cat]);

  useEffect(() => {
    const el = list.current?.querySelector<HTMLElement>(`[data-idx="${active}"]`);
    el?.scrollIntoView({ block: "nearest" });
  }, [active]);

  // open with the playing sound in view
  useLayoutEffect(() => {
    list.current?.querySelector<HTMLElement>("[aria-current='true']")?.scrollIntoView({ block: "center" });
  }, [placed]);

  // wide screens: a panel beside the tracks, clear of the command feed; otherwise a modal
  useLayoutEffect(() => {
    if (!wide) {
      setPlace({});
      return;
    }
    const fit = () => {
      const mixer = document.querySelector<HTMLElement>("[data-keep-browser]")?.getBoundingClientRect();
      const left = Math.round((mixer?.right ?? 20) + 12);
      const vw = window.innerWidth;
      const width = Math.max(440, Math.min(620, vw - left - 412));
      setPlace({ left, top: 142, width, height: `min(640px, calc(100dvh - 162px))` });
    };
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [wide]);

  useEffect(() => {
    if (!wide) return;
    const down = (e: PointerEvent) => {
      const t = e.target as Element;
      if (panel.current?.contains(t) || t.closest?.("[data-keep-browser], [role='menu']")) return;
      close();
    };
    window.addEventListener("pointerdown", down, true);
    return () => window.removeEventListener("pointerdown", down, true);
  }, [wide]);

  const onKey = (e: ReactKeyboardEvent) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      step(e.key === "ArrowDown" ? 1 : -1);
    } else if (e.key === "Enter") {
      if ((e.target as HTMLElement).closest("button")) return;
      e.preventDefault();
      const hit = rows[active] ?? (target.mode === "add" && rows.length === 1 ? rows[0] : undefined);
      if (target.mode === "add") {
        if (hit) use(hit);
      } else close();
    } else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      if (q) setQ("");
      else close();
    }
  };

  const title = target.mode === "add" ? "Add a sound" : `Sound for ${humanize(target.trackId)}`;
  const tint = track ? roleColor(track.role) : "var(--color-glow)";

  const catButton = (id: string, label: string, n: number) => (
    <button
      key={id}
      type="button"
      className="flex h-[30px] shrink-0 items-center justify-between gap-3 whitespace-nowrap rounded-[9px] border-none bg-transparent px-2.5 text-left text-[12.5px] text-mid transition-colors hover:bg-white/[0.06] hover:text-hi aria-pressed:bg-white/[0.11] aria-pressed:text-hi disabled:opacity-35"
      aria-pressed={cat === id}
      disabled={n === 0 && cat !== id}
      onClick={() => setCat(id)}
    >
      <span className="truncate">{label}</span>
      <span className="tnum text-[11px] text-low">{n}</span>
    </button>
  );

  const body = (
    <div
      ref={panel}
      role="dialog"
      aria-label={title}
      aria-modal={!wide}
      style={{ ...(wide ? place : null), "--tint": tint } as CSSProperties}
      className={`glass-solid pop-in flex flex-col overflow-hidden rounded-[var(--radius-panel)] ${
        wide ? "fixed z-40" : "relative h-full max-h-[720px] w-full max-w-[600px]"
      }`}
      onKeyDown={onKey}
    >
      <header className="flex shrink-0 items-center gap-2 px-3 pt-3">
        <h2 className="m-0 min-w-0 flex-1 truncate pl-1 text-[15px] font-semibold text-hi">{title}</h2>
        <button type="button" className="btn btn-sm" title="Pick one at random from this list" disabled={results.length === 0} onClick={surprise}>
          <DiceIcon size={14} /> Surprise me
        </button>
        <button type="button" className="icon-btn h-8 w-8" aria-label="Close the sound library" onClick={close}>
          <CloseIcon size={16} />
        </button>
      </header>

      <div className="relative shrink-0 px-3 pb-2.5 pt-2.5">
        <SearchIcon size={15} className="pointer-events-none absolute left-[23px] top-1/2 -translate-y-1/2 text-low" />
        <input
          ref={input}
          className="field pl-9"
          type="text"
          inputMode="search"
          placeholder="Search: warm, pluck, 808, choir, guitar…"
          aria-label="Search sounds"
          aria-controls="sound-list"
          aria-activedescendant={active >= 0 ? `sound-${active}` : undefined}
          autoComplete="off"
          spellCheck={false}
          value={q}
          onChange={(e) => setQ(e.target.value)}
        />
      </div>

      <div className="flex min-h-0 flex-1 flex-col border-t border-white/[0.07] sm:flex-row">
        <nav
          ref={nav}
          aria-label="Categories"
          className="thin-scroll flex shrink-0 gap-0.5 overflow-x-auto border-b border-white/[0.07] p-1.5 sm:w-[156px] sm:flex-col sm:overflow-y-auto sm:overflow-x-hidden sm:border-b-0 sm:border-r"
        >
          {catButton(ALL, "All sounds", matching.length)}
          {catButton(FAV, "Favourites", counts.fav)}
          <span className="mx-1 my-1 hidden h-px shrink-0 bg-white/[0.07] sm:block" aria-hidden="true" />
          {cats.map((c) => catButton(c, c, counts.by.get(c) ?? 0))}
        </nav>

        {rows.length === 0 ? (
          <p className="m-0 flex-1 p-4 text-[13px] leading-snug text-low">
            {cat === FAV && !terms.length
              ? "No favourites yet. Star a sound and it waits for you here."
              : sounds.length === 0
                ? "The studio has not sent its sound library yet."
                : "Nothing matches. Try fewer words, or another category."}
          </p>
        ) : (
          <ul ref={list} id="sound-list" className="thin-scroll m-0 min-h-0 flex-1 list-none overflow-y-auto p-1.5">
            {rows.map((s, i) => {
              const playing = s.id === currentId;
              const fav = favs.has(s.id);
              return (
                <li
                  key={s.id}
                  id={`sound-${i}`}
                  data-idx={i}
                  aria-current={playing ? "true" : undefined}
                  className={`group/row flex h-[34px] items-center rounded-[9px] pr-1 transition-colors ${i === active ? "bg-white/[0.09]" : "hover:bg-white/[0.05]"}`}
                >
                  <button
                    type="button"
                    className="flex h-full min-w-0 flex-1 items-center gap-2.5 border-none bg-transparent pl-2 pr-1 text-left"
                    title={target.mode === "add" ? `Add ${s.name} as a new ${s.role} track` : `Play this track with ${s.name}`}
                    onClick={() => {
                      setActive(i);
                      use(s);
                    }}
                  >
                    <i className={`block h-4 w-[3px] shrink-0 rounded-full ${playing ? "bg-[var(--tint)]" : "bg-transparent"}`} aria-hidden="true" />
                    <span className={`shrink-0 truncate text-[13px] ${playing ? "font-medium text-hi" : "text-hi"}`} style={{ maxWidth: "58%" }}>
                      {s.name}
                    </span>
                    <span className="min-w-0 flex-1 truncate text-[11.5px] text-low">{(s.tags ?? []).join(" · ")}</span>
                    <span className="hidden shrink-0 rounded-full border border-white/10 px-1.5 text-[10.5px] leading-[16px] text-low min-[420px]:block">
                      {engineName(catalog, s.engine)}
                    </span>
                  </button>
                  <button
                    type="button"
                    className={`grid h-7 w-7 shrink-0 place-items-center rounded-[8px] border-none bg-transparent transition-colors hover:bg-white/10 ${
                      fav ? "text-warn" : "text-faint hover:text-mid"
                    }`}
                    aria-pressed={fav}
                    aria-label={fav ? `Remove ${s.name} from favourites` : `Add ${s.name} to favourites`}
                    title={fav ? "Remove from favourites" : "Add to favourites"}
                    onClick={() => toggleFavourite(s.id)}
                  >
                    <StarIcon size={15} filled={fav} />
                  </button>
                </li>
              );
            })}
            {results.length > MAX_ROWS && (
              <li className="px-2 py-2 text-[12px] text-low">
                Showing the first {MAX_ROWS} of {results.length}. Search to narrow it down.
              </li>
            )}
          </ul>
        )}
      </div>

      <footer className="flex h-9 shrink-0 items-center gap-3 border-t border-white/[0.07] px-4 text-[11.5px] text-low">
        <span className="tnum">
          {results.length} {results.length === 1 ? "sound" : "sounds"}
        </span>
        <span className="min-w-0 flex-1 truncate text-right">
          {target.mode === "add"
            ? "Pick one and it joins the band on the next bar"
            : original.current && current && current.name !== original.current
              ? `↑ ↓ to audition · undo goes back to ${original.current}`
              : touch
                ? "Tap a sound to hear it on this track"
                : "↑ ↓ to audition while the loop plays · enter to keep"}
        </span>
      </footer>
    </div>
  );

  if (wide) return place ? body : null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-3"
      style={{ paddingTop: "calc(var(--safe-t) + 12px)", paddingBottom: "calc(var(--safe-b) + 12px)" }}
      onPointerDown={(e) => {
        if (e.target === e.currentTarget) close();
      }}
    >
      {body}
    </div>
  );
}

/** The sound library: search, categories, favourites. Opened from a track strip or "add". */
export function SoundBrowser() {
  const target = useStore((s) => s.browser);
  const catalog = useStore((s) => s.catalog);
  if (!target || !catalog) return null;
  return createPortal(<Panel key={target.mode === "swap" ? target.trackId : "add"} target={target} catalog={catalog} />, document.body);
}
