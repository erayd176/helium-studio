"""Shared plumbing for the parameterised engines: preset + patch -> effective parameters."""
from __future__ import annotations

STD_KEYS = ("attack", "decay", "sustain", "release", "cutoff", "resonance", "detune")


def spec(key: str, label: str, lo: float = 0.0, hi: float = 1.0, kind: str = "float", choices=None, hint: str = "") -> dict:
    """One inspector control (wire format: ParamSpec in frontend/src/types.ts)."""
    d = {"key": key, "label": label, "kind": kind, "min": lo, "max": hi}
    if choices:
        d["kind"] = "choice"
        d["choices"] = list(choices)
    if hint:
        d["hint"] = hint
    return d


def _norm(v) -> str:
    return str(v).strip().lower().replace(" ", "_").replace("-", "_")


def effective(base: dict, patch, ranges: dict, choices: dict, frozen: dict | None = None) -> dict:
    """The preset's parameters with the patch laid on top.

    `patch` carries the seven standard knobs plus free-form `params`; unknown keys are ignored,
    numbers are clamped to `ranges`, strings must be one of `choices`. `frozen` pins the values
    an already built instrument cannot change without being rebuilt (voice count, unison ...).
    """
    p = dict(base)
    if patch is None:
        return p
    for k in STD_KEYS:
        if k in p:
            p[k] = float(getattr(patch, k))
    for k, v in (getattr(patch, "params", None) or {}).items():
        if k not in base or k in STD_KEYS:
            continue
        cur = base[k]
        if k in choices:
            s = _norm(v)
            if s in ("none", "off", "", "false", "null"):
                if None in choices[k]:
                    p[k] = None
            elif s in choices[k]:
                p[k] = s
            continue
        if isinstance(cur, bool):
            p[k] = bool(v) if not isinstance(v, str) else _norm(v) in ("1", "true", "yes", "on")
            continue
        if isinstance(v, bool):
            v = float(v)
        if not isinstance(v, (int, float)) or v != v:
            continue
        lo, hi = ranges.get(k, (-1e6, 1e6))
        v = max(lo, min(hi, float(v)))
        p[k] = int(round(v)) if isinstance(cur, int) else v
    if frozen:
        p.update(frozen)
    return p


def view(base: dict, patch, ranges: dict, choices: dict, specs: list[dict]) -> dict:
    """Effective value of every inspector control, for the UI."""
    p = effective(base, patch, ranges, choices)
    out = {}
    for s in specs:
        v = p.get(s["key"])
        if s["kind"] == "choice":
            out[s["key"]] = v if v is not None else "none"
        elif s["kind"] == "bool":
            out[s["key"]] = bool(v)
        else:
            out[s["key"]] = round(float(v or 0.0), 4)
    return out


def structural_sig(base: dict, patch, ranges: dict, choices: dict, keys: tuple) -> tuple:
    """Values that force a rebuild when they change."""
    p = effective(base, patch, ranges, choices)
    return tuple(p.get(k) for k in keys)
