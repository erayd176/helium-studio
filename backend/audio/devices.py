"""Which sound devices to offer and how to open them.

On Linux and macOS PortAudio's own list and defaults are used as they are. Windows shows every
device once per driver model (MME, DirectSound, WASAPI, WDM-KS) and defaults to MME, the slowest
one. There only the WASAPI entries are listed and WASAPI is tried first, with Windows converting
between the studio's 44.1 kHz and whatever rate the device runs at. If that fails, PortAudio's
default is opened exactly as on the other systems.
"""
from __future__ import annotations

import sys

WINDOWS = sys.platform == "win32"


def _wasapi(sd) -> tuple[int, dict] | None:
    if WINDOWS:
        for i, api in enumerate(sd.query_hostapis()):
            if "WASAPI" in api["name"] and api["devices"]:
                return i, api
    return None


def list_devices(sd) -> dict:
    out: dict = {"inputs": [], "outputs": []}
    api = _wasapi(sd)
    for i, d in enumerate(sd.query_devices()):
        if api is not None and d.get("hostapi") != api[0]:
            continue
        if d.get("max_input_channels", 0) > 0:
            out["inputs"].append({"id": i, "name": d["name"]})
        if d.get("max_output_channels", 0) > 0:
            out["outputs"].append({"id": i, "name": d["name"]})
    return out


def open_stream(sd, kind: str, device, **options):
    """Open (not start) an "input" or "output" stream on `device` (None = the system default)."""
    cls = sd.InputStream if kind == "input" else sd.OutputStream
    api = _wasapi(sd)
    if api is not None:
        index, info = api
        target = info[f"default_{kind}_device"] if device is None else device
        try:
            if isinstance(target, str) or (target >= 0 and sd.query_devices(target)["hostapi"] == index):
                _init_com()
                return cls(device=target, extra_settings=sd.WasapiSettings(auto_convert=True), **options)
        except Exception:
            pass                                     # fall through to PortAudio's own choice
    return cls(device=device, **options)


def _init_com() -> None:
    """WASAPI is reached through COM, which has to be initialised on each thread that uses it."""
    import ctypes
    ctypes.windll.ole32.CoInitializeEx(None, 0)
