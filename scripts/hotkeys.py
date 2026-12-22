"""Windows: hotkeys that work while another window has focus (the studio must be running).

    python -m scripts.hotkeys                 listen for the keys below until the window is closed
    python -m scripts.hotkeys vocal loop      trigger one action, as scripts/hotkeys.sh does

"Helium Hotkeys.bat" starts the first form. Only these exact combinations are registered with
Windows; no other key press reaches this program. On Linux use scripts/hotkeys.sh.
"""
from __future__ import annotations

import os
import sys
import urllib.error
import urllib.parse
import urllib.request

KEYS = [("Space", 0x20, "talk"), ("H", 0x48, "hum"), ("B", 0x42, "beatbox"), ("V", 0x56, "vocal"),
        ("P", 0x50, "toggle"), ("Z", 0x5A, "undo"), ("X", 0x58, "cancel")]      # with Ctrl+Alt


def post(action: str, bars: str | None = None) -> bool:
    url = f"http://127.0.0.1:{os.getenv('PORT', '8000')}/api/hotkey/{urllib.parse.quote(action)}"
    if bars:
        url += "?" + urllib.parse.urlencode({"bars": bars})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=3):
            return True
    except urllib.error.HTTPError as e:
        print(f"{action}: the studio answered {e.code}", file=sys.stderr)
    except OSError:
        print("Helium Studio is not running.", file=sys.stderr)
    return False


def listen() -> int:
    if sys.platform != "win32":
        print("Listening for keys works on Windows only. On Linux: scripts/hotkeys.sh install", file=sys.stderr)
        return 1
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    ctrl_alt_once = 0x0002 | 0x0001 | 0x4000         # MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
    active = 0
    for i, (key, code, action) in enumerate(KEYS):
        ok = user32.RegisterHotKey(None, i, ctrl_alt_once, code)
        active += bool(ok)
        print(f"  Ctrl+Alt+{key:<6} {action if ok else 'taken by another program'}", flush=True)
    if not active:
        return 1
    print("Listening. Close this window to stop.", flush=True)
    msg = wintypes.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
        if msg.message == 0x0312:                    # WM_HOTKEY
            post(KEYS[msg.wParam][2])
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    raise SystemExit(listen() if not args else 0 if post(*args[:2]) else 1)
