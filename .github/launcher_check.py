"""CI: start the studio the way a user does and see that it really comes up.

    python .github/launcher_check.py <launcher command ...>

The first start also installs everything, so the same folder is then ready for the other checks.
"""
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return r.headers.get("Content-Type", ""), r.read()


def main() -> int:
    log_path = Path(tempfile.gettempdir()) / "helium-launcher.log"
    env = dict(os.environ, HELIUM_NO_BROWSER="1", AUDIO_OUTPUT_DEVICE="none", HELIUM_PROVIDER="none", MIC_SOURCE="browser",
               HELIUM_DATA_DIR=tempfile.mkdtemp(prefix="helium-launch-"))
    unix = {} if os.name == "nt" else {"start_new_session": True}
    ok = True

    def check(good: bool, what: str) -> None:
        nonlocal ok
        ok = ok and good
        print(f"  {'ok  ' if good else 'FAIL'} {what}", flush=True)

    with open(log_path, "wb") as log:
        t0 = time.time()
        proc = subprocess.Popen(sys.argv[1:], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, **unix)
        health = {}
        while time.time() - t0 < 900 and proc.poll() is None and not health:
            try:
                health = json.loads(get("/api/health")[1])
            except OSError:
                time.sleep(1)
        check(bool(health.get("ok")), f"the studio is up, {time.time() - t0:.0f} s after the launcher was started")
        if health:
            page = get("/")[1].decode()
            script = re.search(r'src="(/assets/[^"]+\.js)"', page)
            check(script is not None, "the UI is served")
            if script:
                kind = get(script.group(1))[0]
                check("javascript" in kind, f"its script is served as a script ({kind})")
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        elif proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=30)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if health:
        check("soundfont=GeneralUser" in text, "FluidSynth and the sampled instruments are found")
        check("Traceback" not in text, "no errors in the log")
    print("--- log\n" + text[-6000:])
    return 0 if ok else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
