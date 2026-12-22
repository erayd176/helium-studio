"""CI: play through a (virtual) sound card, as the studio opens it on this system."""
import sys
import time

import sounddevice as sd

from backend.audio import devices
from backend.audio.engine import AudioEngine

for i, d in enumerate(sd.query_devices()):
    print(i, d["name"], "|", sd.query_hostapis(d["hostapi"])["name"], "|", d["max_input_channels"], "in", d["max_output_channels"], "out", d["default_samplerate"])
print("offered in the settings:", devices.list_devices(sd))

eng = AudioEngine()
eng.start()
time.sleep(3)
ok = eng.audio_ok
if ok:
    api = sd.query_hostapis(sd.query_devices(eng._stream.device)["hostapi"])["name"]
    print(f"playing on {eng.output_name!r} through {api}, latency {eng.output_latency() * 1e3:.0f} ms, "
          f"{eng.timeline / eng.sr:.1f} s rendered in 3 s, {eng.underruns} underruns")
    ok = 2.5 < eng.timeline / eng.sr < 4.0 and (sys.platform != "win32" or "WASAPI" in api)
else:
    print("no output:", eng.audio_error)
eng.stop()
print("SOUND CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
