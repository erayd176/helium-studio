"""Helium Studio server: FastAPI + one WebSocket carrying state, 30 Hz telemetry, commands
and (optionally) the browser microphone.

Run from the repo root:   python -m backend.main      (or ./run.sh)
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.studio import TEXT, VERSION, Studio

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname).1s %(name)s: %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("helium.server")

# Windows takes these from the registry, where other programs may have changed them, and a browser
# does not run a script that is served as plain text.
for _type, _ext in (("text/javascript", ".js"), ("text/css", ".css"), ("image/svg+xml", ".svg"), ("font/woff2", ".woff2")):
    mimetypes.add_type(_type, _ext)

studio = Studio()
clients: dict[WebSocket, asyncio.Queue] = {}
_loop: asyncio.AbstractEventLoop | None = None


def _enqueue(q: asyncio.Queue, text: str) -> None:
    if q.qsize() > 400:                 # a stalled client must never back the studio up
        return
    q.put_nowait(text)


def _broadcast(msg: dict) -> None:
    """Thread-safe fan-out to every connected client."""
    if _loop is None or not clients:
        return
    text = msg.get(TEXT) or json.dumps(msg, separators=(",", ":"))
    for q in list(clients.values()):
        _loop.call_soon_threadsafe(_enqueue, q, text)


async def _telemetry_loop() -> None:
    period = 1.0 / config.TELEMETRY_HZ
    while True:
        await asyncio.sleep(period)
        try:
            msg = studio.telemetry()
        except Exception:  # pragma: no cover
            log.exception("telemetry failed")
            continue
        if clients:
            text = json.dumps(msg, separators=(",", ":"))
            for q in clients.values():
                if q.qsize() < 8:       # telemetry is disposable
                    q.put_nowait(text)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    studio.outbox.append(_broadcast)
    await asyncio.to_thread(studio.start)
    task = asyncio.create_task(_telemetry_loop())
    cfg = studio.config()
    log.info("Helium Studio %s  ->  http://%s:%d", VERSION, config.HOST, config.PORT)
    log.info("model=%s via=%s audio=%s mic=%s soundfont=%s", cfg["model"], cfg["provider"] or "NO KEY",
             cfg["output_name"] or "none", cfg["mic_source"], cfg["sf2"])
    try:
        yield
    finally:
        task.cancel()
        await asyncio.to_thread(studio.stop)


def _hostname(value: str) -> str:
    """'127.0.0.1:8000', '[::1]:8000' or 'http://localhost:5173' -> the bare host name."""
    v = value.strip().lower()
    if "://" in v:
        v = v.split("://", 1)[1]
    v = v.split("/", 1)[0]
    if v.startswith("["):
        return v[1:].split("]", 1)[0]
    return v.rsplit(":", 1)[0] if ":" in v else v


class LocalOnly:
    """Refuses what a page on another site could make a browser send here: a request whose
    Host or Origin header names anything but this machine (cross-site WebSocket and POST,
    DNS rebinding). Clients that send no Origin (curl, the hotkey script, the checks) pass."""

    def __init__(self, app, names: frozenset[str] | None):
        self.app = app
        self.names = names

    async def __call__(self, scope, receive, send) -> None:
        if self.names is None or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        host = _hostname(headers.get(b"host", b"").decode("latin-1"))
        origin = headers.get(b"origin")
        if host in self.names and (origin is None or _hostname(origin.decode("latin-1")) in self.names):
            await self.app(scope, receive, send)
            return
        log.warning("refused %s from host=%r origin=%r", scope["type"], host, origin.decode("latin-1") if origin else None)
        if scope["type"] == "websocket":
            await receive()                                  # the connect event
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"text/plain; charset=utf-8")]})
        await send({"type": "http.response.body", "body": b"Helium Studio only answers to this machine."})


app = FastAPI(title="Helium Studio", lifespan=lifespan)
app.add_middleware(LocalOnly, names=config.allowed_hosts())


def _handle(msg: dict) -> None:
    """One client command. Runs on a worker thread; may block."""
    kind = msg.get("type")
    if kind == "ptt":
        action = msg.get("action")
        if action == "start":
            studio.ptt_start()
        elif action == "stop":
            studio.ptt_stop()
        elif action == "toggle":
            studio.ptt_toggle()
        else:
            studio.ptt_cancel()
    elif kind == "prompt":
        studio.prompt(str(msg.get("text") or ""))
    elif kind == "transport":
        studio.transport(str(msg.get("action") or "toggle"))
    elif kind == "mix":
        studio.set_mix(str(msg.get("track_id")), msg.get("gain"), msg.get("pan"), msg.get("muted"), msg.get("solo"))
    elif kind == "track":
        studio.track_action(str(msg.get("action")), str(msg.get("track_id")), msg.get("value"))
    elif kind == "undo":
        studio.undo()
    elif kind == "redo":
        studio.redo()
    elif kind == "export":
        studio.start_export(str(msg.get("format") or "all"))
    elif kind == "tool":
        args = msg.get("args") if isinstance(msg.get("args"), dict) else {}
        coalesce = msg.get("coalesce")
        studio.ui_tool(str(msg.get("name")), args,
                       quiet=bool(msg.get("quiet")) or msg.get("name") in ("set_session", "set_track_fx"),
                       coalesce=f"ui:{coalesce}"[:80] if isinstance(coalesce, str) and coalesce else None,
                       now=bool(msg.get("now")))
    elif kind == "preview":
        studio.preview(str(msg.get("track_id")))
    elif kind == "history_jump":
        try:
            studio.history_jump(int(msg.get("index")))
        except (TypeError, ValueError):
            pass
    elif kind == "starter":
        studio.starter(str(msg.get("id")))
    elif kind == "setting":
        studio.set_setting(str(msg.get("key")), msg.get("value"))
    elif kind == "session":
        studio.session(str(msg.get("action")), msg.get("name"))
    elif kind == "midi":
        target = msg.get("target")
        studio.midi_command(str(msg.get("action")), target if isinstance(target, str) else None)
    elif kind == "api_key":
        studio.set_api_key(str(msg.get("key") or ""))
    elif kind == "calibrate":
        studio.calibrate()
    elif kind == "hotkey":
        tid = msg.get("track_id")
        studio.hotkey(str(msg.get("action")), msg.get("bars"), tid if isinstance(tid, str) else None)
    elif kind == "ai":
        studio.agent.reset()
        studio.toast("info", "Helium's memory is cleared")
    elif kind == "mic_format":
        try:
            studio.mic.browser_rate = int(msg.get("sample_rate") or config.SAMPLE_RATE)
            late = msg.get("latency_ms")
            studio.mic.browser_latency_ms = max(0.0, min(500.0, float(late))) if late is not None else None
        except (TypeError, ValueError):
            pass
        studio.mic.browser_device = str(msg.get("device") or "")[:120]
        studio.broadcast({"type": "config", "config": studio.config()})      # another microphone, another delay


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    q: asyncio.Queue = asyncio.Queue()
    clients[ws] = q
    await ws.send_text(json.dumps(studio.hello(), separators=(",", ":")))
    await ws.send_text(studio.state_text())
    if studio.store.notice:                      # the last loop could not be read after a crash
        await ws.send_text(json.dumps({"type": "toast", "level": "warn", "message": studio.store.notice}))
        studio.store.notice = None

    async def writer() -> None:
        while True:
            await ws.send_text(await q.get())

    send_task = asyncio.create_task(writer())
    try:
        while True:
            m = await ws.receive()
            if m.get("type") == "websocket.disconnect":
                break
            data = m.get("bytes")
            if data is not None:
                studio.mic.feed_browser(data)
                continue
            text = m.get("text")
            if not text:
                continue
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            if isinstance(msg, dict):
                asyncio.get_running_loop().run_in_executor(_lane(msg), _safe_handle, msg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        send_task.cancel()
        clients.pop(ws, None)
        if not clients:
            studio.ptt_cancel()


# Commands of one kind have to run in the order they were sent: two moves of a fader, or "talk" and
# "send" of a quick tap. Talking has a lane of its own, so it never waits for a slow edit.
_lanes = {name: ThreadPoolExecutor(1, thread_name_prefix=f"helium-{name}") for name in ("talk", "edit")}
_EDITS = {"mix", "tool", "track", "transport", "undo", "redo", "history_jump", "starter", "session"}


def _lane(msg: dict) -> ThreadPoolExecutor | None:
    kind = msg.get("type")
    if kind == "ptt" or (kind == "hotkey" and msg.get("action") in ("talk", "cancel")):
        return _lanes["talk"]
    if kind in _EDITS or kind == "hotkey" or (kind == "setting" and msg.get("key") in ("master_gain", "metronome", "latency_ms")):
        return _lanes["edit"]
    return None


def _safe_handle(msg: dict) -> None:
    try:
        _handle(msg)
    except Exception as e:
        log.exception("command failed: %s", msg.get("type"))
        studio.toast("error", f"That didn't work: {e}")


# ----------------------------------------------------------------------------- HTTP
@app.get("/api/health")
async def health() -> dict:
    cfg = studio.config()
    return {"ok": True, "version": VERSION, "clients": len(clients), "playing": studio.store.song.playing,
            "tracks": list(studio.store.song.tracks), "has_api_key": cfg["has_api_key"], "audio_ok": cfg["audio_ok"],
            "mic_source": cfg["mic_source"], "underruns": studio.engine.underruns}


@app.post("/api/hotkey/{action}")
async def hotkey(action: str, bars: str | None = None, track_id: str | None = None) -> JSONResponse:
    """Global hotkeys: bind a desktop shortcut to `scripts/hotkeys.sh <action>`.
    `bars` is a number, or "loop" for a vocal as long as the loop that is playing."""
    res = await asyncio.to_thread(studio.hotkey, action, bars, track_id)
    return JSONResponse(res, status_code=200 if res.get("ok") else 404)


@app.post("/api/prompt")
async def http_prompt(body: dict) -> dict:
    await asyncio.to_thread(studio.prompt, str(body.get("text") or ""))
    return {"ok": True}


app.mount("/exports", StaticFiles(directory=str(config.EXPORTS_DIR)), name="exports")

if config.FRONTEND_DIST.is_dir():
    if (config.FRONTEND_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=str(config.FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{path:path}")
    async def spa(path: str):
        f = (config.FRONTEND_DIST / path).resolve()
        if path and f.is_file() and config.FRONTEND_DIST.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(config.FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})
else:
    @app.get("/")
    async def no_frontend():
        return JSONResponse({"error": "frontend not built. Run: cd frontend && pnpm install && pnpm build"})


def main() -> None:
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning", ws_max_size=4 * 1024 * 1024,
                ws_per_message_deflate=False)     # only this machine listens: packing costs more than it saves


if __name__ == "__main__":
    main()
