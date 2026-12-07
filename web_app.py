"""FastAPI dashboard for the DMS demo.

Run:
    ~/.venvs/dms/bin/python web_app.py --source data/demo_scenario.mp4 --port 8000
Then open http://localhost:8000
"""

from __future__ import annotations

import argparse
import csv
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from runner import DMSRunner, ROOT

app = FastAPI(title="DMS Demo")
WEB_DIR = ROOT / "web"

_runner: Optional[DMSRunner] = None
_runner_error: Optional[str] = None
_stop = False
_source = None
_loop = True


def _run_loop() -> None:
    global _runner, _runner_error
    try:
        _runner = DMSRunner(
            source=_source, realtime=True, loop=_loop, beep=False
        )
        print("[web] runner ready", flush=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        _runner_error = str(exc)
        print("[web] runner init failed:", exc, flush=True)
        return

    while not _stop:
        if _runner.paused:
            time.sleep(0.05)
            continue
        try:
            result = _runner.step()
        except Exception as exc:  # pragma: no cover
            print("[web] step error:", exc, flush=True)
            time.sleep(0.5)
            continue
        if result is None:
            time.sleep(0.05)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_run_loop, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


def _mjpeg():
    while not _stop:
        if _runner is not None and _runner.latest_jpeg is not None:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + _runner.latest_jpeg
                + b"\r\n"
            )
        time.sleep(0.05)


@app.get("/video")
def video():
    return StreamingResponse(
        _mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/api/state")
def state():
    if _runner_error:
        return {"loading": False, "error": _runner_error}
    if _runner is None:
        return {"loading": True}
    return _runner.state


@app.get("/api/history")
def history():
    return list(_runner.history) if _runner is not None else []


@app.get("/api/events")
def events():
    return list(_runner.events) if _runner is not None else []


@app.post("/api/control")
async def control(request: Request):
    if _runner is None:
        return JSONResponse(
            {"ok": False, "error": "runner loading"}, status_code=503
        )
    body = await request.json()
    action = body.get("action")
    if action == "toggle_driving":
        _runner.toggle_driving()
    elif action == "calibrate":
        _runner.calibrate()
    elif action == "ack":
        _runner.acknowledge()
    elif action == "pause":
        _runner.set_paused(True)
    elif action == "resume":
        _runner.set_paused(False)
    else:
        return JSONResponse(
            {"ok": False, "error": f"unknown action: {action}"},
            status_code=400,
        )
    return {
        "ok": True,
        "driving": _runner.driving,
        "paused": _runner.paused,
    }


def _read_results(path: Path):
    rows = []
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "epoch": int(float(row.get("epoch", 0))) + 1,
                        "mAP50": float(row.get("metrics/mAP50(B)", 0)),
                        "mAP50_95": float(row.get("metrics/mAP50-95(B)", 0)),
                        "precision": float(row.get("metrics/precision(B)", 0)),
                        "recall": float(row.get("metrics/recall(B)", 0)),
                        "box_loss": float(row.get("train/box_loss", 0)),
                        "cls_loss": float(row.get("train/cls_loss", 0)),
                    }
                )
            except (TypeError, ValueError):
                continue
    return rows


@app.get("/api/training")
def training(dataset: str = "smoke"):
    base = ROOT / "data" / "runs"
    mapping = {
        "smoke": {
            "baseline": base / "smoke_baseline" / "results.csv",
            "aug": base / "smoke_aug" / "results.csv",
        },
        "cigdet": {
            "baseline": base / "cigdet_baseline" / "results.csv",
            "aug": base / "cigdet_aug" / "results.csv",
            "small": base / "cigdet_small" / "results.csv",
        },
    }
    runs = mapping.get(dataset, mapping["smoke"])
    out = {"available": False, "dataset": dataset, "runs": {}}
    for name, path in runs.items():
        rows = _read_results(path)
        if rows:
            out["runs"][name] = rows
    out["available"] = bool(out["runs"])
    return out


@app.get("/api/aug_preview")
def aug_preview():
    path = ROOT / "data" / "aug_preview" / "aug_grid.png"
    if path.exists():
        return FileResponse(path)
    return JSONResponse({"error": "not generated"}, status_code=404)


app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def main() -> int:
    global _source, _loop
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=None)
    parser.add_argument("--no-loop", action="store_true")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    _source = args.source
    _loop = not args.no_loop

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
