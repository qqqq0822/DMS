"""FastAPI dashboard for the DMS demo.

Run:
    ~/.venvs/dms/bin/python web_app.py --source data/demo_scenario.mp4 --port 8000
Then open http://localhost:8000
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from urllib.parse import urlsplit
import secrets
import struct
import asyncio
import csv
import queue
import sqlite3
import subprocess
import tempfile
import uuid
from concurrent.futures import Future
from datetime import datetime, timezone
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import av
from fastapi import FastAPI, Request, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from runner import DMSRunner, ROOT
from dms_io.drivers import DriverStore
from logic.summary import summarize
from perception.identity import FaceMatcher, DriverLock, LiveDriver
from perception.identity import match
from dms_io.browser_camera import BrowserCamera, decode_jpeg

app = FastAPI(title="DMS Demo")
WEB_DIR = ROOT / "web"

_runner: Optional[DMSRunner] = None
_runner_error: Optional[str] = None
_stop = False
_thread = None
_source = None
_loop = True
_name = ""
_ended = False
_incoming = queue.Queue(maxsize=1)
_pending_switches = set()
_uploads = tempfile.TemporaryDirectory(prefix="dms-")
_current_upload = None
_video_name = ""
_frame_ready = threading.Condition()


def _notify_viewers():
    with _frame_ready:
        _frame_ready.notify_all()
drivers = DriverStore(ROOT / "data" / "drivers")
matcher = FaceMatcher()


def _allowed(request):
    # Tailscale Serve proxies only to the loopback listener. Restrict private
    # network visitors to the account explicitly configured on this machine.
    login = request.headers.get("tailscale-user-login", "")
    host = request.url.hostname
    remote = login or host not in ("localhost", "127.0.0.1", "::1") or request.headers.get("x-forwarded-for")
    if remote:
        allow = ROOT / "data" / "remote-user.txt"
        if not login or not allow.is_file() or login.casefold() != allow.read_text(encoding="utf-8-sig").strip().casefold():
            return False
    return True


@app.middleware("http")
async def private_access(request: Request, call_next):
    if not _allowed(request):
        return JSONResponse({"detail": "此账号未获远程访问权限"}, status_code=403)
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers["host"]:
        return JSONResponse({"detail": "来源不匹配"}, status_code=403)
    response = await call_next(request)
    response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store" if not request.url.path.startswith("/static/") else "no-cache"
    return response


def _open(source, loop, driver=None, automatic=False):
    run_id = uuid.uuid4().hex
    folder = drivers.root / driver["id"] / run_id if driver else None
    output = (folder / "annotated.mp4" if folder else
              ROOT / "data" / "output" / "web" / f"{run_id}.mp4")
    template = drivers.templates().get(driver["id"]) if driver else None
    def switch(key):
        person = drivers.find(key) if key else None
        if key and not person:
            raise ValueError("驾驶员档案已变更")
        new_id = uuid.uuid4().hex
        path = (drivers.root / key / new_id / "events.csv" if key else
                ROOT / "data" / "logs" / f"events_{new_id}.csv")
        if key:
            drivers.begin(key, new_id, "浏览器摄像头", False,
                          trip_id=runner.trip_id, trip_started=runner.trip_started)
            if hasattr(runner, "trip_drivers"):
                runner.trip_drivers.add(key)
        runner.change_driver(person, new_id, path)
        runner.segments.append((new_id, path))

    lock = None
    if isinstance(source, BrowserCamera) and (template or automatic):
        lock = LiveDriver(matcher, drivers.templates, driver["id"] if driver else None, switch)
    elif template:
        lock = DriverLock(matcher, template)
    runner = DMSRunner(source=source, output=output, realtime=True, loop=loop,
                       beep=False, record_dir=folder,
                       driver_lock=lock)
    runner.driver = driver
    runner.identity_status = ""
    runner.hud.capture_preview = True
    runner.hud.mirror_preview = isinstance(source, BrowserCamera)
    runner.run_id = run_id
    runner.trip_id = uuid.uuid4().hex
    runner.trip_started = datetime.now(timezone.utc).isoformat()
    runner.trip_saved = False
    runner.trip_drivers = {driver["id"]} if driver else set()
    runner.segments = [(run_id,runner.log_path)]
    return runner


def _generate_trip(log):
    try:
        summarize(log, log.parent / "summary", duration=drivers.trip_duration(log.parent.name))
    except Exception as exc:
        print("[summary] automatic summary failed:", exc, flush=True)


def _finalize_trip(runner, name, completed=True):
    """Archive a user session as one complete trip exactly once."""
    if (runner is None or not getattr(runner, "user_session", False)
            or getattr(runner, "trip_saved", False)):
        return None
    runner.trip_saved = True
    try:
        runner.logger.close()
    except Exception:
        pass
    try:
        # Opening the preview produces a frame at t=0, even if the stream
        # never starts. Close its run so recovery cannot invent a trip.
        if isinstance(runner.source, BrowserCamera) and runner.last_t <= 0:
            for rid, _ in runner.segments:
                drivers.finish(rid)
            return None
        return drivers.finish_trip(
            runner.trip_id, runner.trip_started, runner.last_t,
            getattr(runner, "segments", None) or [(runner.run_id, runner.log_path)],
            name or _name, completed=completed,
            driver_ids=getattr(runner, "trip_drivers", None))
    except (OSError, sqlite3.Error, csv.Error, ValueError) as exc:
        # Permit retry on shutdown or source switch if archiving failed.
        runner.trip_saved = False
        print("[trip] cannot finalize trip:", exc, flush=True)
        return None


def _run_loop() -> None:
    global _runner, _runner_error, _name, _current_upload, _ended, _video_name
    _name = Path(str(_source or "demo.mp4")).name
    _video_name = _name
    try:
        _runner = _open(_source, _loop)
        print("[web] runner ready", flush=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        _runner_error = str(exc)
        print("[web] runner init failed:", exc, flush=True)

    try:
        while not _stop:
            try:
                item = _incoming.get_nowait()
            except queue.Empty:
                item = None
            if item:
                path, name, driver, automatic, done = item
                if _runner and isinstance(_runner.source, BrowserCamera) and not _ended:
                    done.set_result("请先停止正在使用的摄像头")
                    continue
                camera = isinstance(path, BrowserCamera)
                name = name or _video_name
                source = path or _current_upload or _source
                candidate = None
                try:
                    status = ""
                    if automatic and camera:
                        templates = drivers.templates()
                        try:
                            features = [matcher.feature(frame, foreground=True) for frame in source.samples] if templates else []
                            found = match([vec for vec in features if vec is not None], templates)
                            driver = drivers.find(found) if found else None
                            status = "已自动识别" if driver else "未可靠匹配"
                        except ValueError:
                            status = "检测到多人"
                    elif automatic:
                        clip = source or "data/demo.mp4"
                        matched, status = matcher.identify(ROOT / clip, drivers.templates())
                        driver = drivers.find(matched) if matched else None
                    candidate = _open(str(source) if isinstance(source, Path) else source, False, driver, automatic)
                    candidate.identity_status = status
                    candidate.user_session = True
                    if candidate.step() is None:
                        raise ValueError("视频无有效帧")
                    if driver:
                        drivers.begin(driver["id"], candidate.run_id, name or _name, path is None,
                                      trip_id=candidate.trip_id, trip_started=candidate.trip_started)
                except Exception as exc:
                    if candidate:
                        try:
                            candidate.close()
                        except Exception:
                            pass
                    import traceback
                    traceback.print_exc()
                    print("[web] switch failed", repr(exc), flush=True)
                    done.set_result("无法初始化检测，请检查输入源")
                    continue
                old, previous = _runner, _current_upload
                old_name = _name
                _name = name
                if not camera:
                    _video_name, _current_upload = name, path or previous
                _runner_error, _ended, _runner = None, False, candidate
                _notify_viewers()
                done.set_result(None)
                if old:
                    # Switching away mid-session still archives the driven part as a trip.
                    _finalize_trip(old, old_name, completed=False)
                    old.close()
                if previous and path and not camera:
                    previous.unlink(missing_ok=True)
            if _runner is None or _runner.paused or _ended:
                time.sleep(0.05)
                continue
            try:
                result = _runner.step()
                if result is not None:
                    _notify_viewers()
            except Exception as exc:  # pragma: no cover
                import traceback
                traceback.print_exc()
                print("[web] step error:", exc, flush=True)
                time.sleep(0.5)
                continue
            if result is None:
                camera_stopped = isinstance(_runner.source, BrowserCamera) and _runner.source.stopped
                if camera_stopped or (_runner.source.is_video and not _runner.paused):
                    try:
                        if camera_stopped:
                            _runner.close()
                            _runner.latest_frame = _runner.latest_jpeg = None
                            _notify_viewers()
                        else:
                            _runner.writer.close()
                    except Exception as exc:
                        print("[web] runner cleanup warning:", exc, flush=True)
                    finally:
                        log = _finalize_trip(_runner, _name, completed=True)
                    if log is not None:
                        threading.Thread(target=_generate_trip, args=(log,), daemon=True).start()
                    _ended = True
                time.sleep(0.05)
    finally:
        _finalize_trip(_runner, _name, completed=False)


@app.on_event("startup")
def _startup() -> None:
    global _thread, _stop
    _stop = False
    _thread = threading.Thread(target=_run_loop, daemon=True)
    _thread.start()


@app.on_event("shutdown")
def _shutdown() -> None:
    global _stop
    _stop = True
    _notify_viewers()
    if _thread:
        _thread.join(timeout=5)
    if _runner:
        _finalize_trip(_runner, _name, completed=False)
        if not _thread or not _thread.is_alive():
            _runner.close()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/admin")
def admin():
    return FileResponse(WEB_DIR / "admin.html")


def _mjpeg():
    previous = None
    while not _stop:
        with _frame_ready:
            _frame_ready.wait_for(
                lambda: _runner is not None and _runner.latest_jpeg is not None and _runner.latest_jpeg is not previous,
                timeout=1.0,
            )
            jpeg = _runner.latest_jpeg if _runner is not None else None
        if jpeg is not None:
            # Keep a paused stream alive without polling or queueing stale frames.
            previous = jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")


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
    runner = _runner
    return {**runner.state, "filename": _name, "ended": _ended, "paused": runner.paused,
            "trip_id": runner.trip_id if getattr(runner, "user_session", False) else None,
            "transport": getattr(runner.source, "transport", ""),
            "preview_mirrored": runner.hud.mirror_preview,
            "received": getattr(runner.source, "received", {}),
            "stream_opens": getattr(runner.source, "stream_opens", 0),
            "processing_ms": round(runner.processing_ms, 1),
            "driver": runner.driver, "run_id": runner.run_id,
            "browser_camera": isinstance(runner.source, BrowserCamera),
            "identity_status": runner.identity_status,
            "duration": runner.source.frame_count / runner.source.fps}


@app.get("/api/drivers")
def list_drivers():
    enrolled = drivers.templates()
    return [dict(p, enrolled=p["id"] in enrolled) for p in drivers.profiles()]


@app.put("/api/drivers/{driver_id}/face")
async def enroll_face(driver_id: str, request: Request):
    if not drivers.find(driver_id):
        raise HTTPException(404, "驾驶员不存在")
    template = await _read_face(request)
    if request.headers.get("if-none-match") == "*":
        if not drivers.add_face(driver_id, template):
            raise HTTPException(412, "该档案已录入人脸，请刷新后重试")
    else:
        drivers.set_face(driver_id, template)
    return {"ok": True}


async def _read_face(request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 10 * 1024**2:
            raise HTTPException(413, "照片不能超过 10 MB")
        data.extend(chunk)
    return await _extract_face(data)


async def _extract_face(data):
    try:
        return await asyncio.to_thread(matcher.enroll, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except cv2.error:
        raise HTTPException(503, "人脸模型不可用，请检查本地权重")


@app.post("/api/drivers/capture", status_code=201)
async def register_capture(request: Request):
    # Keep the name and image out of URLs and access logs.
    try:
        body = json.loads(await _camera_data(request, 2 * 1024**2))
        data = base64.b64decode(body["image"], validate=True)
    except (ValueError, TypeError, KeyError):
        raise HTTPException(422, "画面无效，请重新拍摄")
    template = await _extract_face(data)
    return dict(_register(body, template), enrolled=True)


@app.delete("/api/drivers/{driver_id}/face")
def remove_face(driver_id: str):
    drivers.set_face(driver_id, None)
    return {"ok": True}


@app.post("/api/drivers", status_code=201)
def register_driver(body: dict):
    return _register(body)


def _register(body, template=None):
    if not isinstance(body.get("name"), str):
        raise HTTPException(422, "请输入姓名或昵称")
    try:
        return drivers.register(body["name"], template)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "该名称已注册，请选择已有档案或换一个昵称")


@app.patch("/api/drivers/{driver_id}")
async def rename_driver(driver_id: str, body: dict):
    if any(not future.done() for future in _pending_switches):
        raise HTTPException(409, "正在切换检测，请稍后再试")
    try:
        driver = drivers.rename(driver_id, body.get("name"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "该名称已被其他驾驶员使用，请换一个名称")
    if driver is None:
        raise HTTPException(404, "驾驶员档案不存在，请刷新后重试")
    current = _runner.driver if _runner else None
    if current and current["id"] == driver_id:
        current["name"] = driver["name"]
    return driver


@app.delete("/api/drivers/{driver_id}")
async def delete_driver(driver_id: str):
    # Serialize with switch submissions on the API event loop, including
    # requests whose client disconnected while the worker was starting.
    if any(not future.done() for future in _pending_switches):
        raise HTTPException(409, "正在切换检测，请稍后再试")
    current = _runner and _runner.driver and _runner.driver["id"] == driver_id
    if current and not _ended:
        raise HTTPException(409, "该驾驶员正在检测，请先停止摄像头或结束视频")
    if not drivers.delete_profile(driver_id):
        raise HTTPException(404, "驾驶员不存在")
    if current:
        _runner.driver = None
        _runner.identity_status = "档案已删除"
    return {"ok": True}


@app.get("/api/drivers/{driver_id}/runs")
def driver_runs(driver_id: str):
    if not drivers.find(driver_id):
        raise HTTPException(404, "驾驶员不存在")
    items = drivers.history(driver_id)
    runner = _runner
    # Surface the currently running trip at the top so the history reflects live sessions too.
    if (runner is not None and getattr(runner, "user_session", False) and not _ended
            and not any(item["trip_id"] == runner.trip_id for item in items)
            and driver_id in getattr(runner, "trip_drivers", set())):
        merged = drivers.read_segment_events(
            getattr(runner, "segments", None) or [(runner.run_id, runner.log_path)])
        events = [{"time_sec": raw_t, "event": ev, "level": lv, "message": msg, "evidence": evid}
                  for _, raw_t, ev, lv, msg, evid in merged]
        items.append({
            "id": runner.trip_id, "trip_id": None, "filename": _name,
            "started": runner.trip_started, "duration": round(float(runner.last_t), 1),
            "completed": 0, "ongoing": True, "replay": 0, "events": events,
        })
        items.sort(key=lambda r: r["started"], reverse=True)
    return items[:50]


@app.delete("/api/drivers/{driver_id}/runs/{trip_id}")
def delete_record(driver_id: str, trip_id: str):
    delete_records(driver_id, {"trip_ids": [trip_id]})
    return {"ok": True}


@app.post("/api/drivers/{driver_id}/runs/batch-delete")
def delete_records(driver_id: str, body: dict):
    ids = body.get("trip_ids")
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 50
            or not all(isinstance(tid, str) and tid.strip() for tid in ids)
            or len(set(ids)) != len(ids)):
        raise HTTPException(422, "请选择 1 至 50 条不重复的检测记录")
    runner = _runner
    if (runner is not None and not _ended and
            (getattr(runner, "trip_id", None) in ids or runner.run_id in ids)):
        raise HTTPException(409, "检测进行中，结束后才能删除记录")
    if not drivers.delete_records(driver_id, ids):
        raise HTTPException(404, "所选记录已变更，本次未删除任何记录，请刷新后重试")
    return {"ok": True, "deleted": len(ids)}


@app.get("/api/trips")
def trip_history():
    return drivers.trips()


@app.post("/api/trips/{trip_id}/summary")
def trip_summary(trip_id: str):
    log = drivers.trip_log(trip_id)
    if log is None:
        raise HTTPException(409, "请等待整次驾驶结束")
    return _summarize(log, log.parent / "summary", duration=drivers.trip_duration(trip_id))


@app.post("/api/summary/{run_id}")
def ai_summary(run_id: str, driver_id: Optional[str] = None):
    duration = None
    if driver_id:
        log = drivers.completed_log(driver_id, run_id)
        if log is None:
            raise HTTPException(404, "没有找到该驾驶员的已完成记录")
        folder = log.parent / "summary"
    else:
        runner = _runner
        if not runner or runner.driver or runner.run_id != run_id or not _ended:
            raise HTTPException(409, "请等待当前视频检测结束后生成总结")
        log = runner.log_path
        folder = ROOT / "data" / "guest_summaries"
        duration = getattr(runner, "last_t", None)
    return _summarize(log, folder, duration=duration)


def _summarize(log, folder, duration=None):
    if not log.is_file():
        raise HTTPException(404, "检测日志不存在")
    try:
        return summarize(log, folder, duration=duration)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    except (OSError, ValueError, subprocess.SubprocessError):
        raise HTTPException(503, "本地推理超时或日志读取失败，请重试")


async def _switch(path=None, name=None, driver_id=None):
    automatic = driver_id == "auto"
    driver = None
    if not automatic and driver_id is not None:
        if not isinstance(driver_id, str) or not (driver := drivers.find(driver_id)):
            raise HTTPException(404, "驾驶员不存在，请重新选择")
    done = Future()
    try:
        _incoming.put_nowait((path, name, driver, automatic, done))
    except queue.Full:
        raise HTTPException(409, "正在切换视频，请稍后再试")
    pending = asyncio.wrap_future(done)
    _pending_switches.add(pending)
    pending.add_done_callback(_pending_switches.discard)
    error = await asyncio.shield(pending)
    if error:
        raise HTTPException(422, error)
    return {"ok": True}


async def _camera_data(request, limit):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise HTTPException(413, "摄像头数据过大")
        data.extend(chunk)
    return data


@app.post("/api/camera/start")
async def camera_start(request: Request, driver_id: Optional[str] = None):
    if request.headers.get("content-type") != "application/json":
        raise HTTPException(415, "请使用摄像头采集")
    try:
        samples = json.loads(await _camera_data(request, 3 * 1024**2))
        if not isinstance(samples, list) or not 1 <= len(samples) <= 4:
            raise ValueError()
        frames = [decode_jpeg(base64.b64decode(s, validate=True)) for s in samples]
    except (TypeError, ValueError, OSError, cv2.error):
        raise HTTPException(422, "摄像头画面无效，请重新打开")
    camera = BrowserCamera(frames)
    camera.remote = bool(request.headers.get("tailscale-user-login"))
    await _switch(camera, "浏览器摄像头", driver_id)
    return {"token": camera.token, "stream": camera.remote, "vp8": camera.remote}


def _camera(request):
    return _camera_for_token(request.headers.get("x-camera-token", ""))


def _camera_for_token(token):
    runner = _runner
    if (not runner or not isinstance(runner.source, BrowserCamera) or _ended
            or not secrets.compare_digest(token.encode(), runner.source.token.encode())):
        raise HTTPException(409, "摄像头会话已结束")
    return runner.source


def _decode_vp8(decoder, data, source):
    if len(data) < 10 or len(data) > 512 * 1024:
        raise ValueError("Invalid VP8 frame")
    if not data[0] & 1:
        if data[3:6] != b"\x9d\x01\x2a" or struct.unpack_from("<HH", data, 6) != (source.width, source.height):
            raise ValueError("Unexpected VP8 size")
    frames = decoder.decode(av.Packet(data))
    if len(frames) != 1:
        raise ValueError("Incomplete VP8 frame")
    return frames[0].to_ndarray(format="bgr24")


@app.websocket("/api/camera/stream")
async def camera_stream(socket: WebSocket):
    # WebSockets do not pass through the HTTP middleware.
    origin = socket.headers.get("origin", "")
    if not _allowed(socket) or not origin or urlsplit(origin).netloc != socket.headers.get("host"):
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        token = await asyncio.wait_for(socket.receive_text(), 5)
        source = _camera_for_token(token)
        source.stream_opens += 1
        compact = socket.query_params.get("overlay") == "1"
        decoder = None
        last_overlay = None
        await socket.send_text("ready")
        while not source.stopped:
            packet = await asyncio.wait_for(socket.receive_bytes(), source.timeout)
            seq, elapsed = struct.unpack_from("!II", packet)
            if seq & 0x80000000:
                seq &= 0x7fffffff
                if decoder is None:
                    decoder = av.CodecContext.create("vp8", "r")
                    decoder.thread_count = 1
                frame = await asyncio.to_thread(_decode_vp8, decoder, packet[8:], source)
                transport = "VP8"
            else:
                frame = await asyncio.to_thread(decode_jpeg, packet[8:])
                transport = "JPEG"
            source.push(seq, frame, elapsed, transport)
            overlay = source.overlay
            if compact and overlay and overlay is not last_overlay:
                await socket.send_json({"ack":seq, "overlay":overlay})
                last_overlay = overlay
            else:
                await socket.send_text(str(seq))
        await socket.close(code=1000)
    except WebSocketDisconnect:
        return
    except HTTPException:
        await socket.close(code=1008)
    except (asyncio.TimeoutError, KeyError, struct.error, ValueError, OSError, cv2.error, av.error.FFmpegError):
        await socket.close(code=1003)


@app.post("/api/camera/frame")
async def camera_frame(request: Request, seq: int, elapsed_ms: Optional[int] = None, compact: bool = False):
    source = _camera(request)
    data = await _camera_data(request, 512 * 1024)
    try:
        source.push(seq, await asyncio.to_thread(decode_jpeg, data), elapsed_ms, "HTTP")
    except (ValueError, OSError, cv2.error):
        raise HTTPException(422, "摄像头帧无效，请重新开启")
    return {"ok": True, "overlay": source.overlay} if compact else {"ok": True}


@app.post("/api/camera/stop")
async def camera_stop(request: Request):
    _camera(request).release()
    return {"ok": True}


@app.post("/api/import")
async def import_video(request: Request, name: str, driver_id: Optional[str] = None):
    suffix = Path(name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(415, "请选择 MP4、MOV、AVI、MKV 或 WebM 视频")
    path = Path(_uploads.name) / f"{uuid.uuid4().hex}{suffix}"
    try:
        with path.open("wb") as file:
            async for chunk in request.stream():
                if file.tell() + len(chunk) > 512 * 1024**2:
                    raise HTTPException(413, "视频不能超过 512 MB")
                file.write(chunk)
        def readable():
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
            try:
                return cap.isOpened() and cap.read()[0]
            finally:
                cap.release()
        if not await asyncio.to_thread(readable):
            raise HTTPException(422, "无法解码视频，请尝试 H.264 MP4 文件")
        return await _switch(path, Path(name).name, driver_id)
    except Exception:
        path.unlink(missing_ok=True)
        raise


@app.get("/api/history")
def history(recent: bool = False):
    items = list(_runner.history) if _runner is not None else []
    if recent and items:
        cutoff = items[-1]["t"] - 30
        return [sample for sample in items if sample["t"] >= cutoff]
    return items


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
    if isinstance(_runner.source, BrowserCamera) and action in ("pause", "resume"):
        raise HTTPException(409, "请使用停止摄像头")
    if action == "replay":
        return await _switch(driver_id=body.get("driver_id"))
    elif action == "toggle_driving":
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
                row = {k.strip(): v for k, v in row.items() if k}
                if None in row.values():
                    continue  # partial write during training
                metrics = {
                    "epoch": int(float(row["epoch"])),
                    "mAP50": float(row["metrics/mAP50(B)"]),
                    "mAP50_95": float(row["metrics/mAP50-95(B)"]),
                    "precision": float(row["metrics/precision(B)"]),
                    "recall": float(row["metrics/recall(B)"]),
                }
                for split in ("train", "val"):
                    for loss in ("box_loss", "cls_loss", "dfl_loss"):
                        if f"{split}/{loss}" in row:
                            key = loss if split == "train" else "val_" + loss
                            metrics[key] = float(row[f"{split}/{loss}"])
                p, r = metrics["precision"], metrics["recall"]
                metrics["f1"] = 2*p*r/(p+r) if p+r else 0
                if all(math.isfinite(v) for v in metrics.values()):
                    rows.append(metrics)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
    if rows and rows[0]["epoch"] == 0:
        for row in rows:
            row["epoch"] += 1
    return rows


@app.get("/api/training")
def training(dataset: str = "smoke"):
    base = ROOT / "data" / "runs"
    if dataset not in ("smoke", "cigdet", "phone", "cup", "bottle"):
        raise HTTPException(400, "未知训练类别")
    out = {"available": False, "dataset": dataset, "runs": {}}
    for name in ("baseline", "aug", "small"):
        path = base / f"{dataset}_{name}" / "results.csv"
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    _source = args.source
    if args.host not in ("localhost", "127.0.0.1", "::1"):
        parser.error("请绑定本机回环地址，跨网访问使用 Tailscale Serve")
    _loop = not args.no_loop

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_graceful_shutdown=6,
                ws_max_size=512 * 1024 + 8, ws_max_queue=2, ws_per_message_deflate=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
