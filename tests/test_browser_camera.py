"""Exercise browser frame transport without opening a physical webcam."""
import asyncio
import base64
import json
import tempfile
import socket
import struct
import time
from fractions import Fraction
import av
import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed
import threading
import sys
from pathlib import Path
from types import SimpleNamespace
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web_app as web
from dms_io.drivers import DriverStore
from dms_io.browser_camera import BrowserCamera, decode_jpeg


def request(data, token=""):
    async def stream():
        yield data
    return SimpleNamespace(headers={"content-type":"application/json", "x-camera-token":token}, stream=stream)


async def verify_stream(token, frames):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = "127.0.0.1:" + str(sock.getsockname()[1])
        server = uvicorn.Server(uvicorn.Config(web.app, lifespan="off", log_level="error"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("test server unavailable")
                await asyncio.sleep(.02)
            def client():
                return connect("ws://" + addr + "/api/camera/stream?overlay=1", origin="http://" + addr)
            async with client() as ws:
                await ws.send("invalid")
                try:
                    await ws.recv()
                except ConnectionClosed as exc:
                    assert exc.rcvd.code == 1008
                else:
                    raise AssertionError("invalid stream token accepted")
            async with client() as ws:
                await ws.send(token)
                assert await ws.recv() == "ready"
                web._runner.source.remote = True
                enc = av.CodecContext.create("libvpx","w")
                enc.width, enc.height = web._runner.source.width, web._runner.source.height
                enc.pix_fmt, enc.time_base, enc.bit_rate = "yuv420p", Fraction(1,20), 360000
                enc.options = {"deadline":"realtime","lag-in-frames":"0"}
                enc.open()
                start = time.monotonic()
                idx = web.state()["idx"]
                sent = returned = marks = 0
                async def receive():
                    nonlocal returned, marks
                    for i in range(80):
                        reply = await asyncio.wait_for(ws.recv(), 4)
                        returned += len(reply)
                        data = json.loads(reply)
                        if isinstance(data, dict):
                            assert data["overlay"]["seq"] <= data["ack"]
                            marks += 1
                            data = data["ack"]
                        assert data == i+100
                        await asyncio.sleep(max(0,start+.55+i*.05-time.monotonic()))
                reader = asyncio.create_task(receive())
                for i in range(80):
                    seq = 100 + i
                    img = av.VideoFrame.from_ndarray(decode_jpeg(frames[i % len(frames)]),format="bgr24")
                    img.pts = i
                    packet, = enc.encode(img)
                    sent += packet.size
                    await ws.send(struct.pack("!II",seq | 0x80000000,1000+i*50) + bytes(packet))
                    await asyncio.sleep(max(0, start+(i+1)*.05-time.monotonic()))
                fps = (web.state()["idx"]-idx)/(time.monotonic()-start)
                print(f"Registered camera loopback: {fps:.1f} processed FPS", flush=True)
                await reader
                print(f"VP8 {sent} bytes, overlays {returned} bytes, {marks} updates",flush=True)
                assert marks > 10 and web.state()["transport"] == "VP8"
                assert web.state()["received"]["VP8"] == 80
                assert web.state()["stream_opens"] == 1
                reply = await web.camera_frame(request(frames[0], token), 180, compact=True)
                assert reply["overlay"]["seq"] >= 100
                assert web.state()["transport"] == "HTTP"
                await web.camera_frame(request(frames[1], token), 181, compact=True)
                assert web.state()["received"]["HTTP"] == 14
                assert fps > 3
        finally:
            server.should_exit = True
            await task


async def run(tmp):
    generated = []
    web._generate_trip = generated.append
    web.ROOT = Path(tmp)
    web.drivers = DriverStore(Path(tmp) / "profiles")
    web._source = str(ROOT / "data/demo.mp4")
    web._loop = False
    user = web.drivers.register("Demo")
    web.drivers.set_face(user["id"], web.matcher.enroll((ROOT / "data/portrait.jpg").read_bytes()))
    cap = cv2.VideoCapture(web._source)
    frames = [cv2.imencode(".jpg", cap.read()[1])[1].tobytes() for _ in range(12)]
    cap.release()
    body = json.dumps([base64.b64encode(f).decode() for f in frames[:4]]).encode()
    feed = BrowserCamera([decode_jpeg(frames[0])])
    feed.read()
    feed.push(3, decode_jpeg(frames[3]))
    feed.push(2, decode_jpeg(frames[2]))
    assert feed.sequence == 3
    feed.read()
    feed.timeout = 0
    assert feed.read()[0] is None and feed.stopped

    worker = threading.Thread(target=web._run_loop, daemon=True)
    worker.start()
    try:
        token = (await asyncio.wait_for(web.camera_start(request(body), "auto"),60))["token"]
        assert web.state()["browser_camera"] and web.state()["driver"] == user
        try:
            await web.camera_frame(request(frames[0],"wrong"), 1)
        except web.HTTPException as e:
            assert e.status_code == 409
        else:
            raise AssertionError("invalid session accepted")
        for i, frame in enumerate(frames):
            await web.camera_frame(request(frame,token),i+1)
            await asyncio.sleep(.05)
        assert web._runner.latest_jpeg and web.state()["idx"] >= 5
        await verify_stream(token, frames)
        runner = web._runner
        lock = runner.face_analyzer.driver_lock
        import numpy as np
        second = web.drivers.register("Second")
        vec = np.eye(1,128,dtype="<f4")[0]
        web.drivers.set_face(second["id"], vec.tobytes())
        face = np.array([[120.,80.],[320.,300.]])
        rear = np.array([[20.,10.],[90.,100.]])
        frame = decode_jpeg(frames[0])
        from types import SimpleNamespace
        lock.matcher = SimpleNamespace(feature=lambda image: vec)
        lock.anchor = None
        for i in range(3):
            result = lock.select(frame,[rear,face],10+i*.26)
        assert result is face and runner.driver == second
        assert not web.driver_runs(user["id"])[0]["completed"]
        runner.logger.log(10.6,"phone",1,"打电话","")
        first_vec = np.frombuffer(web.drivers.templates()[user["id"]], "<f4")
        lock.matcher = SimpleNamespace(feature=lambda image: first_vec)
        assert lock.select(frame,[rear],11) is None and lock.pending
        assert runner.driver == second
        lock.matcher = SimpleNamespace(feature=lambda image: vec)
        assert lock.select(frame,[face,rear],11.1) is face and runner.driver == second
        lock.matcher = SimpleNamespace(feature=lambda image: first_vec)
        for i in range(4):
            result = lock.select(frame,[rear],11.2+i*.26)
        assert result is rear and runner.driver == user
        lock.matcher = SimpleNamespace(feature=lambda image: -vec)
        for i in range(5):
            result = lock.select(frame,[face],12.3+i*.26)
        assert result is face and lock.unknown and runner.driver is None
        assert not web.driver_runs(second["id"])[0]["completed"]
        assert not generated and not web.trip_history()
        runner.logger.log(13.5,"smoking",1,"疑似抽烟","")
        assert lock.select(frame,[],14) is None and not lock.pending
        print("registered switch, rear rejection, unknown guest and absence passed")
        assert not web._runner.out_video.exists()
        await web.camera_stop(request(b"",token))
        for _ in range(40):
            if web.state()["ended"]:
                break
            await asyncio.sleep(.05)
        assert web.state()["ended"] and web._runner.latest_jpeg is None
        assert web.driver_runs(user["id"])[0]["completed"]
        assert web.driver_runs(second["id"])[0]["completed"]
        assert len(generated) == 1 and len(web.trip_history()) == 1
        text = generated[0].read_text(encoding="utf8")
        assert "打电话" in text and "疑似抽烟" in text
        await asyncio.wait_for(web._switch(),30)
        assert not web.state()["browser_camera"] and web.state()["filename"] == "demo.mp4"
        print("camera detection, identity, stop, timeout and video return passed")
    finally:
        web._stop = True
        worker.join(5)
        if web._runner:
            web._runner.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(run(tmp))
