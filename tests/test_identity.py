"""Temporary enrollment only. Use the project's synthetic portrait demo."""
import asyncio
import base64
import json
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web_app as web
from dms_io.drivers import DriverStore
from perception.identity import DriverLock, match


def test_driver_lock():
    image = np.zeros((300, 600, 3), dtype=np.uint8)
    image[:, 300:] = 255
    driver = np.array([[380, 100], [465, 190]])
    bystander = np.array([[30, 15], [250, 240]])
    reference = np.array([1., 0.], dtype="<f4")

    class Matcher:
        def feature(self, crop):
            return reference if crop.mean() > 128 else -reference

    lock = DriverLock(Matcher(), reference.tobytes())
    assert lock.select(image, [driver], 0.) is driver
    assert lock.select(image, [bystander, driver], .1) is driver
    assert lock.select(image, [driver, bystander], .2) is driver
    assert lock.select(image, [bystander], .3) is None
    assert lock.select(image, [], .4) is None
    assert lock.select(image, [driver], .5) is driver
    assert lock.select(image, [driver, driver.copy()], .6) is None
    assert lock.select(image, [bystander], 2.) is None


async def verify(tmp):
    web._generate_trip = lambda log: None
    web.drivers = DriverStore(tmp)
    class Photo:
        def __init__(self, image):
            self.image = image
        async def stream(self):
            yield json.dumps({"name":"Capture", "image":base64.b64encode(self.image).decode()}).encode()
    try:
        await web.register_capture(Photo(b"invalid"))
    except web.HTTPException as exc:
        assert exc.status_code == 422
    else:
        raise AssertionError("Invalid photo registered")
    assert not web.drivers.profiles()
    photo = Photo((ROOT / "data/portrait.jpg").read_bytes())
    captured = await web.register_capture(photo)
    assert captured["enrolled"] and captured["id"] in web.drivers.templates()
    try:
        await web.register_capture(photo)
    except web.HTTPException as exc:
        assert exc.status_code == 409
    else:
        raise AssertionError("Duplicate registration")
    assert len(web.drivers.profiles()) == 1
    await web.delete_driver(captured["id"])
    demo = web.drivers.register("Demo")
    other = web.drivers.register("Other")
    sample = web.matcher.enroll((ROOT / "data/portrait.jpg").read_bytes())
    class Capture:
        headers = {"if-none-match": "*"}

        async def stream(self):
            yield (ROOT / "data/portrait.jpg").read_bytes()

    assert await web.enroll_face(demo["id"], Capture()) == {"ok": True}
    try:
        await web.enroll_face(demo["id"], Capture())
    except web.HTTPException as exc:
        assert exc.status_code == 412
    else:
        raise AssertionError("duplicate capture accepted")
    assert not web.drivers.add_face(demo["id"], b"replacement")
    assert web.drivers.templates()[demo["id"]] == sample
    assert web.list_drivers()[0]["enrolled"]
    enrolled = DriverStore(tmp).templates()
    assert web.matcher.identify(ROOT / "data/demo.mp4", enrolled)[0] == demo["id"]
    vec = np.frombuffer(sample, dtype="<f4")
    assert match([vec] * 6, {"a":sample, "b":sample}) is None
    assert match([-vec] * 6, enrolled) is None
    assert match([vec] * 2, enrolled) is None
    assert web.matcher.identify(ROOT / "data/cigdet_demo.mp4", enrolled)[0] is None
    try:
        web.matcher.enroll(b"invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("bad input accepted")
    print("photo, known, unknown, tie and invalid image tests passed")
    web._source = str(ROOT / "data/demo.mp4")
    web.ROOT = Path(tmp)
    web._loop = False
    worker = threading.Thread(target=web._run_loop, daemon=True)
    worker.start()
    try:
        await asyncio.wait_for(web._switch(driver_id="auto"), 60)
        assert web.state()["driver"] == demo
        assert len(web.driver_runs(demo["id"])) == 1
        assert not web.driver_runs(other["id"])
        web.remove_face(demo["id"])
        assert not web.drivers.templates()
        await asyncio.wait_for(web._switch(driver_id="auto"), 30)
        assert web.state()["driver"] is None
        assert len(web.driver_runs(demo["id"])) == 1
        print("automatic ownership and guest fallback passed")
    finally:
        web._stop = True
        worker.join(5)
        if web._runner:
            web._runner.close()


if __name__ == "__main__":
    test_driver_lock()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(verify(tmp))
