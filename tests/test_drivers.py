"""Web profile isolation test using a temporary store and the local test1 clip."""
import asyncio
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import web_app as web
from dms_io.drivers import DriverStore
from fastapi import HTTPException


async def verify(tmp):
    web._generate_trip = lambda log: None
    web.drivers = DriverStore(tmp)
    a, b = [web.register_driver({"name": n}) for n in ("Driver A", "Driver B")]
    assert a["id"] != b["id"]
    for name, code in [("  ", 422), (" driver A ", 409)]:
        try:
            web.register_driver({"name": name})
        except HTTPException as exc:
            assert exc.status_code == code
        else:
            raise AssertionError(name)
    assert DriverStore(tmp).profiles() == [a, b]
    extra = web.register_driver({"name":"Temporary"})
    web.drivers.set_face(extra["id"], b"test")
    assert await web.delete_driver(extra["id"]) == {"ok": True}
    assert not web.drivers.templates()
    assert web.drivers.profiles() == [a, b]
    try:
        await web.delete_driver(extra["id"])
    except HTTPException as exc:
        assert exc.status_code == 404
    else:
        raise AssertionError("Missing profile accepted")
    try:
        await web._switch(driver_id="unknown")
    except HTTPException as exc:
        assert exc.status_code == 404
    else:
        raise AssertionError("Invalid ID accepted")

    clip = ROOT.parent / "test1.mp4"
    if not clip.exists():
        print("test1.mp4 unavailable; replay skipped")
        return
    web._source = str(clip)
    web._loop = False
    web.ROOT = Path(tmp)
    worker = threading.Thread(target=web._run_loop, daemon=True)
    worker.start()
    try:
        await asyncio.wait_for(web._switch(driver_id=a["id"]), 60)
        for _ in range(300):
            if web.state()["ended"]:
                break
            await asyncio.sleep(.1)
        assert web.state()["driver"] == a
        first, = web.driver_runs(a["id"])
        assert first["completed"] and first["replay"]
        assert [e["event"] for e in first["events"]] == ["smoking", "phone"]
        assert not web.driver_runs(b["id"])
        await asyncio.wait_for(web._switch(driver_id=b["id"]), 30)
        assert web.state()["driver"] == b
        assert web.driver_runs(b["id"])[0]["id"] != first["id"]
        assert DriverStore(tmp).history(a["id"]) == [first]
        try:
            await web.delete_driver(b["id"])
        except HTTPException as exc:
            assert exc.status_code == 409
        else:
            raise AssertionError("Active profile deleted")
        log = web.drivers.completed_log(a["id"], first["id"])
        await web.delete_driver(a["id"])
        assert log.exists() and not web.drivers.history(a["id"])
        assert web.drivers.profiles() == [b]
        assert web.register_driver({"name":a["name"]})["id"] != a["id"]
    finally:
        web._stop = True
        worker.join(5)
        if web._runner:
            web._runner.close()


def test_trip_grouping_and_recovery():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        store = DriverStore(tmp)
        a = store.register("甲")
        b = store.register("乙")

        def seg(run_id, owner, rows):
            p = tmp / owner / run_id / "events.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("time_sec,event,level,message,evidence\n" +
                         "".join(f"{t},{ev},1,{m},\n" for t, ev, m in rows), encoding="utf8")
            return run_id, p

        # One continuous drive split into 3 identity segments: appears ONCE per participant.
        s1 = seg("r1", a["id"], [(2, "fatigue", "轻度疲劳")])
        s2 = seg("r2", b["id"], [(20, "smoking", "疑似抽烟")])
        s3 = seg("r3", a["id"], [(40, "phone", "玩手机")])
        for rid, did in (("r1", a["id"]), ("r2", b["id"]), ("r3", a["id"])):
            store.begin(did, rid, "浏览器摄像头", False)
        log = store.finish_trip("trip-multi", "2026-12-26T06:00:00+00:00", 55.5,
                                [s1, s2, s3], "浏览器摄像头", completed=True)
        ha = store.history(a["id"])
        assert len(ha) == 1, ha
        assert ha[0]["trip_id"] == "trip-multi" and ha[0]["completed"] == 1
        assert ha[0]["duration"] == 55.5 and len(ha[0]["events"]) == 3
        assert len(store.history(b["id"])) == 1
        assert log.is_file() and store.completed_log(a["id"], "trip-multi") == log

        # Orphan runs left by a process kill are recovered into archived trips exactly once.
        store.begin(a["id"], "orphan1", "浏览器摄像头", False)
        seg("orphan1", a["id"], [(5, "phone", "玩手机"), (95, "fatigue", "疲劳警告")])
        store2 = DriverStore(tmp)
        store3 = DriverStore(tmp)
        ha2 = store3.history(a["id"])
        assert len(ha2) == 2, ha2  # one normal trip + one recovered orphan trip
        orphan = next(t for t in ha2 if t["started"] != "2026-12-26T06:00:00+00:00")
        assert orphan["completed"] == 0 and orphan["duration"] >= 95
        assert [e["message"] for e in orphan["events"]] == ["玩手机", "疲劳警告"]
        assert store2.trip_log(orphan["id"]).is_file()

        # Adjacent sessions must not be joined by recovery. One interrupted
        # session with two identity segments must still produce one archive.
        c = store3.register("丙")["id"]
        started = orphan["started"]
        for rid, uid, t in (("s4", c, 2), ("s5", b["id"], 4)):
            store3.begin(uid, rid, "浏览器摄像头", False,
                         trip_id="adjacent", trip_started=started)
            seg(rid, uid, [(t, "phone", rid)])
        store3.begin(c, "s6", "浏览器摄像头", False, trip_id="separate", trip_started=started)
        seg("s6", c, [(1, "phone", "s6")])
        restored = DriverStore(tmp)
        sessions = {r["id"]: r for r in restored.history(c)}
        assert set(sessions) == {"adjacent", "separate"}
        assert [e["message"] for e in sessions["adjacent"]["events"]] == ["s4", "s5"]
        assert sessions["separate"]["events"][0]["message"] == "s6"
        assert len(restored.history(a["id"])) == 2
        assert {r["id"] for r in restored.history(b["id"])} == {"trip-multi", "adjacent"}
        assert len(DriverStore(tmp).history(c)) == 2

        # Duplicate callbacks are harmless and a foreign segment cannot
        # overwrite another trip's event log or owner links.
        single = seg("s7", c, [(2, "phone", "one event")])
        restored.begin(c, "s7", "浏览器摄像头", False, trip_id="new", trip_started=started)
        restored.finish_trip("new", started, 8, [single, single], "浏览器摄像头")
        before = restored.trip_log("new").read_bytes()
        try:
            restored.finish_trip("new", started, 8, [single, s1], "浏览器摄像头")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted another trip's segment")
        assert restored.trip_log("new").read_bytes() == before
        saved = next(r for r in restored.history(c) if r["id"] == "new")
        assert saved["segments"] == 1 and len(saved["events"]) == 1
        assert not restored.completed_log(a["id"], "new")


async def test_rename_driver():
    from types import SimpleNamespace
    previous = web.drivers, web._runner
    try:
        with tempfile.TemporaryDirectory() as tmp:
            store = web.drivers = DriverStore(tmp)
            owner = store.register("Alice", b"face")
            other = store.register("Bob")
            uid = owner["id"]
            store.finish_trip("trip", "2026-01-01T00:00:00+00:00", 8, [], "test", driver_ids={uid})
            web._runner = SimpleNamespace(driver=owner.copy())
            for key, name, code in [(uid, " bob ", 409), (uid, "   ", 422), (uid, "a"*33, 422),
                                    (uid, None, 422), ("missing", "unknown", 404)]:
                try:
                    await web.rename_driver(key, {"name": name})
                except HTTPException as exc:
                    assert exc.status_code == code
                else:
                    raise AssertionError(name)
            assert store.find(uid) == owner == web._runner.driver
            changed = await web.rename_driver(uid, {"name": "  小李  "})
            assert changed == web._runner.driver == {"id": uid, "name": "小李"}
            await web.rename_driver(other["id"], {"name": "BOB"})
            reopened = DriverStore(tmp)
            assert reopened.find(uid) == changed == web._runner.driver
            assert reopened.templates()[uid] == b"face"
            assert reopened.history(uid)[0]["trip_id"] == "trip"
    finally:
        web.drivers, web._runner = previous


def test_single_camera_record():
    from types import SimpleNamespace
    previous = web.drivers, web._runner, web._ended
    try:
        with tempfile.TemporaryDirectory() as tmp:
            store = web.drivers = DriverStore(tmp)
            uid = store.register("A")["id"]
            name = "浏览器摄像头"
            store.begin(uid, "preview", name, False)
            runner = web._runner = SimpleNamespace(
                source=object.__new__(web.BrowserCamera), logger=SimpleNamespace(close=lambda: None),
                user_session=True, trip_saved=False, last_t=0, trip_id="empty", trip_drivers={uid},
                segments=[("preview", Path(tmp)/"preview.csv")])
            assert web._finalize_trip(runner, name) is None
            assert not DriverStore(tmp).trips()
            start = store.segment_history(uid)[0]["started"]
            store.finish_trip("legacy-empty", start, 0, [], name, driver_ids={uid})
            store.finish_trip("guest", start, 9, [], name)
            assert not DriverStore(tmp).history(uid)
            runner.trip_started, runner.trip_id = start, "real"
            runner.last_t, runner.trip_saved, web._ended = 9, False, False
            assert web.driver_runs(uid)[0]["ongoing"]
            from unittest.mock import patch
            with patch.object(store, "finish_trip", side_effect=OSError("test write failure")):
                assert web._finalize_trip(runner, name) is None
                assert not runner.trip_saved
            assert web._finalize_trip(runner, name)
            assert web._finalize_trip(runner, name) is None
            # The archive is visible just before the worker sets _ended.
            assert [r["id"] for r in web.driver_runs(uid)] == ["real"]
            assert {r["id"] for r in store.trips()} == {"real", "guest"}
    finally:
        web.drivers, web._runner, web._ended = previous


def test_delete_record():
    from types import SimpleNamespace
    previous = web.drivers, web._runner, web._ended
    try:
        with tempfile.TemporaryDirectory() as tmp:
            store = web.drivers = DriverStore(tmp)
            a, b = [store.register(name, b"face")["id"] for name in ("A", "B")]
            web._runner = SimpleNamespace(run_id="live", trip_id="active")
            web._ended = False
            for tid, owners in (("shared", {a,b}), ("personal", {b})):
                store.finish_trip(tid, "2026-01-01T00:00:00+00:00", 8, [], "test",
                                  completed=False, driver_ids=owners)
            assert web.delete_record(a, "shared") == {"ok": True}
            for tid, status in (("shared", 404), ("personal", 404), ("live", 409), ("active", 409)):
                try:
                    web.delete_record(a, tid)
                except HTTPException as exc:
                    assert exc.status_code == status
                else:
                    raise AssertionError(tid)
            assert not store.history(a) and len(store.history(b)) == 2
            assert web.delete_record(b, "shared") == {"ok": True}
            reopened = DriverStore(tmp)
            assert [t["id"] for t in reopened.trips()] == ["personal"]
            assert not reopened.trip_log("shared")
            assert reopened.templates() == {a: b"face", b: b"face"}
            for tid, owners in (("solo", {a}), ("joint", {a, b})):
                store.finish_trip(tid, "2026-01-02T00:00:00+00:00", 5, [], "test",
                                  driver_ids=owners)
            for ids, status in (([], 422), (["solo"]*2, 422), (["solo", "active"], 409),
                                (["solo", "personal"], 404), (["solo", "missing"], 404)):
                try:
                    web.delete_records(a, {"trip_ids": ids})
                except HTTPException as exc:
                    assert exc.status_code == status
                else:
                    raise AssertionError(ids)
                assert len(store.history(a)) == 2
            assert web.delete_records(a, {"trip_ids": ["solo", "joint"]})["deleted"] == 2
            reopened = DriverStore(tmp)
            assert not reopened.history(a)
            assert {r["id"] for r in reopened.history(b)} == {"joint", "personal"}
            assert not reopened.trip_log("solo")
    finally:
        web.drivers, web._runner, web._ended = previous


if __name__ == "__main__":
    test_single_camera_record()
    asyncio.run(test_rename_driver())
    test_delete_record()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(verify(tmp))
    test_trip_grouping_and_recovery()
    print("driver tests passed")
