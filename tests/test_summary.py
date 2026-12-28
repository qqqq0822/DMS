"""Offline summary scoping, episode merging, privacy and hallucination guardrails."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dms_io.drivers import DriverStore
from logic.summary import summarize, public_facts, _violations


def test_summary():
    with TemporaryDirectory() as tmp:
        store = DriverStore(tmp)
        a = store.register("alice")["id"]
        b = store.register("bob")["id"]
        store.begin(a, "one", "private.mp4", False)
        assert store.completed_log(a, "one") is None
        store.finish("one")
        assert store.completed_log(b, "one") is None
        log = store.completed_log(a, "one")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("time_sec,event,level,message,evidence\n", encoding="utf8")

        payload, meta = public_facts(log, duration=60)
        assert payload["风险概况"] == "全程未触发主告警"
        assert meta["has_alerts"] is False

        # 13 phone switch rows within 13 seconds merge into ONE episode, not 13.
        with log.open("a", encoding="utf8") as out:
            for t in range(13):
                out.write(f"{t},phone,{1 if t < 5 else 2},打电话,private evidence 手机 True | 持续 0.8s\n")
            out.write("20,fatigue,1,轻度疲劳,EAR 0.22 | PERCLOS 15% | 闭眼 0.4s | 指数 10\n")
            out.write("100,phone,1,打电话,private evidence\n")

        ok_text = (
            "总体情况：本次监测约120秒，驾驶员多次出现手机使用行为，达到L2警告级别，另有短暂疲劳迹象。\n"
            "重点时段：约0秒至12秒的手机使用持续约12秒，手部离开方向盘，遇紧急路况难以及时转向避让。\n"
            "驾驶建议：行车中请勿手持使用手机，提前到安全区域停车处理事务，途中感到困倦时及时停车休息。"
        )
        with patch("logic.summary.infer", return_value={"summary": ok_text}) as model:
            result = summarize(log, log.parent / "summary", duration=120)
            assert result["counts"] == {"打电话": 14, "轻度疲劳": 1}
            assert len(result["episodes"]) == 3
            stats = {s["label"]: s for s in result["stats"]}
            assert stats["手机使用/通话"]["episodes"] == 2
            assert stats["手机使用/通话"]["max_level"] == 2
            assert summarize(log, log.parent / "summary", duration=120) == result
            model.assert_called_once()
            sent = model.call_args.args[0]
            assert "private" not in sent and "alice" not in sent
            assert "PERCLOS" in sent

        # Hallucination guardrail: smoking-only input must never mention phone/cheek advice.
        smoke_log = log.parent / "smoke.csv"
        smoke_log.write_text(
            "time_sec,event,level,message,evidence\n1.0,smoking,1,疑似抽烟,香烟 True\n", encoding="utf8")
        good = ("总体情况：本次驾驶中驾驶员出现吸烟动作，行车中吸烟属于危险驾驶习惯。\n"
                "重点时段：约1秒处的吸烟行为虽持续较短，但单手握烟会影响车辆操控。\n"
                "驾驶建议：行车过程中请勿吸烟，有吸烟需求时请先将车辆停靠至安全区域。")
        bad = "有疑似抽烟，建议检查手指与嘴的距离，同时确认手机是否贴在耳边。"
        meta_bad = ("总体情况：系统提示疲劳1个时段。\n重点时段：约1秒处。\n复核建议：建议回放核对排除误报。")
        with patch("logic.summary.infer", side_effect=[{"summary": meta_bad}, {"summary": good}]) as model:
            res = summarize(smoke_log, smoke_log.parent / "summary_meta_retry")
            assert res["summary"] == good
            assert model.call_count == 2
            assert "驾驶安全教练" in model.call_args_list[1].args[0]
        with patch("logic.summary.infer", side_effect=[{"summary": bad}, {"summary": good}]) as model:
            res = summarize(smoke_log, smoke_log.parent / "summary_smoke")
            assert res["summary"] == good
            assert model.call_count == 2
            assert "修改要求" in model.call_args_list[1].args[0]

        # Both model attempts bad -> deterministic fallback has no forbidden keywords.
        with patch("logic.summary.infer", return_value={"summary": bad}):
            res2 = summarize(smoke_log, smoke_log.parent / "summary_fb", duration=10)
            assert _violations(res2["summary"], {"smoking"}, True) == []
            assert "驾驶建议：" in res2["summary"]

        # Empty log fallback never invents specific actions.
        empty_log = log.parent / "empty.csv"
        empty_log.write_text("time_sec,event,level,message,evidence\n", encoding="utf8")
        with patch("logic.summary.infer", return_value={"summary": "未告警，请检查手指与嘴的距离以及手机是否贴耳。"}):
            res3 = summarize(empty_log, empty_log.parent / "summary_empty", duration=30)
            assert _violations(res3["summary"], set(), False) == []
            assert "驾驶建议：" in res3["summary"]

    # Trip logs keep evidence and durations.
    with TemporaryDirectory() as tmp:
        store = DriverStore(tmp)
        d = store.register("carol")["id"]
        store.begin(d, "r1", "v.mp4", False)
        store.finish("r1")
        seg = store.completed_log(d, "r1")
        seg.parent.mkdir(parents=True, exist_ok=True)
        seg.write_text("time_sec,event,level,message,evidence\n2.5,fatigue,2,疲劳警告,闭眼 2.0s\n", encoding="utf8")
        trip_log = store.finish_trip("trip1", "2026-12-25T00:00:00", 42.5, [("r1", seg)], "v.mp4")
        text = trip_log.read_text(encoding="utf8")
        assert "闭眼 2.0s" in text
        assert store.trip_duration("trip1") == 42.5


if __name__ == "__main__":
    test_summary()
    print("summary tests passed")
