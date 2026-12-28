"""Run the user's two-gesture recording through DMS and check event timing."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CFG
from runner import DMSRunner


def main():
    source = ROOT.parent / "test1.mp4"
    dest = ROOT / "data" / "output" / "test1"
    dest.mkdir(parents=True, exist_ok=True)
    with patch.dict(CFG["output"], video=str(dest / "annotated.mp4"),
                    events_dir=str(dest), snapshots_dir=str(dest)):
        runner = DMSRunner(source=str(source), loop=False, realtime=False, beep=False)
    segments = []
    other = set()
    valid_frames = 0
    try:
        while (step := runner.step()) is not None:
            state = step.state
            vitals = state["vitals"]
            valid_frames += int(vitals["valid"])
            if step.idx in (89, 150, 180, 210):
                print("rPPG", step.t, len(runner.rppg.buffer), vitals)
            if step.idx == 89:
                assert len(runner.rppg.buffer) == 90, "calibration interrupted rPPG"
            top = state["alerts"]["top"]
            label = top["key"] if top else ""
            if label and label not in ("smoking", "phone"):
                other.add(label)
            if not segments or segments[-1][0] != label:
                segments.append([label, step.t, step.t])
            segments[-1][2] = step.t
        print(runner.width, runner.height, runner.frame_no, segments, list(runner.events))
        print(runner.out_video, runner.log_path)
        assert runner.frame_no == 239 and not other
        print("rPPG valid frames", valid_frames)
        assert valid_frames > 0 and vitals["last_estimate"] is not None
        assert abs(runner.width / runner.height - 9 / 16) < .005
        assert [s[0] for s in segments] == ["", "smoking", "", "phone", ""]
        _, smoke, _, call, _ = segments
        assert 0.25 <= smoke[1] <= 1.25 and 2.6 <= smoke[2] <= 3.6, smoke
        assert 5.25 <= call[1] <= 6.5 and 6.85 <= call[2] <= 7.65, call
        assert [e["message"] for e in reversed(runner.events)] == ["疑似抽烟", "打电话"]
    finally:
        runner.close()


if __name__ == "__main__":
    main()
