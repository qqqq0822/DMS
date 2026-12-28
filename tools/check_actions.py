"""Replay local clips through the full runner without overwriting demo outputs."""
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CFG
from runner import DMSRunner


def replay(path):
    with TemporaryDirectory() as tmp:
        CFG["output"].update(video=f"{tmp}/video.mp4", events_dir=tmp, snapshots_dir=tmp)
        runner = DMSRunner(source=path, loop=False, realtime=False, beep=False)
        counts = Counter()
        start = perf_counter()
        try:
            while (step := runner.step()) is not None:
                state = step.state
                counts["face"] += int(state["face"]["detected"])
                counts["shoulders"] += int(runner.pose_analyzer.last.shoulder_tilt is not None)
                counts["fatigue2+"] += int(state["fatigue"]["level"] >= 2)
                counts["emergency"] += int(state["emergency"]["level"] > 0)
                if state["behavior"]["message"]:
                    counts[state["behavior"]["message"]] += 1
            assert runner.frame_no, path
            print(path, runner.frame_no, "frames", dict(counts),
                  round(runner.frame_no / (perf_counter() - start), 1), "fps")
        finally:
            runner.close()


if __name__ == "__main__":
    for source in sys.argv[1:] or ["data/demo_scenario.mp4", "data/cigdet_demo.mp4"]:
        replay(source)
