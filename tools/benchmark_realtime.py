"""Measure the paced runner and verify that recording preserves every frame."""
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner import DMSRunner


def measure(clip):
    with tempfile.TemporaryDirectory() as tmp:
        video = str(Path(tmp) / "out.mp4")
        start = perf_counter()
        r = DMSRunner(source=clip, output=video, record_dir=Path(tmp),
                      realtime=True, loop=False, beep=False)
        times = []
        begin = perf_counter()
        try:
            while r.step() is not None:
                times.append(r.processing_ms)
            elapsed = perf_counter() - begin
        finally:
            r.close()
        assert times, "No frames decoded"
        cap = cv2.VideoCapture(video)
        try:
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(times), "Frame count mismatch"
        finally:
            cap.release()
        nominal = len(times) / r.source.fps
        work = np.asarray(times)
        print(f"{clip} | {len(times)} frames | init {begin-start:.2f}s | "
              f"play {elapsed:.3f}/{nominal:.3f}s | {len(times)/elapsed:.2f} fps | "
              f"excluding pacing {1000/work.mean():.2f} fps | "
              f"p95 {np.percentile(work, 95):.1f}ms | max {work.max():.1f}ms")
        print("Alerts", [(e["t"], e["key"], e["level"]) for e in reversed(r.events)])


if __name__ == "__main__":
    for filename in sys.argv[1:] or ["../test1.mp4", "data/demo_scenario.mp4"]:
        measure(filename)
