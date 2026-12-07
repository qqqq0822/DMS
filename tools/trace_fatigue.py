"""Trace per-frame EAR / fatigue state on a video."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402
from logic.fatigue import FatigueEstimator  # noqa: E402
from perception.face import FaceAnalyzer  # noqa: E402
from perception.quality import QualityAnalyzer  # noqa: E402


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "demo_scenario.mp4")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    quality = QualityAnalyzer(CFG["quality"])
    face = FaceAnalyzer()
    cfg = {
        **CFG["eye"],
        "mar_yawn": CFG["mouth"]["mar_yawn"],
        "yawn_min_sec": CFG["mouth"]["yawn_min_sec"],
        "yawn_window_sec": CFG["mouth"]["yawn_window_sec"],
        "suspend_below": CFG["quality"]["suspend_below"],
    }
    est = FatigueEstimator(cfg)

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        q = quality.analyze(frame)
        f = face.process(frame)
        if not f.detected and q.enhanced is not None:
            f = face.process(q.enhanced)
        q2 = quality.refine(frame, f.bbox) if f.detected else q
        s = est.update(t, f, q2)
        if idx % 15 == 0:
            print(
                f"t={t:5.2f} ear={f.ear:.3f} thr={est.ear_threshold:.3f} "
                f"mar={f.mar:.3f} closed={s.closed_duration:4.1f} "
                f"perclos={s.perclos:.2f} level={s.level} "
                f"score={s.score:5.1f} msg={s.message}"
            )
        idx += 1
    cap.release()
    face.close()
    print("frames", idx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
