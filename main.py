"""DMS demo entry point.

Run from the project directory:
    python main.py --source data/demo.mp4 --no-show
or, with a display:
    python main.py --source data/demo.mp4 --show

Keys (when --show is used):
    q / Esc  quit
    d        toggle driving / parked
    a        acknowledge an emergency alarm
    c        start 3-second eye-baseline calibration
"""

from __future__ import annotations

import argparse
import cv2
from runner import DMSRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DMS local demo")
    parser.add_argument("--source", default=None, help="camera index, video path or RTSP URL")
    parser.add_argument("--output", default=None, help="annotated output video path")
    parser.add_argument("--show", dest="show", action="store_true", help="show a live window")
    parser.add_argument("--no-show", dest="show", action="store_false", help="write video only")
    parser.set_defaults(show=False)
    parser.add_argument("--no-loop", action="store_true", help="do not loop video files")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--start-parked", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        runner = DMSRunner(source=args.source, output=args.output, width=args.width,
                           height=args.height, loop=not args.no_loop,
                           start_parked=args.start_parked, realtime=False)
    except RuntimeError as exc:
        print(f"[error] {exc}")
        return 1

    show = args.show
    try:
        while not args.max_frames or runner.frame_no < args.max_frames:
            result = runner.step()
            if result is None:
                break
            if show:
                try:
                    cv2.imshow("DMS Demo", result.frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error:
                    print("[dms] 无法打开窗口，继续写入视频")
                    show = False
                    continue
                if key in (27, ord("q")):
                    break
                if key == ord("d"):
                    runner.toggle_driving()
                    print(f"[demo] driving={runner.driving}")
                elif key == ord("a"):
                    runner.acknowledge()
                elif key == ord("c"):
                    runner.calibrate()
    except KeyboardInterrupt:
        print("\n[dms] interrupted")
    finally:
        runner.close()
        if show:
            cv2.destroyAllWindows()

    print(f"[dms] frames={runner.frame_no}, events={dict(runner.event_counts)}")
    print(f"[dms] event log: {runner.log_path}")
    print(f"[dms] annotated video: {runner.out_video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
