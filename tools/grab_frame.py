"""Extract one frame from a video to a PNG."""

import sys

import cv2


def main() -> int:
    src, idx, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    print(ok, None if not ok else frame.shape)
    if ok:
        cv2.imwrite(dst, frame)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
