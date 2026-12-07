"""Diagnose solvePnP head-pose decomposition on a still portrait."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from perception.face import FaceAnalyzer, IMAGE_IDS, MODEL_POINTS  # noqa: E402


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "portrait.jpg"
    img = cv2.imread(str(path))
    fa = FaceAnalyzer()
    r = fa.process(img)
    if not r.detected:
        print("no face")
        return 1

    h, w = img.shape[:2]
    image_points = r.landmarks[IMAGE_IDS].astype(np.float64)
    focal = float(max(w, h))
    camera = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]])
    dist = np.zeros((4, 1))
    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    print("ok", ok)
    print("image_points", np.round(image_points, 1).tolist())
    print("rvec", np.round(rvec.ravel(), 4).tolist())
    print("tvec", np.round(tvec.ravel(), 2).tolist())
    rot, _ = cv2.Rodrigues(rvec)
    print("R")
    print(np.round(rot, 3))

    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    pitch = math.degrees(math.atan2(-rot[2, 0], sy))
    yaw = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    roll = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    print("mine (pitch,yaw,roll)", round(pitch, 2), round(yaw, 2), round(roll, 2))

    x = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    y = math.degrees(math.atan2(-rot[2, 0], sy))
    z = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    print("alt (x,y,z)", round(x, 2), round(y, 2), round(z, 2))

    # Remove the model's y-up / z-back convention: R @ diag(1, -1, -1).
    rot_face = rot @ np.diag([1.0, -1.0, -1.0])
    print("R_face")
    print(np.round(rot_face, 3))
    print(
        "R_face scipy xyz",
        np.round(Rotation.from_matrix(rot_face).as_euler("xyz", degrees=True), 2).tolist(),
    )

    euler = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
    print("scipy xyz", np.round(euler, 2).tolist())
    euler_zyx = Rotation.from_matrix(rot).as_euler("zyx", degrees=True)
    print("scipy zyx", np.round(euler_zyx, 2).tolist())

    try:
        decomp = cv2.RQDecomp3x3(rot)
        print("RQDecomp3x3 n=", len(decomp), [np.round(d, 2).tolist() if hasattr(d, "tolist") else d for d in decomp])
    except Exception as exc:
        print("RQDecomp failed", exc)
    fa.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
