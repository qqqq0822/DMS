"""Quick environment check for the DMS demo."""

import sys

import cv2
import mediapipe
import numpy
import scipy

print("python", sys.version.split()[0])
print("cv2", cv2.__version__)
print("mediapipe", mediapipe.__version__)
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("has_solutions", hasattr(mediapipe, "solutions"))
if hasattr(mediapipe, "solutions"):
    print("has_face_mesh", hasattr(mediapipe.solutions, "face_mesh"))
    print("has_hands", hasattr(mediapipe.solutions, "hands"))
