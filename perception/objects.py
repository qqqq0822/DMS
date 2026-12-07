"""YOLO11 object branch.

The branch runs every N frames (objects change slowly, so this saves a lot of
compute). It detects COCO classes that matter for DMS: cell phone, bottle, cup.
Cigarettes are not a COCO class; an optional custom model can be supplied via
config (``objects.custom_model``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

COCO_BOTTLE = 39
COCO_CUP = 41
COCO_PHONE = 67


@dataclass
class DetectedObject:
    cls_id: int
    name: str
    conf: float
    box: tuple  # x1, y1, x2, y2
    center: np.ndarray


@dataclass
class ObjectResult:
    detected: bool = False
    objects: List[DetectedObject] = field(default_factory=list)
    phone: Optional[DetectedObject] = None
    bottle: Optional[DetectedObject] = None
    cup: Optional[DetectedObject] = None
    cigarette: Optional[DetectedObject] = None


class ObjectAnalyzer:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.get("enabled", True))
        self.interval = max(1, int(cfg.get("interval", 5)))
        # Environment override is handy for debugging MediaPipe/CUDA conflicts.
        self.device = os.environ.get("DMS_OBJECT_DEVICE", cfg.get("device", "0"))
        self.model = None
        self.custom_model = None
        self.names: dict = {}
        self.custom_names: dict = {}
        self.last = ObjectResult()

        if not self.enabled:
            return
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - depends on environment
            print(f"[objects] ultralytics unavailable, object branch disabled: {exc}")
            self.enabled = False
            return

        try:
            self.model = YOLO(cfg["model"])
            self.names = dict(self.model.names)
        except Exception as exc:
            print(f"[objects] base model load failed, object branch disabled: {exc}")
            self.enabled = False
            return

        custom_path = os.environ.get(
            "DMS_CUSTOM_MODEL", cfg.get("custom_model", "")
        )
        if custom_path:
            path = Path(custom_path)
            if not path.is_absolute():
                path = Path(__file__).resolve().parent.parent / path
            try:
                self.custom_model = YOLO(str(path))
                self.custom_names = dict(self.custom_model.names)
                print(f"[objects] custom model loaded: {path}")
            except Exception as exc:
                print(f"[objects] custom model load failed (base branch kept): {exc}")
                self.custom_model = None

    def process(self, frame_bgr: np.ndarray, idx: int, face=None) -> ObjectResult:
        if not self.enabled or self.model is None:
            return self.last
        if idx % self.interval != 0:
            return self.last

        objects: List[DetectedObject] = []
        try:
            result = self.model.predict(
                frame_bgr,
                conf=float(self.cfg.get("conf", 0.35)),
                classes=list(self.cfg.get("classes", [])),
                verbose=False,
                device=self.device,
            )[0]
            objects.extend(self._parse(result, self.names))
        except Exception as exc:
            print(f"[objects] inference failed: {exc}")

        if self.custom_model is not None:
            try:
                # SAHI-style ROI: crop and upscale the driver's face + hand
                # region so a small cigarette/smoke plume occupies more pixels.
                custom_frame = frame_bgr
                ox, oy, scale = 0.0, 0.0, 1.0
                if face is not None and getattr(face, "detected", False) and face.bbox:
                    custom_frame, ox, oy, scale = self._face_roi(frame_bgr, face.bbox)
                result = self.custom_model.predict(
                    custom_frame,
                    conf=float(self.cfg.get("custom_conf", 0.35)),
                    verbose=False,
                    device=self.device,
                )[0]
                objects.extend(
                    self._parse(result, self.custom_names, ox, oy, scale)
                )
            except Exception as exc:
                print(f"[objects] custom inference failed: {exc}")

        out = ObjectResult(detected=bool(objects), objects=objects)
        for obj in objects:
            lower = obj.name.lower()
            if "phone" in lower:
                out.phone = obj
            elif "bottle" in lower:
                out.bottle = obj
            elif "cup" in lower:
                out.cup = obj
            elif "cig" in lower or "smok" in lower:
                out.cigarette = obj

        self.last = out
        return out

    @staticmethod
    def _face_roi(frame: np.ndarray, bbox):
        """Crop a generous driver region and upscale it to at least 640 px wide."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        fw, fh = x2 - x1, y2 - y1
        rx1 = int(max(0, x1 - 0.55 * fw))
        rx2 = int(min(w, x2 + 0.55 * fw))
        ry1 = int(max(0, y1 - 0.15 * fh))
        ry2 = int(min(h, y2 + 1.00 * fh))  # include the hand/mouth area below
        if rx2 - rx1 < 32 or ry2 - ry1 < 32:
            return frame, 0.0, 0.0, 1.0
        crop = frame[ry1:ry2, rx1:rx2]
        scale = max(1.0, 640.0 / max(crop.shape[1], 1))
        if scale > 1.0:
            crop = cv2.resize(
                crop,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC,
            )
        return crop, float(rx1), float(ry1), float(scale)

    @staticmethod
    def _parse(
        result,
        names: dict,
        ox: float = 0.0,
        oy: float = 0.0,
        scale: float = 1.0,
    ) -> List[DetectedObject]:
        parsed: List[DetectedObject] = []
        if result.boxes is None:
            return parsed
        for box in result.boxes:
            cls_id = int(box.cls.item())
            name = str(names.get(cls_id, cls_id))
            conf = float(box.conf.item())
            raw = [float(v) for v in box.xyxy[0].tolist()]
            x1 = raw[0] / scale + ox
            y1 = raw[1] / scale + oy
            x2 = raw[2] / scale + ox
            y2 = raw[3] / scale + oy
            center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=np.float32)
            parsed.append(
                DetectedObject(
                    cls_id=cls_id,
                    name=name,
                    conf=conf,
                    box=(x1, y1, x2, y2),
                    center=center,
                )
            )
        return parsed
