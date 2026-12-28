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
from perception.smoke_cue import mouth_prop, supports_tip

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
    smoke_prop: Optional[np.ndarray] = None
    prop_at_fingers: bool = False
    prop_model_score: float = 0.


class ObjectAnalyzer:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.get("enabled", True))
        self.interval = max(1, int(cfg.get("interval", 5)))
        # Environment override is handy for debugging MediaPipe/CUDA conflicts.
        self.device = os.environ.get("DMS_OBJECT_DEVICE", cfg.get("device", "0"))
        self.model = None
        self.detail = None
        self.custom_model = None
        self.names: dict = {}
        self.custom_names: dict = {}
        self.last = ObjectResult()
        self._last_grip_idx = -100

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

        detail_path = Path(__file__).resolve().parents[1] / cfg.get("detail_model", "")
        if detail_path.is_file():
            try:
                self.detail = YOLO(str(detail_path))
                self._detail_predict(np.zeros((480, 640, 3), dtype=np.uint8))
            except Exception as exc:
                print("[objects] detail model unavailable:", exc)
                self.detail = None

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
            # A large phone back can look like a remote at the default scale.
            # Recheck the whole frame, including when no hand is visible.
            if (self.detail is not None and COCO_PHONE in self.cfg.get("classes", [])
                    and not any(o.cls_id == COCO_PHONE for o in objects)):
                # Check both directions in one batch. An edge-on handset
                # often has enough visible detail on only one orientation.
                views = [frame_bgr, cv2.flip(frame_bgr, 1)]
                retries = self.detail.predict(views, imgsz=320, rect=True, classes=[COCO_PHONE],
                                              conf=.45, device=self.device, verbose=False)
                phones = []
                for mirrored, result in enumerate(retries):
                    for obj in self._parse(result, self.detail.names):
                        if mirrored:
                            w = frame_bgr.shape[1]
                            x1, y1, x2, y2 = obj.box
                            obj.box = (w-x2, y1, w-x1, y2)
                            obj.center[0] = w-obj.center[0]
                        phones.append(obj)
                if phones:
                    objects.append(max(phones, key=lambda obj: obj.conf))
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

    def _detail_predict(self, frame):
        result = self.detail.predict(frame, conf=0.25, imgsz=self.cfg["detail_size"],
                                     classes=[39, 41, 67], device=self.device, verbose=False)[0]
        return self._parse(result, self.detail.names)

    def refine_gestures(self, frame, idx, face, hand, body):
        """Verify difficult near-face objects only when a hand is raised."""
        out = self.last
        if idx % self.interval or not face.detected or face.landmarks is None:
            return
        lm = face.landmarks
        mouth = (lm[13] + lm[14]) * .5
        fw = max(float(face.face_width), 1.)
        ears = lm[[234, 454]]
        wrists = list(body.wrists)
        if hand.detected and hand.wrist is not None:
            wrists.append(hand.wrist)
        points = wrists + [p for p in (hand.index_tip, hand.middle_tip) if hand.detected and p is not None]

        def near(obj, point, limit):
            x, y = point
            x1, y1, x2, y2 = obj.box
            return np.hypot(max(x1-x, x-x2, 0), max(y1-y, y-y2, 0)) <= limit * fw

        def choose(items):
            for attr, cls, targets in (("phone", 67, ears), ("cup", 41, [mouth]), ("bottle", 39, [mouth])):
                options = [o for o in items if o.cls_id == cls]
                if options:
                    setattr(out, attr, max(options, key=lambda o: (
                        any(near(o, p, .22) for p in targets), o.conf)))

        choose(out.objects)
        # A tiny prediction on fingers at the ear is not evidence of smoking.
        if out.cigarette:
            smokes = [o for o in out.objects if "cig" in o.name.lower() or "smok" in o.name.lower()]
            out.objects = [o for o in out.objects if not any(o is s for s in smokes)
                           or near(o, mouth, .4)]
            out.cigarette = max((s for s in smokes if near(s, mouth, .4)),
                                key=lambda s: s.conf, default=None)
            out.detected = bool(out.objects)
        lip_gap = float(np.linalg.norm(lm[14] - lm[13])) / fw
        mouth_open = (float(getattr(face, "mar", 0.0)) >= .30 or lip_gap >= .115)
        if not out.cigarette and not mouth_open and self.custom_model is not None:
            self._verify_smoke_prop(frame, mouth, fw, hand, lm[[61, 291]])
        raised = [p for p in points if np.linalg.norm(p-mouth) < fw*1.45
                  and mouth[1]-.95*fw < p[1] < mouth[1]+.68*fw]
        if raised:
            self._last_grip_idx = idx
        recent_grip = idx - self._last_grip_idx <= 6 * self.interval
        if self.detail is None or not recent_grip or out.cigarette:
            return
        if out.phone and any(near(out.phone, ear, .25) for ear in ears):
            return
        if any(o and near(o, mouth, .2) for o in (out.cup, out.bottle)):
            return

        # Higher resolution for an edge-on handset. Reject unrelated objects
        # on shelves before combining the predictions with hand landmarks.
        try:
            candidates = []
            for obj in self._detail_predict(frame):
                if obj.cls_id == COCO_PHONE:
                    if not any(near(obj, ear, .25) for ear in ears):
                        continue
                elif not near(obj, mouth, .16):
                    continue
                if obj.conf >= .32 and (any(near(obj, p, .6) for p in raised)
                        or (obj.cls_id == COCO_PHONE and obj.conf >= .45 and recent_grip)):
                    candidates.append(obj)
            if not candidates and raised:
                # Rotate a tilted container upright around the mouth. Mirror
                # the rotation according to which side the wrist is on.
                side = min(wrists or raised, key=lambda p: np.linalg.norm(p-mouth))
                # A cup pointing at the camera may be almost horizontal.
                clockwise = side[0] < mouth[0]
                rotated = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE if clockwise
                                    else cv2.ROTATE_90_COUNTERCLOCKWISE)
                pred = self.model.predict(rotated, imgsz=512, classes=[COCO_CUP, COCO_BOTTLE],
                                          conf=.25, device=self.device, verbose=False)[0]
                h, w = frame.shape[:2]
                for obj in self._parse(pred, self.names):
                    x1, y1, x2, y2 = obj.box
                    obj.box = (y1, h-x2, y2, h-x1) if clockwise else (w-y2, x1, w-y1, x2)
                    obj.center = np.mean(np.reshape(obj.box, (2, 2)), axis=0)
                    if (y2-y1 >= .45*fw and near(obj, mouth, .12)
                            and any(near(obj, p, .55) for p in raised)):
                        candidates.append(obj)
            if not candidates and raised:
                angle = 45 if side[0] < mouth[0] else -45
                center = tuple(int(round(v)) for v in mouth)
                size = int(round(fw))
                mat = cv2.getRotationMatrix2D(center, angle, 1.)
                mat[:, 2] += np.array([size * 1.5, size * 1.25]) - center
                crop = cv2.warpAffine(frame, mat, (3*size, int(2.5*size)), borderValue=(114,114,114))
                inv = cv2.invertAffineTransform(mat)
                for obj in self._detail_predict(crop):
                    if obj.cls_id not in (COCO_CUP, COCO_BOTTLE):
                        continue
                    x1, y1, x2, y2 = obj.box
                    if not near(obj, (size*1.5, size*1.25), .14) or y2-y1 < .45*fw:
                        continue
                    corners = np.array([[x1,y1,1], [x2,y1,1], [x1,y2,1], [x2,y2,1]]) @ inv.T
                    lo = np.maximum(corners.min(axis=0), 0)
                    hi = np.minimum(corners.max(axis=0), frame.shape[1::-1])
                    obj.box = (*lo, *hi)
                    obj.center = (lo + hi) / 2
                    if any(near(obj, p, .25) for p in raised):
                        candidates.append(obj)
            if candidates:
                out.objects.extend(candidates)
                out.detected = True
                choose(out.objects)
        except (cv2.error, RuntimeError) as exc:
            print("[objects] detail inference error:", exc)

    def _verify_smoke_prop(self, frame, mouth, fw, hand, corners):
        # Diagonal props are sometimes missed by the face crop. Require
        # corroboration from fingers or a second, full-frame detector pass.
        segment = mouth_prop(frame, mouth, fw, corners)
        if segment is None:
            return
        tip = segment[0]
        fingers = [p for p in (hand.index_tip, hand.middle_tip)
                   if hand.detected and p is not None]
        if hand.detected and hand.landmarks is not None:
            fingers.extend(hand.landmarks[[7, 11]])
        if any(supports_tip(segment, p, fw, .25) and
               (np.linalg.norm(p-mouth) <= .33*fw or
                min(np.linalg.norm(p-c) for c in corners) <= .2*fw) for p in fingers):
            self.last.prop_at_fingers = True
            self.last.smoke_prop = segment
            return
        try:
            dx, dy = np.abs(segment[1] - tip)
            sizes = (320, 416) if dx > 1.5*dy else (416,)
            for size in sizes:
                pred = self.custom_model.predict(
                    frame, imgsz=size, conf=self.cfg.get("custom_conf", .35),
                    verbose=False, device=self.device)[0]
                for item in self._parse(pred, self.custom_names):
                    if ("cig" in item.name.lower() or "smok" in item.name.lower()) and (
                        supports_tip(segment, item.center, fw, .26)
                        and np.linalg.norm(item.center-mouth) < .36*fw
                    ):
                        self.last.smoke_prop = segment
                        self.last.prop_model_score = item.conf
                        return
        except (cv2.error, RuntimeError) as exc:
            print("[objects] smoking recheck failed:", exc)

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
