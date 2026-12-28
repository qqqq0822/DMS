"""Offline matching of a single seated driver against enrolled SFace templates."""
from io import BytesIO
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
MIN_SCORE = 0.50
MIN_MARGIN = 0.10


def match(features, templates):
    if not templates or len(features) < 3:
        return None
    ids = list(templates)
    gallery = np.stack([np.frombuffer(templates[k], dtype="<f4") for k in ids])
    scores = np.stack(features) @ gallery.T
    winners = scores.argmax(axis=1)
    best = int(winners[0])
    # Do not assign a mixed clip or a near tie between two profiles.
    if not np.all(winners == best):
        return None
    top = scores[:, best]
    if len(ids) > 1:
        top = np.where(top - np.delete(scores, best, axis=1).max(axis=1) >= MIN_MARGIN, top, -1)
    if np.count_nonzero(top >= MIN_SCORE) < max(3, len(features) * 0.75):
        return None
    return ids[best]


class FaceMatcher:
    def __init__(self):
        self.lock = Lock()
        self.detector = self.recognizer = None

    def feature(self, image, *, foreground=False):
        h, w = image.shape[:2]
        scale = min(1., 800 / max(w, h))
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        with self.lock:
            if self.recognizer is None:
                self.detector = cv2.FaceDetectorYN.create(
                    str(WEIGHTS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8)
                self.recognizer = cv2.FaceRecognizerSF.create(
                    str(WEIGHTS / "face_recognition_sface_2021dec.onnx"), "")
            self.detector.setInputSize((image.shape[1], image.shape[0]))
            _, faces = self.detector.detect(image)
            if faces is None or not len(faces):
                return None
            if len(faces) != 1:
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                if not foreground or faces[0][2]*faces[0][3] < 1.8*faces[1][2]*faces[1][3]:
                    raise ValueError("检测到多张人脸，请使用单人画面")
            if min(faces[0][2:4]) < 64:
                return None
            aligned = self.recognizer.alignCrop(image, faces[0])
            vec = self.recognizer.feature(aligned).flatten()
            norm = np.linalg.norm(vec)
            if not np.isfinite(norm) or norm < 1e-6:
                return None
            return (vec / norm).astype("<f4")

    def enroll(self, data):
        try:
            with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
                if im.width * im.height > 24000000 or min(im.size) < 64:
                    raise ValueError("请选择清晰照片，像素总数不超过 2400 万")
                image = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("无法读取照片，请使用 JPG、PNG 或 WebP") from exc
        vec = self.feature(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if vec is None:
            raise ValueError("未检测到足够清晰的人脸，请换一张近距离正面照")
        return vec.tobytes()

    def identify(self, source, templates):
        if not templates:
            return None, "还未录入人脸"
        cap = cv2.VideoCapture(str(source))
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = min(10, max(1, (count - 1) // 5)) if count > 0 else 6
            samples = []
            for i in range(5 * step + 1):
                if not cap.grab():
                    break
                if i % step:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                try:
                    feature = self.feature(frame, foreground=True)
                except ValueError:
                    return None, "检测到多人"
                if feature is not None:
                    samples.append(feature)
            winner = match(samples, templates)
            return winner, ("已自动识别" if winner else
                            "有效人脸帧不足" if len(samples) < 3 else "未可靠匹配")
        finally:
            cap.release()


class DriverLock:
    """Associate mesh candidates with the selected profile before updating metrics."""

    def __init__(self, matcher, template):
        self.matcher = matcher
        self.reference = np.frombuffer(template, dtype="<f4")
        self.previous = None
        self.last_verified = -float("inf")
        self.last_seen = -float("inf")
        self.multiple = False

    def _score(self, image, bounds):
        center, size = bounds
        pad = size * .67
        x, y = np.maximum(center - pad, 0).astype(int)
        u, v = np.ceil(center + pad).astype(int)
        crop = image[y:v, x:u]
        if not crop.size:
            return None
        try:
            vec = self.matcher.feature(crop)
        except (ValueError, cv2.error):
            return None
        return None if vec is None else float(vec @ self.reference)

    def select(self, image, candidates, t):
        bounds = []
        for lm in candidates:
            lo, hi = lm.min(axis=0), lm.max(axis=0)
            bounds.append(((hi+lo)/2, np.maximum(hi-lo, 1)))
        nearby = []
        if self.previous is not None and 0 <= t-self.last_seen <= .35:
            center, size = self.previous
            for i, (pos, extent) in enumerate(bounds):
                ratio = extent / size
                if np.linalg.norm((pos-center)/size) < .38 and np.all((ratio > .70) & (ratio < 1.42)):
                    nearby.append(i)
        multiple = len(bounds) > 1
        continuous = len(nearby) == 1
        interval = .4 if multiple else 1.
        if continuous and multiple == self.multiple and t-self.last_verified < interval:
            index = nearby[0]
        else:
            scores = [self._score(image, b) for b in bounds]
            ranked = sorted(((s, i) for i, s in enumerate(scores) if s is not None), reverse=True)
            if ranked and ranked[0][0] >= MIN_SCORE and (
                    len(ranked) == 1 or ranked[0][0]-ranked[1][0] >= MIN_MARGIN):
                index = ranked[0][1]
                self.last_verified = t
            elif (continuous and scores[nearby[0]] is None and not ranked
                  and t-self.last_verified < 1.4):
                # A brief obstruction may hide a face, but cannot start a new track.
                index = nearby[0]
            else:
                self.previous = None
                return None
        self.multiple = multiple
        self.previous = bounds[index]
        self.last_seen = t
        return candidates[index]


class LiveDriver:
    """Recheck the foreground occupant without following people behind the seat."""
    def __init__(self, matcher, gallery, owner, switch):
        self.matcher, self.gallery = matcher, gallery
        self.owner, self.switch = owner, switch
        self.previous = self.anchor = None
        self.samples = []
        self.check_at = self.last_seen = -10.
        self.pending = False
        self.unknown = False
        self.verified_at = self.covered_until = -float("inf")
        self.single_occupant = False

    def note_occlusion(self, t):
        """Discard suspect votes only for a recently verified, tracked driver."""
        if (not self.single_occupant or self.owner is None or self.unknown
                or not 0 <= t - self.verified_at < 8):
            return
        self.covered_until = min(t + .65, self.verified_at + 8)
        self.samples.clear()
        self.pending = False
        self.check_at = t

    def select(self, image, candidates, t):
        self.pending = False
        self.single_occupant = False
        if not candidates:
            self.previous = None
            self.samples.clear()
            return None
        ordered = sorted(candidates, key=lambda lm: np.prod(np.ptp(lm, axis=0)), reverse=True)
        lm = ordered[0]
        size = np.maximum(np.ptp(lm, axis=0), 1.)
        center = lm.min(axis=0) + size/2
        # A smaller replacement may be seated farther away. Verify instead of
        # permanently excluding the only face based on the last driver's size.
        distant = False
        if self.anchor is not None:
            pos, extent = self.anchor
            distant = size[0] < extent[0]*.60 and np.linalg.norm((center-pos)/extent) > .70
            if distant and len(ordered) > 1:
                self.previous = None
                self.samples.clear()
                return None
        continuous = False
        if self.previous is not None and 0 <= t-self.last_seen < .5:
            pos, extent = self.previous
            continuous = (np.linalg.norm((center-pos)/extent) < .38
                          and .7 < size[0]/extent[0] < 1.42)
        if not continuous:
            self.samples.clear()
            self.check_at = t
        self.previous = center, size
        self.last_seen = t
        same_seat = False
        if self.anchor is not None:
            pos, extent = self.anchor
            same_seat = (np.linalg.norm((center-pos)/extent) < .55
                         and .65 < size[0]/extent[0] < 1.5)
        self.single_occupant = same_seat and len(ordered) == 1
        if t < self.covered_until and self.single_occupant:
            return lm
        if t >= self.check_at:
            self.check_at = t + .25
            gallery = self.gallery()
            small = size[0] < 100
            radius = size * (.9 if small else .67)
            x,y = np.maximum(center-radius,0).astype(int)
            u,v = np.ceil(center+radius).astype(int)
            try:
                crop = image[y:v,x:u]
                if 44 <= size[0] < 100 and crop.size:
                    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
                vec = self.matcher.feature(crop) if crop.size else None
            except (ValueError, cv2.error):
                vec = None
            if vec is None:
                if self.single_occupant and self.owner and 0 <= t - self.verified_at < 2.5:
                    self.samples.clear()
                    return lm
                if not continuous or self.anchor is None or self.samples:
                    self.samples.clear()
                    self.previous = None
                    self.pending = True
                    return None
                return lm
            scores = sorted(((float(vec @ np.frombuffer(v, dtype="<f4")), k)
                             for k,v in gallery.items()), reverse=True)
            best = scores[0] if scores else (-1., None)
            certain = best[0] >= MIN_SCORE and (len(scores)<2 or best[0]-scores[1][0]>=MIN_MARGIN)
            key = best[1] if certain else None
            if certain and key == self.owner:
                self.samples.clear()
                self.anchor = self.previous
                self.unknown = False
                self.verified_at = t
            elif (not certain and self.owner and self.single_occupant
                  and 0 <= t - self.verified_at < 2.5):
                # Allow for detector latency and brief unrecognised occlusions.
                self.samples.clear()
            else:
                if self.samples and self.samples[-1][0] != key:
                    self.samples.clear()
                self.samples.append((key, vec))
                required = (4 if distant else 3) if certain else 5
                if len(self.samples) >= required:
                    # Only switch archive ownership when a DIFFERENT specific person
                    # is confirmed. Temporary uncertain embeddings (e.g. while yawning
                    # or pitching the head) must not switch to guest and reset metrics.
                    if key is not None and key != self.owner:
                        self.switch(key)
                        self.owner = key
                        self.verified_at = t
                    self.unknown = key is None
                    self.anchor = self.previous
                    self.samples.clear()
            if not self.samples:
                self.check_at = t + .45
        self.pending = bool(self.samples) and not (self.unknown and self.samples[-1][0] is None)
        # Background identity rechecks on a spatially continuous occupant must not
        # hide the face from fatigue/behavior monitoring (pending used to map to None).
        if self.pending and not continuous:
            return None
        return lm
