"""Ambient-light / image-quality assessment and adaptive enhancement.

Quality has two consumers:
1. an optional CLAHE/gamma enhancement for the detection branch;
2. an alert gate: low quality suspends behaviour judgements.

The full-frame score decides whether to enhance. Once a face is found, the
score is refined on the face ROI so a dark seat/background does not make a
well-lit driver look like a bad exposure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class QualityResult:
    score: float = 100.0
    luma: float = 0.0
    over_ratio: float = 0.0
    under_ratio: float = 0.0
    contrast: float = 0.0
    enhanced: Optional[np.ndarray] = None


class QualityAnalyzer:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _score_gray(self, gray: np.ndarray):
        mean, std = cv2.meanStdDev(gray)
        luma, contrast = float(mean[0, 0]), float(std[0, 0])
        over = cv2.countNonZero(cv2.compare(gray, 250, cv2.CMP_GT)) / gray.size
        under = cv2.countNonZero(cv2.compare(gray, 20, cv2.CMP_LT)) / gray.size

        score = 100.0
        if luma < self.cfg["luma_dark"]:
            score -= (self.cfg["luma_dark"] - luma) * 1.5
        if luma > self.cfg["luma_bright"]:
            score -= (luma - self.cfg["luma_bright"]) * 1.5
        if over > self.cfg["over_ratio"]:
            score -= (over - self.cfg["over_ratio"]) * 200.0
        if under > self.cfg["under_ratio"]:
            score -= (under - self.cfg["under_ratio"]) * 200.0
        if contrast < 15.0:
            score -= (15.0 - contrast) * 2.0
        return float(np.clip(score, 0.0, 100.0)), luma, over, under, contrast

    def analyze(self, frame_bgr: np.ndarray) -> QualityResult:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        score, luma, over, under, contrast = self._score_gray(gray)

        enhanced = None
        if score < self.cfg["enhance_below"]:
            enhanced = self._enhance(frame_bgr, luma)

        return QualityResult(
            score=score,
            luma=luma,
            over_ratio=over,
            under_ratio=under,
            contrast=contrast,
            enhanced=enhanced,
        )

    def refine(self, frame_bgr: np.ndarray, bbox) -> QualityResult:
        """Re-score quality on a padded face ROI."""
        if bbox is None:
            return self.analyze(frame_bgr)

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        pad_x = int((x2 - x1) * 0.20)
        pad_y = int((y2 - y1) * 0.20)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w, x2 + pad_x)
        y2 = min(h, y2 + pad_y)
        if x2 - x1 < 10 or y2 - y1 < 10:
            return self.analyze(frame_bgr)

        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        score, luma, over, under, contrast = self._score_gray(gray)
        return QualityResult(
            score=score,
            luma=luma,
            over_ratio=over,
            under_ratio=under,
            contrast=contrast,
            enhanced=None,
        )

    def _enhance(self, frame_bgr: np.ndarray, luma: float) -> np.ndarray:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = self.clahe.apply(l_chan)

        if luma < 80.0:
            gamma = float(np.clip(120.0 / max(luma, 1.0), 0.6, 2.0))
            lut = np.array(
                [((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8
            )
            l_chan = cv2.LUT(l_chan, lut)

        merged = cv2.merge([l_chan, a_chan, b_chan])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
