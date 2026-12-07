"""Non-contact heart-rate estimation via rPPG.

Pipeline: forehead ROI -> mean RGB per frame -> resample -> detrend ->
band-pass -> POS -> FFT peak -> HR + signal-quality index (SQI).

This is an experimental module. It is deliberately decoupled from the alert
logic: bad signal quality yields "--" rather than a fabricated number.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import signal

from perception.face import FaceResult
from perception.quality import QualityResult

FOREHEAD_TOP = 10
BROW_CENTER = 151
FOREHEAD_LEFT = 127
FOREHEAD_RIGHT = 356


@dataclass
class HRResult:
    hr: float = 0.0
    sqi: float = 0.0
    valid: bool = False
    waveform: Optional[np.ndarray] = None


class RPPG:
    def __init__(self, cfg: dict, fps: float = 30.0) -> None:
        self.cfg = cfg
        self.fps = float(fps) if fps and fps > 1 else 30.0
        self.buffer: deque = deque()
        self.last_est = -1e9
        self.result = HRResult()
        self.history: deque = deque(maxlen=5)
        self._last_luma: Optional[float] = None

    def reset(self) -> None:
        self.buffer.clear()
        self.history.clear()
        self.result = HRResult()
        self._last_luma = None

    def update(
        self,
        t: float,
        frame_bgr: np.ndarray,
        face: FaceResult,
        quality: QualityResult,
    ) -> None:
        if not face.detected or face.landmarks is None:
            self.reset()
            return
        if quality.score < self.cfg["min_quality"]:
            self.reset()
            return
        if face.head_delta > self.cfg["pause_motion_deg"]:
            self.reset()
            return
        if self._last_luma is not None and abs(quality.luma - self._last_luma) > 12.0:
            self.reset()
        self._last_luma = quality.luma

        rgb = self._forehead_rgb(frame_bgr, face)
        if rgb is None:
            return

        self.buffer.append((t, rgb[0], rgb[1], rgb[2]))
        while self.buffer and self.buffer[0][0] < t - self.cfg["window_sec"]:
            self.buffer.popleft()

        if t - self.last_est >= self.cfg["update_sec"]:
            self.last_est = t
            result = self._estimate()
            if result is not None:
                self.result = result

    @staticmethod
    def _forehead_rgb(frame_bgr: np.ndarray, face: FaceResult):
        lm = face.landmarks
        if lm is None or lm.shape[0] <= FOREHEAD_MAX_INDEX:
            return None

        x1 = float(min(lm[FOREHEAD_LEFT, 0], lm[FOREHEAD_RIGHT, 0]))
        x2 = float(max(lm[FOREHEAD_LEFT, 0], lm[FOREHEAD_RIGHT, 0]))
        y1 = float(lm[FOREHEAD_TOP, 1])
        y2 = float(lm[BROW_CENTER, 1])
        if x2 <= x1 or y2 <= y1:
            return None

        # A small inset avoids hairline and eyebrows.
        w, h = x2 - x1, y2 - y1
        x1, x2 = x1 + 0.12 * w, x2 - 0.12 * w
        y1, y2 = y1 + 0.15 * h, y2 - 0.15 * h

        hf, wf = frame_bgr.shape[:2]
        xi1 = max(0, min(wf - 1, int(x1)))
        xi2 = max(0, min(wf, int(x2)))
        yi1 = max(0, min(hf - 1, int(y1)))
        yi2 = max(0, min(hf, int(y2)))
        if xi2 - xi1 < 4 or yi2 - yi1 < 4:
            return None

        roi = frame_bgr[yi1:yi2, xi1:xi2]
        mean_bgr = roi.reshape(-1, 3).mean(axis=0)
        return float(mean_bgr[2]), float(mean_bgr[1]), float(mean_bgr[0])

    def _estimate(self) -> Optional[HRResult]:
        if len(self.buffer) < max(64, int(self.fps * 5)):
            return None

        arr = np.asarray(self.buffer, dtype=np.float64)
        t = arr[:, 0]
        rgb = arr[:, 1:4]
        if t[-1] - t[0] < 5.0:
            return None

        fs = min(self.fps, 30.0)
        tu = np.arange(t[0], t[-1], 1.0 / fs)
        if len(tu) < 64:
            return None

        r = np.interp(tu, t, rgb[:, 0])
        g = np.interp(tu, t, rgb[:, 1])
        b = np.interp(tu, t, rgb[:, 2])

        # Normalize each channel, then remove linear trend.
        r = r / (np.mean(r) + 1e-9)
        g = g / (np.mean(g) + 1e-9)
        b = b / (np.mean(b) + 1e-9)
        r = signal.detrend(r)
        g = signal.detrend(g)
        b = signal.detrend(b)

        # POS (plane-orthogonal-to-skin).
        s1 = g - b
        s2 = g + b - 2.0 * r
        alpha = float(np.std(s1) / (np.std(s2) + 1e-9))
        h = s1 + alpha * s2

        b_band, a_band = signal.butter(
            3,
            [self.cfg["band_low_hz"], self.cfg["band_high_hz"]],
            btype="band",
            fs=fs,
        )
        try:
            h = signal.filtfilt(b_band, a_band, h)
        except ValueError:
            return None

        n = len(h)
        nfft = 1 << (n - 1).bit_length()
        window = np.hanning(n)
        spectrum = np.abs(np.fft.rfft(h * window, n=nfft))
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)

        mask = (freqs >= self.cfg["band_low_hz"]) & (freqs <= self.cfg["band_high_hz"])
        band_spec = spectrum[mask]
        band_freqs = freqs[mask]
        if band_spec.size == 0:
            return None

        idx = int(np.argmax(band_spec))
        f_peak = float(band_freqs[idx])
        if 0 < idx < band_spec.size - 1:
            y0, y1, y2 = band_spec[idx - 1], band_spec[idx], band_spec[idx + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                df = float(band_freqs[1] - band_freqs[0])
                f_peak += float(delta) * df

        hr = f_peak * 60.0
        total = float(np.sum(band_spec ** 2)) + 1e-9
        sqi = float(band_spec[idx] ** 2 / total)

        valid = (
            self.cfg["hr_min"] <= hr <= self.cfg["hr_max"]
            and sqi >= self.cfg["min_sqi"]
        )
        if valid:
            self.history.append(hr)
            hr = float(np.median(self.history))

        return HRResult(hr=hr, sqi=sqi, valid=valid, waveform=h)


# Highest landmark index used by the forehead ROI.
FOREHEAD_MAX_INDEX = max(
    FOREHEAD_TOP, BROW_CENTER, FOREHEAD_LEFT, FOREHEAD_RIGHT
)
