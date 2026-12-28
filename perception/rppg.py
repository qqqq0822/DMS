"""Non-contact heart-rate estimation via rPPG.

Pipeline: skin-masked forehead + inner-cheek ROIs -> per-channel continuous
segments (short motion dropouts are dropped, not cleared) -> uniform resampling
at the *measured* sample rate -> sliding-window POS (Wang et al., TBME 2017) and
CHROM (de Haan & Jeanne, TBME 2013) -> detrending + band-pass -> Hann FFT peak
with anti-harmonic check -> spectral + autocorrelation SQI -> cross-channel
consensus and robust history smoothing.

Methods follow the open-source conventions of ubicomplab/rPPG-Toolbox
(POS_WANG, CHROME_DEHAAN) and KegangWangCCNU/open-rppg (autocorrelation SQI and
second-difference detrending), adapted to a single face-mesh stream.

This module is experimental and decoupled from emergency alerts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy import signal
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from perception.face import FaceResult
from perception.quality import QualityResult

FOREHEAD_TOP = 10
BROW_CENTER = 151
FOREHEAD_LEFT = 127
FOREHEAD_RIGHT = 356
# Cheek anchors (FaceMesh 205 / 425) with an enlarged, skin-filtered radius.
CHEEK_POINTS = (205, 425)
MIN_SECONDS = 6.0
METHODS = ("pos", "chrom")


@dataclass
class HRResult:
    hr: float = 0.0
    sqi: float = 0.0
    valid: bool = False
    waveform: Optional[np.ndarray] = None
    peak_share: float = 0.0
    regions: int = 0
    t: float = 0.0
    source: str = ""
    reason: str = ""
    candidates: list = field(default_factory=list, repr=False, compare=False)


class RPPG:
    def __init__(self, cfg: dict, fps: float = 30.0) -> None:
        self.cfg = cfg
        self.fps = float(fps) if fps and fps > 1 else 30.0
        self.buffer: deque = deque()
        self.last_est = -1e9          # timestamp of the last valid estimate
        self.result = HRResult()
        self.history: deque = deque()  # (t, raw_hr) over the last ~8 s
        self._last_g: Optional[float] = None
        self._wave_cache: Optional[dict] = None
        self._wave_cache_end: float = -1e9
        self.status = "等待采样"
        self.min_window = float(cfg.get("min_window_sec", MIN_SECONDS))
        self.max_gap = float(cfg.get("max_gap_sec", 0.5))
        self.reset_gap = float(cfg.get("reset_gap_sec", 1.5))
        self.segment_gap = float(cfg.get("segment_gap_sec", 1.0))
        self.min_fs = float(cfg.get("min_fs", 7.0))
        self.min_samples = max(24, int(0.8 * self.min_fs * self.min_window))
        self.min_sqi = float(cfg.get("min_sqi", 0.25))
        self.min_share = float(cfg.get("min_peak_share", 0.12))

    def reset(self, reason="等待采样") -> None:
        self.buffer.clear()
        self.history.clear()
        self.result = HRResult()
        self._last_g = None
        self._wave_cache = None
        self._wave_cache_end = -1e9
        self.status = reason
        self.last_est = -1e9

    def _skip_sample(self, t: float, reason: str) -> None:
        """Drop only the current bad sample. Never wipe the clean window."""
        if self.buffer and t - self.buffer[-1][0] > self.reset_gap:
            self.reset(reason)
            return
        # Temporarily mark invalid so callers do not refresh last_estimate with
        # a stale timestamp as if it were a fresh measurement. The frontend
        # keeps showing last_estimate for ~8 s ("上次估算").
        kept_sqi = self.result.sqi
        self.result = HRResult(sqi=kept_sqi)
        self.status = reason

    def update(
        self,
        t: float,
        frame_bgr: np.ndarray,
        face: FaceResult,
        quality: QualityResult,
    ) -> None:
        if not face.detected or face.landmarks is None:
            self.reset("未检测到人脸")
            return
        if quality.score < self.cfg.get("min_quality", 25):
            self._skip_sample(t, "环境光偏暗，心率暂缓")
            return
        if self.buffer and t - self.buffer[-1][0] > self.reset_gap:
            self.reset("采样中断，重新采集")
        if face.head_delta > self.cfg.get("pause_motion_deg", 5.0):
            self._skip_sample(t, "头部运动，暂缓采样")
            return

        regions = [self._forehead_rgb(frame_bgr, face)]
        regions.extend(self._cheek_rgb(frame_bgr, face, idx) for idx in CHEEK_POINTS)

        # A sudden local green-channel jump (>8% in one frame) usually means a
        # shadow or a passing hand over that ROI, not a pulse. Drop that ROI only.
        clean = []
        for idx, rgb in enumerate(regions):
            if rgb is None:
                clean.append(None)
                continue
            g = rgb[1]
            if idx == 0 and self._last_g is not None and g > 0 and abs(g - self._last_g) / max(self._last_g, 1.0) > 0.08:
                clean.append(None)
                continue
            clean.append(rgb)
        if clean[0] is not None:
            self._last_g = clean[0][1]

        if not any(rgb is not None for rgb in clean):
            self._skip_sample(t, "面部皮肤区域暂不可用")
            return

        row = [t]
        for rgb in clean:
            row.extend(rgb if rgb is not None else (np.nan, np.nan, np.nan))
        self.buffer.append(tuple(row))
        while self.buffer and self.buffer[0][0] < t - self.cfg.get("window_sec", 15):
            self.buffer.popleft()

        arr = np.asarray(self.buffer, dtype=np.float64)
        # Progress & warm-up follow *any* available skin region, not just the
        # forehead (a hand over the forehead must not stall cheek sampling).
        any_skin = np.isfinite(arr[:, 1:]).any(axis=1)
        seg_t = arr[any_skin, 0]
        breaks = np.flatnonzero(np.diff(seg_t) > self.segment_gap) if len(seg_t) > 1 else []
        start = int(breaks[-1] + 1) if len(breaks) else 0
        t_seg = seg_t[start:]
        span = t_seg[-1] - t_seg[0] if len(t_seg) else 0.0
        n_seg = len(t_seg)
        if span < self.min_window or n_seg < self.min_samples:
            progress = min(1.0, span / self.min_window)
            self.result = HRResult()
            self.status = f"采集中 {int(progress * 100)}%"
            return

        if t - self.last_est >= self.cfg.get("update_sec", 0.5) - 1e-6:
            selected = self._regions(arr)
            if selected is not None and selected.valid:
                self.last_est = t
                selected.t = t
                self.history.append((t, selected.hr))
                self._trim_history(t)
                selected.hr = self._smooth_history()
                self.status = "多通道一致" if selected.regions > 1 else "单区域估算"
                self.result = selected
            else:
                self._trim_history(t)
                prev_sqi = selected.sqi if selected is not None else 0.0
                self.result = HRResult(sqi=prev_sqi)
                self.status = (selected.reason if selected is not None and selected.reason else "信号偏弱，稍等片刻")

    def _trim_history(self, t: float) -> None:
        horizon = self.cfg.get("hold_history_sec", 8.0)
        while self.history and t - self.history[0][0] > horizon:
            self.history.popleft()

    def _smooth_history(self) -> float:
        if not self.history:
            return 0.0
        vals = np.array([v for _, v in self.history], dtype=np.float64)
        med = float(np.median(vals))
        keep = vals[np.abs(vals - med) <= 8.0]
        return float(np.mean(keep if keep.size else vals))

    # ------------------------------------------------------------- ROI sampling
    @staticmethod
    def _skin_mean_rect(frame, x1, y1, x2, y2):
        h_img, w_img = frame.shape[:2]
        x1, x2 = max(0, int(x1)), min(w_img, int(x2))
        y1, y2 = max(0, int(y1)), min(h_img, int(y2))
        if x2 - x1 < 5 or y2 - y1 < 5:
            return None
        patch = frame[y1:y2, x1:x2]
        ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        # Generous skin chrominance range + non-saturated luminance bounds.
        mask = (
            (cr >= 130) & (cr <= 185) & (cb >= 80) & (cb <= 140)
            & (y >= 25) & (y <= 248)
        ).astype(np.uint8)
        if np.count_nonzero(mask) / mask.size < 0.25:
            # Fallback for warm/dim lighting where the chroma box rejects too much.
            b, g, red = cv2.mean(patch)[:3]
        else:
            b, g, red = cv2.mean(patch, mask=mask)[:3]
        if min(b, g, red) < 12 or max(b, g, red) > 252:
            return None
        return red, g, b

    @classmethod
    def _cheek_rgb(cls, frame, face, idx):
        if len(face.landmarks) <= idx or face.face_width < 40:
            return None
        cx, cy = face.landmarks[idx]
        r = max(4.0, 0.105 * face.face_width)
        return cls._skin_mean_rect(frame, cx - r, cy - r, cx + r, cy + r)

    @classmethod
    def _forehead_rgb(cls, frame_bgr: np.ndarray, face: FaceResult):
        lm = face.landmarks
        if lm is None or lm.shape[0] <= max(FOREHEAD_TOP, BROW_CENTER, FOREHEAD_LEFT, FOREHEAD_RIGHT):
            return None
        x1 = float(min(lm[FOREHEAD_LEFT, 0], lm[FOREHEAD_RIGHT, 0]))
        x2 = float(max(lm[FOREHEAD_LEFT, 0], lm[FOREHEAD_RIGHT, 0]))
        y1 = float(lm[FOREHEAD_TOP, 1])
        y2 = float(lm[BROW_CENTER, 1])
        if x2 <= x1 or y2 <= y1:
            return None
        w, h = x2 - x1, y2 - y1
        return cls._skin_mean_rect(frame_bgr, x1 + 0.15 * w, y1 + 0.20 * h, x2 - 0.15 * w, y2 - 0.15 * h)

    # -------------------------------------------------------- signal processing
    def _continuous_segment(self, t, rgb, min_span=None):
        limit = self.min_window if min_span is None else float(min_span)
        min_n = max(20, int(0.8 * self.min_fs * limit))
        usable = np.isfinite(rgb).all(axis=1)
        t_u, rgb_u = t[usable], rgb[usable]
        if len(t_u) < 2:
            return None
        breaks = np.flatnonzero(np.diff(t_u) > self.segment_gap)
        start = int(breaks[-1] + 1) if breaks.size else 0
        t_s, rgb_s = t_u[start:], rgb_u[start:]
        if len(t_s) < min_n or t_s[-1] - t_s[0] < limit - 1e-6:
            return None
        span = t_s[-1] - t_s[0]
        if len(t_s) - 1 < self.min_fs * span:
            return None
        return t_s, rgb_s

    def _resample(self, t, rgb):
        span = t[-1] - t[0]
        fs_est = (len(t) - 1) / max(span, 1e-6)
        if fs_est < self.min_fs:
            self.status = f"采样帧率偏低（{fs_est:.1f} fps）"
            return None, None, 0.0
        fs = float(np.clip(fs_est, self.min_fs, 30.0))
        if fs <= 2.0 * self.cfg["band_high_hz"] + 0.2:
            fs = float(2.0 * self.cfg["band_high_hz"] + 1.0)
        tu = np.arange(t[0], t[-1] - 1e-6, 1.0 / fs)
        if len(tu) < 32:
            return None, None, 0.0
        out = np.column_stack([np.interp(tu, t, rgb[:, c]) for c in range(3)])
        return out, tu, fs

    @staticmethod
    def _detrend(x: np.ndarray, fs: float, min_freq: float = 0.6) -> np.ndarray:
        """Tarvainen smoothness-priors detrending (as in pyVHR / open-rppg)."""
        n = len(x)
        if n < 12:
            return x - np.mean(x)
        lam = 50.0 * (fs / 30.0) ** 2 * (0.5 / max(min_freq, 0.2)) ** 2
        d = diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n), format="csc")
        a = eye(n, format="csc") + (lam ** 2) * (d.T @ d)
        trend = spsolve(a, x)
        return x - trend

    def _window_grid(self, n: int, fs: float, win_sec: float = 1.6, step_sec: float = 0.2):
        win = max(8, int(round(win_sec * fs)))
        step = max(1, int(round(step_sec * fs)))
        if n < win:
            return []
        starts = list(range(0, n - win + 1, step))
        if starts[-1] != n - win:
            starts.append(n - win)
        return [(s, s + win) for s in starts]

    @staticmethod
    def _safe_filtfilt(b, a, x):
        """Zero-phase bandpass that tolerates short windows at low camera fps.

        Default filtfilt padding is 3*len(a) (~21 samples); a 1.6 s window at
        7-13 Hz has fewer samples and raises ValueError if padding is not capped.
        """
        n = len(x)
        if n < 8:
            return None
        padlen = min(3 * max(len(a), len(b)), max(1, n // 2 - 1))
        return signal.filtfilt(b, a, x, padlen=padlen)

    def _bvp_signal(self, rgb: np.ndarray, fs: float, method: str):
        lo = float(self.cfg["band_low_hz"])
        hi = float(self.cfg["band_high_hz"])
        band = [lo, hi]
        b, a = signal.butter(3, band, btype="band", fs=fs)
        grid = self._window_grid(len(rgb), fs, win_sec=1.6)
        if not grid:
            return None

        out = np.zeros(len(rgb))
        wsum = np.zeros(len(rgb))
        hann = np.hanning(grid[0][1] - grid[0][0]) + 1e-3

        if method == "pos":
            # Sliding-window POS with 1.6 s windows (Wang et al., 2016/2017).
            c1 = np.array([0.0, 1.0, -1.0])
            c2 = np.array([-2.0, 1.0, 1.0])
            for s0, s1 in grid:
                seg = rgb[s0:s1]
                norm = seg / (np.mean(seg, axis=0) + 1e-9)
                s_a = norm @ c1
                s_b = norm @ c2
                sb_std = np.std(s_b)
                alpha = np.std(s_a) / sb_std if sb_std > 1e-9 else 0.0
                h = s_a + alpha * s_b
                h -= np.mean(h)
                out[s0:s1] += h * hann
                wsum[s0:s1] += hann
            out /= np.maximum(wsum, 1e-9)
            out = self._detrend(out, fs, min_freq=lo)
            return self._safe_filtfilt(b, a, out)
        else:
            # CHROM (de Haan & Jeanne, 2013): chrominance combination per window.
            cb, ca = signal.butter(3, [lo, min(hi, 2.5)], btype="band", fs=fs)
            for s0, s1 in grid:
                seg = rgb[s0:s1]
                norm = seg / (np.mean(seg, axis=0) + 1e-9)
                xs = 3.0 * norm[:, 0] - 2.0 * norm[:, 1]
                ys = 1.5 * norm[:, 0] + norm[:, 1] - 1.5 * norm[:, 2]
                xf = self._safe_filtfilt(cb, ca, xs)
                yf = self._safe_filtfilt(cb, ca, ys)
                if xf is None or yf is None:
                    continue
                alpha = np.std(xf) / (np.std(yf) + 1e-9)
                sw = (xf - alpha * yf) * hann
                out[s0:s1] += sw
                wsum[s0:s1] += hann
            peak_w = float(np.max(wsum))
            if peak_w <= 0:
                return None
            mask = wsum >= 0.35 * peak_w
            out = out[mask] / wsum[mask]
            return self._safe_filtfilt(b, a, out)

        # Discard the thin outer overlap where fewer than ~4 windows contribute.
        margin = int(round(0.4 * fs))
        if 2 * margin >= len(out) - 32:
            margin = max(0, (len(out) - 32) // 2)
        return out[margin:len(out) - margin] if margin > 0 else out

    def _bvp_spectrum(self, bvp: np.ndarray, fs: float) -> Optional[HRResult]:
        n = len(bvp)
        if n < 24 or np.std(bvp) < 1e-9:
            return None
        # Zero-padded Hann FFT for smooth peak localisation.
        nfft = 1 << max(10, (4 * n - 1).bit_length())
        spec_full = np.fft.rfft(bvp * np.hanning(n), n=nfft)
        spec = np.abs(spec_full)
        power = spec ** 2
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        lo = max(float(self.cfg["band_low_hz"]), self.cfg.get("hr_min", 45) / 60.0)
        hi = min(float(self.cfg["band_high_hz"]), self.cfg.get("hr_max", 150) / 60.0)
        mask = (freqs >= lo) & (freqs <= hi)
        band_idx = np.flatnonzero(mask)
        if band_idx.size < 5:
            return None
        band_p = power[band_idx]
        total = float(np.sum(band_p)) + 1e-12

        # Candidate peak: highest local maximum, not just an endpoint.
        peaks, _ = signal.find_peaks(band_p)
        if peaks.size:
            peak_i = int(peaks[np.argmax(band_p[peaks])])
        else:
            peak_i = int(np.argmax(band_p))
        idx = int(band_idx[peak_i])

        # Parabolic interpolation in log-power domain (handles Hann main lobe well).
        f_peak = float(freqs[idx])
        if 0 < idx < len(power) - 1:
            y0, y1, y2 = np.log(power[idx - 1] + 1e-18), np.log(power[idx] + 1e-18), np.log(power[idx + 1] + 1e-18)
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-12:
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                f_peak += delta * (freqs[1] - freqs[0])

        # Main-lobe power share (±0.15 Hz around peak) instead of a single bin.
        lobe = (freqs >= f_peak - 0.15) & (freqs <= f_peak + 0.15) & mask
        share = float(np.sum(power[lobe]) / total)

        # Autocorrelation periodicity SQI (used by open-rppg).
        x = bvp - np.mean(bvp)
        ac = np.correlate(x, x, mode="full")[n - 1:]
        ac /= (ac[0] + 1e-12)
        lag_min = max(1, int(fs / hi))
        lag_max = min(len(ac) - 1, int(fs / lo))
        ac_sqi = float(np.max(ac[lag_min:lag_max + 1])) if lag_max > lag_min else 0.0
        ac_sqi = float(np.clip(ac_sqi, 0.0, 1.0))

        def local_max(target_hz, half_width=0.10):
            m = (freqs >= max(lo, target_hz - half_width)) & (freqs <= min(hi, target_hz + half_width))
            if not np.any(m):
                return 0.0
            p = power[m]
            f = freqs[m]
            k = int(np.argmax(p))
            return float(p[k]), float(f[k])

        # Anti second-harmonic: if f/2 carries substantial energy (power ratio
        # >=0.12, i.e. amplitude ratio >=0.35), the peak is likely a harmonic.
        if f_peak >= 2.0 * lo:
            p_sub, f_sub = local_max(0.5 * f_peak, half_width=0.12)
            if p_sub >= 0.12 * float(power[idx]):
                f_peak = f_sub
                lobe = (freqs >= f_peak - 0.15) & (freqs <= f_peak + 0.15) & mask
                share = max(share, float(np.sum(power[lobe]) / total))
                lag_min = max(1, int(fs / min(hi, f_peak * 1.15)))
                lag_max = min(len(ac) - 1, int(fs / max(lo, f_peak * 0.85)))
                if lag_max > lag_min:
                    ac_sqi = max(ac_sqi, float(np.clip(np.max(ac[lag_min:lag_max + 1]), 0.0, 1.0)))

        # Optional sub-harmonic guard in reverse: prefer f over f/2 only when f/2 is noise.
        hr = f_peak * 60.0
        # Combine spectral concentration and waveform periodicity.
        sqi = float(np.clip(0.55 * share + 0.45 * ac_sqi, 0.0, 1.0))
        valid = (
            self.cfg["hr_min"] <= hr <= self.cfg["hr_max"]
            and sqi >= self.min_sqi
            and share >= self.min_share
        )
        return HRResult(hr=hr, sqi=sqi, valid=valid, waveform=bvp, peak_share=share)

    # --------------------------------------------------------------- consensus
    def _regions(self, arr) -> Optional[HRResult]:
        """Analyse forehead (cols 1:4) and two cheeks (4:7, 7:10) with POS + CHROM."""
        t_all = arr[:, 0]
        candidates = []
        region_best_sqi = {0: 0.0, 1: 0.0, 2: 0.0}
        for r_idx, col in enumerate((1, 4, 7)):
            rgb = arr[:, col:col + 3]
            # A region that recovered from a mid-window occlusion may vote with
            # >=5 s of clean tail data, even before it fills the full 15 s window.
            seg = self._continuous_segment(t_all, rgb, min_span=max(4.5, self.min_window - 1.0))
            if seg is None:
                continue
            t_s, rgb_s = seg
            norm_rgb, tu, fs = self._resample(t_s, rgb_s)
            if norm_rgb is None:
                continue
            for method in METHODS:
                bvp = self._bvp_signal(norm_rgb, fs, method)
                if bvp is None:
                    continue
                res = self._bvp_spectrum(bvp, fs)
                if res is None:
                    continue
                res.source = f"{method}@{r_idx}"
                region_best_sqi[r_idx] = max(region_best_sqi[r_idx], res.sqi)
                if self.cfg["hr_min"] <= res.hr <= self.cfg["hr_max"]:
                    candidates.append((r_idx, method, res))

        valid_c = [c for c in candidates if c[2].valid]
        best_sqi = max((c[2].sqi for c in candidates), default=0.0)
        if not valid_c:
            out = HRResult(sqi=best_sqi, source="none")
            out.reason = "信号分散，保持自然坐姿即可" if candidates else "面部皮肤采样不足"
            return out

        # Greedy clustering around strong seeds within 6 bpm.
        valid_c.sort(key=lambda c: c[2].sqi, reverse=True)
        clusters = []
        used = set()
        for i, seed in enumerate(valid_c):
            if i in used:
                continue
            group = [(j, c) for j, c in enumerate(valid_c) if j not in used and abs(c[2].hr - seed[2].hr) <= 6.0]
            for j, _ in group:
                used.add(j)
            hrs = np.array([c[2].hr for _, c in group])
            sqis = np.array([c[2].sqi for _, c in group])
            if hrs.max() - hrs.min() > 8.0:
                group = [group[0]]
                hrs = np.array([group[0][1][2].hr])
                sqis = np.array([group[0][1][2].sqi])
            areas = len({c[0] for _, c in group})
            methods = len({c[1] for _, c in group})
            # Cross-method and cross-region agreement is strong evidence.
            score = float(np.sum(sqis)) + 0.25 * areas + 0.15 * (methods - 1)
            clusters.append((score, group, areas))

        clusters.sort(key=lambda item: item[0], reverse=True)
        top_score, group, areas = clusters[0]
        hrs = np.array([c[2].hr for _, c in group])
        sqis = np.array([c[2].sqi for _, c in group])
        top_hr = float(np.median(hrs))
        top_mean_sqi = float(np.mean(sqis))
        top_regions = {c[0] for _, c in group}

        # Cross-region veto: two separate facial regions each produce their own
        # internally consistent rhythm, but the rhythms disagree (e.g. a cheek
        # shadow or gesture mimicking a pulse). Refuse to pick one arbitrarily.
        for _, other, _ in clusters[1:]:
            other_hrs = np.array([c[2].hr for _, c in other])
            other_regions = {c[0] for _, c in other}
            other_mean_sqi = float(np.mean([c[2].sqi for _, c in other]))
            if (
                len(other) >= 2
                and len(group) >= 2
                and (other_regions - top_regions)
                and abs(float(np.median(other_hrs)) - top_hr) > 10.0
                and other_mean_sqi >= 0.85 * top_mean_sqi
            ):
                out = HRResult(sqi=float(np.max(sqis)), source="conflict")
                out.reason = "面部局部干扰，信号冲突"
                return out

        # A lone survivor is accepted only if its own signal is clearly strong
        # and not contradicted by an independent channel of comparable quality.
        if len(group) < 2:
            best_hr = group[0][1][2].hr
            has_strong_conflict = any(
                len(other) >= 2 and abs(np.median([c[2].hr for _, c in other]) - best_hr) > 12
                and np.mean([c[2].sqi for _, c in other]) >= sqis[0] * 0.8
                for _, other, _ in clusters[1:]
            )
            solo_strong = sqis[0] >= max(self.min_sqi * 1.25, 0.32) and group[0][1][2].peak_share >= 0.20
            if has_strong_conflict or not solo_strong:
                out = HRResult(sqi=float(sqis[0]), source="conflict")
                out.reason = "信号一致性不足，保持坐姿片刻"
                return out

        # Weighted average within the winning cluster (clamped to ±6 bpm spread).
        chosen_hr = float(np.average(hrs, weights=sqis ** 2))
        best_rep = max((c[2] for _, c in group), key=lambda r: r.sqi)
        out = HRResult(
            hr=chosen_hr,
            sqi=float(np.max(sqis)),
            valid=True,
            waveform=best_rep.waveform,
            peak_share=float(np.max([c[2].peak_share for _, c in group])),
            regions=max(1, areas),
        )
        out.source = f"{len(group)} channels"
        return out

    def _estimate(self) -> Optional[HRResult]:
        """Kept for backward compatibility with tools/tests calling _estimate()."""
        if len(self.buffer) < self.min_samples:
            return None
        arr = np.asarray(self.buffer, dtype=np.float64)
        return self._regions(arr)

    def waveform_view(self, span_sec: float = 8.0, n_out: int = 96) -> Optional[dict]:
        """Normalized live BVP trace for the dashboard, aligned to sample timestamps.

        Computed from the cleanest available skin region (forehead preferred, inner
        cheeks as fallback) over up to `span_sec` seconds. Unlike `result.waveform`
        (only populated on a 0.5 s heartbeat and trimmed differently for CHROM),
        this trace keeps its exact time base so it can scroll smoothly to the right.
        """
        if len(self.buffer) < 12:
            return None
        arr = np.asarray(self.buffer, dtype=np.float64)
        t_all = arr[:, 0]
        best = None  # (span, priority, t_s, rgb_s)
        for prio, col in enumerate((1, 4, 7)):
            seg = self._continuous_segment(t_all, arr[:, col:col + 3], min_span=2.5)
            if seg is None:
                continue
            span = float(seg[0][-1] - seg[0][0])
            key = (span, -prio)
            if best is None or key > (best[0], best[1]):
                best = (span, -prio, seg[0], seg[1])
        if best is None:
            self._wave_cache = None
            return None

        t_s, rgb_s = best[2], best[3]
        t_end = float(t_s[-1])
        if self._wave_cache is not None and abs(t_end - self._wave_cache_end) < 1e-3:
            return self._wave_cache

        norm_rgb, tu, fs = self._resample(t_s, rgb_s)
        if norm_rgb is None:
            return self._wave_cache
        bvp = self._bvp_signal(norm_rgb, fs, "pos")
        if bvp is None or len(bvp) != len(tu):
            return self._wave_cache
        keep = tu >= tu[-1] - float(span_sec)
        seg_t, w = tu[keep], bvp[keep]
        if len(w) < 12 or seg_t[-1] - seg_t[0] < 1.5:
            return None

        w = w - np.mean(w)
        scale = float(np.percentile(np.abs(w), 95)) + 1e-9
        w_norm = np.clip(w / scale, -2.2, 2.2) * 0.68
        grid_t = np.linspace(seg_t[0], seg_t[-1], int(n_out))
        vals = np.interp(grid_t, seg_t, w_norm)

        res = self.result
        fresh = bool(res.valid and t_end - float(getattr(res, "t", 0.0) or 0.0) < 2.0)
        self._wave_cache = {
            "v": [round(float(x), 3) for x in vals],
            "t0": round(float(grid_t[0]), 2),
            "t1": round(float(grid_t[-1]), 2),
            "span": round(float(seg_t[-1] - seg_t[0]), 2),
            "fs": round(float(fs), 1),
            "sqi": round(float(res.sqi), 3),
            "fresh": fresh,
            "valid": bool(res.valid),
        }
        self._wave_cache_end = t_end
        return self._wave_cache
