"""Central configuration for the DMS demo.

All thresholds live here so the demo can be tuned without touching logic code.
"""

CFG = {
    "source": {
        "type": "video",          # camera | video | rtsp
        "path": "data/demo.mp4",
        "width": 640,
        "height": 480,
        "loop": True,
        "show": True,
    },
    "objects": {
        "enabled": True,
        "model": "yolo11n.pt",
        "detail_model": "yolo11s.pt",
        "detail_size": 800,
        "interval": 5,            # run the object branch every N frames
        "conf": 0.35,
        "device": "0",           # Ultralytics GPU index; use "cpu" to fall back
        "classes": [39, 41, 67],  # COCO: bottle, cup, cell phone
        "custom_model": "weights/cigdet_aug_best.pt",  # released cigarette detector
        "custom_conf": 0.35,
    },
    "output": {
        "video": "data/output/annotated.mp4",
        "events_dir": "data/logs",
        "snapshots_dir": "data/snapshots",
    },
    "quality": {
        "luma_dark": 40,
        "luma_bright": 220,
        "over_ratio": 0.15,
        "under_ratio": 0.20,
        "enhance_below": 60,
        "suspend_below": 30,
    },
    "eye": {
        "ear_closed": 0.21,
        "closed_alert_sec": 1.5,
        "perclos_window_sec": 30,
        "perclos_alert": 0.35,
        "perclos_severe_min_sec": 15.0,  # valid observations before ratio alone can trigger L3
        "max_sample_gap_sec": 0.5,
        "blink_min_ms": 80,
        "blink_max_ms": 400,
    },
    "mouth": {
        "mar_yawn": 0.40,        # 张口进入阈值（原 0.48，普通哈欠峰值常落在 0.40~0.48）
        "yawn_min_sec": 0.65,    # 最短张口持续秒数（原 1.0）
        "yawn_window_sec": 60,   # 疲劳计分用的近 1 分钟窗口；界面“哈欠次数”为累计值
        "yawn_count_alert": 3,
    },
    "nod": {
        "pitch_thresh": 3.5,     # 相对自适应中立位抬升阈值（原固定 5.0）
        "min_sec": 0.08,         # 最短点头时长，兼容低帧率快点头
        "max_sec": 2.2,          # 允许慢速疲劳点头（原 1.5 会滤掉微睡眠点头）
        "cooldown": 0.3,
    },
    "head": {
        "yaw_distract_deg": 25,
        "pitch_down_deg": 20,
        "distract_sec": 1.5,
        # 左右看（驾驶员自身左右）：转头或眼球左右瞟均可触发
        "side_yaw_deg": 20.0,        # 相对中立位偏航超过 20° 算转头看侧方
        "side_gaze_dx": 0.13,        # 虹膜水平偏移（基线校正后，单位眼宽）超过 0.13 算左右瞟
        "side_min_sec": 0.6,         # 单侧持续 0.6s 触发 L1 提醒
        "side_grace_sec": 0.35,      # 0.35s 内姿态回落不清零持续计时
        "side_l2_sec": 2.5,          # 单侧持续 2.5s 升 L2
        "side_look_window_sec": 20.0,# 统计频繁左右交替的时间窗
        "side_look_switch_count": 4, # 20s 内左右方向切换 >=4 次判“频繁左右张望”
        "side_count_min_sec": 0.4,   # 片段持续满 0.4s 计一次有效左右看
    },
    "pose_interval": 3,  # 0 disables upper body cues
    "phone": {
        # 贴耳且有持握佐证或清晰的手机侧面才算打电话，其余归为玩手机。
        "call_confirm_sec": 0.75,
        "play_confirm_sec": 0.4,     # 手机持续出现 0.4s 确认“玩手机”（L1）
        "phone_grace_sec": 0.5,      # 手机动作漏检保持/续接宽限秒数（保持与恢复用同一阈值）
        "call_ear_dist": 0.08,       # 手机框到耳侧关键点的最大间隙（脸宽倍数）
        "hand_ear_dist": 0.45,
        "duration_sec": 2.0,         # 玩手机/打电话持续 2.0s 升 L2
    },
    "behavior": {
        "grace_sec": 0.4,
        "smoke_hand_hold_sec": 1.5,
        "smoke_sec": 0.35,
        "mouth_dist": 0.30,
        "drink_sec": 0.5,
        "smoke_contacts": 3,
        "contact_gap_sec": 1.0,
        "smoke_window_sec": 30,
        # Mouth-open suppression (teeth / inner lip edges mimic a cigarette shaft).
        "mouth_open_gap_enter": 0.115,  # inner lip gap / face width to enter open-mouth gate
        "mouth_open_gap_exit": 0.09,    # must fall below this to release
        "mouth_open_mar_enter": 0.30,
        "mouth_open_mar_exit": 0.22,
        "smoke_open_cig_conf": 0.55,    # wide-open mouth still requires strong cig box + hand at lips
        "smoke_open_hand_dist": 0.24,
        "smoke_cig_hand_conf": 0.40,    # mouth relaxed: cig near mouth + hand near mouth
        "smoke_cig_solo_conf": 0.55,    # mouth relaxed, no hand nearby: high-conf cig only (叼烟)
    },
    "presence": {
        "face_lost_sec": 2.0,
    },
    "rppg": {
        "window_sec": 15,          # sliding analysis window
        "min_window_sec": 6.0,     # continuous clean segment needed before first estimate
        "update_sec": 0.5,         # estimate every 0.5 s once warm
        "max_gap_sec": 0.5,        # short sample dropouts bridged by interpolation
        "reset_gap_sec": 1.5,      # only a >1.5 s break clears the buffer
        "segment_gap_sec": 1.0,    # ignore data older than a >1 s gap inside the window
        "min_fs": 7.0,             # minimum effective sampling rate (Hz)
        "band_low_hz": 0.75,       # 45 bpm
        "band_high_hz": 2.6,       # 156 bpm
        "min_sqi": 0.25,           # combined main-lobe + autocorrelation SQI
        "min_peak_share": 0.12,    # main-lobe power share floor
        "pause_motion_deg": 5.0,   # per-frame head rotation jump; bad frame skipped, buffer kept
        "hr_min": 45,
        "hr_max": 150,
        "min_quality": 25,
        "hold_history_sec": 8.0,   # robust smoothing horizon for valid estimates
    },
    "motion": {
        "head_delta_deg": 0.5,
        "face_shift_norm": 0.002,
        "hand_shift_norm": 0.003,
    },
    "emergency": {
        "tilt_deg": 24,
        "tilt_sec": 2.0,
        "still_l1_sec": 10,
        "still_l2_sec": 20,
        "still_l3_sec": 30,
        "acknowledge_cooldown_sec": 30,
        "face_lost_l3_sec": 10,
    },
    "alert": {
        "cooldown_sec": 3,
        "sound_min_level": 2,
    },
}


def get(section: str, key: str, default=None):
    return CFG.get(section, {}).get(key, default)
