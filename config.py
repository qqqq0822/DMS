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
        "blink_min_ms": 80,
        "blink_max_ms": 400,
    },
    "mouth": {
        "mar_yawn": 0.48,
        "yawn_min_sec": 1.0,
        "yawn_window_sec": 60,
        "yawn_count_alert": 3,
    },
    "head": {
        "yaw_distract_deg": 30,
        "pitch_down_deg": 20,
        "distract_sec": 1.5,
    },
    "phone": {
        "hand_ear_dist": 0.45,
        "duration_sec": 2.0,
    },
    "behavior": {
        "mouth_dist": 0.30,
        "drink_sec": 1.0,
        "smoke_contacts": 3,
        "smoke_window_sec": 30,
    },
    "presence": {
        "face_lost_sec": 2.0,
    },
    "rppg": {
        "window_sec": 15,
        "update_sec": 1.0,
        "band_low_hz": 0.7,
        "band_high_hz": 3.5,
        "min_sqi": 0.20,
        "pause_motion_deg": 3.0,
        "hr_min": 40,
        "hr_max": 180,
        "min_quality": 30,
    },
    "motion": {
        "head_delta_deg": 0.5,
        "face_shift_norm": 0.002,
        "hand_shift_norm": 0.003,
    },
    "emergency": {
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
