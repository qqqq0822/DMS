"""Local Qwen summaries, isolated from the video inference environment."""
import csv
import atexit
import re
import select
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.getenv("DMS_QWEN_RUNTIME", "/mnt/d/LLM_work/component-agent/.runtime"))
MODEL = Path(os.getenv("DMS_QWEN_MODEL", RUNTIME / "models/qwen-2.5-3b"))
PYTHON = Path(os.getenv("DMS_QWEN_PYTHON", Path.home() / ".venvs/wcgs/bin/python"))
WORKER = ROOT / "tools/qwen_summary.py"
_lock = threading.Lock()
_worker = _deps = _idle = None

# AlertEvent.key -> human category label. Raw message strings (e.g. four different
# fatigue texts) are folded into one stable category so counts are meaningful.
CATEGORY_LABELS = {
    "emergency": "突发无反应风险",
    "face_lost": "人脸丢失/离位",
    "fatigue": "疲劳",
    "phone": "手机使用/通话",
    "distraction": "注意力分散",
    "drinking": "疑似喝水",
    "smoking": "疑似抽烟",
    "hr_abnormal": "心率异常参考",
}

# Keywords that must not appear in model output when the corresponding category
# never occurred in the input. Used for deterministic hallucination screening.
CATEGORY_KEYWORDS = {
    "smoking": ("抽烟", "香烟", "吸烟"),
    "drinking": ("喝水", "饮水", "水杯"),
    "phone": ("手机", "打电话", "通话", "贴耳", "接打电话", "玩手机"),
    "fatigue": ("疲劳", "闭眼", "哈欠", "点头", "perclos"),
    "distraction": ("分心", "注意力分散", "视线偏离", "向左看", "向右看", "左右看", "张望", "转头"),
    "face_lost": ("离位", "人脸丢失"),
    "hr_abnormal": ("心率", "心跳", "bpm"),
    "emergency": ("无反应", "突发", "失去意识"),
}

LEVEL_TEXT = {1: "L1提示", 2: "L2警告", 3: "L3严重"}

# Actionable, driver-facing advice per category. Each entry deliberately avoids
# naming keywords of other categories so it also passes _violations cleanly.
DRIVING_ADVICE = {
    "fatigue": "出现困倦迹象时应尽快到服务区或安全地点停车休息，不要硬撑赶路，恢复精神后再继续行驶",
    "phone": "行车中请勿手持使用手机或接打电话，确有通话需求时使用车载免提，或提前到安全区域停车处理",
    "distraction": "驾驶时保持视线关注前方路况，减少长时间或频繁左右转头、张望，提前设置好导航与车内设备再做与驾驶无关的事",
    "smoking": "行车过程中请勿吸烟，有吸烟需求时请先将车辆停靠至安全区域",
    "drinking": "建议提前在停车时补充水分，行车途中不要单手长时间离开方向盘，如需饮水请先安全停靠",
    "face_lost": "行车时请保持端正坐姿并面向前方，避免长时间身体前倾或偏离驾驶位",
    "emergency": "若驾驶员出现意识不清或无法操作车辆的情况，应立即靠边安全停车、开启双闪并寻求救援，切勿继续驾驶",
    "hr_abnormal": "若途中感到胸闷、心悸或明显不适，请尽快安全停车休息，必要时及时就医，不要勉强驾驶",
}

# Technical review jargon that turns driver coaching into system debugging notes.
META_PHRASES = ("系统提示", "算法疑似", "回放", "核对", "误报", "结合画面", "画面光线", "光线条件")

# Merge consecutive rows of the same category into one episode when they occur
# within this gap. Top-alert switching causes interleaved repeat rows.
EPISODE_GAP_SEC = 10.0

# Whitelist numeric metrics from evidence strings; raw evidence text is NEVER
# forwarded to the model (may contain arbitrary or identifying strings).
EVIDENCE_PATTERNS = (
    ("PERCLOS百分比", re.compile(r"PERCLOS\s*([0-9.]+)%"), 100.0),
    ("闭眼秒数", re.compile(r"闭眼\s*([0-9.]+)s"), 60.0),
    ("心率bpm", re.compile(r"([0-9]{2,3})\s*bpm"), 250.0),
    ("俯仰角度", re.compile(r"俯仰\s*(-?[0-9.]+)°"), 90.0),
    ("疲劳指数", re.compile(r"指数\s*([0-9.]+)"), 100.0),
)


def _metric_peaks(evidences):
    peaks = {}
    for text in evidences:
        if not text:
            continue
        for name, pattern, limit in EVIDENCE_PATTERNS:
            m = pattern.search(text)
            if not m:
                continue
            val = abs(float(m.group(1))) if name == "俯仰角度" else float(m.group(1))
            if val <= limit and (name not in peaks or val > peaks[name]):
                peaks[name] = val
    return {k: round(v, 1) for k, v in peaks.items()}


def build_episodes(rows):
    """Fold (t, level, label, evidence, cat) tuples into per-category episodes."""
    by_cat = {}
    for t, level, label, ev, cat in rows:
        by_cat.setdefault(cat or label or "other", []).append((t, level, label, ev))

    episodes = []
    for cat, items in by_cat.items():
        items.sort(key=lambda r: r[0])
        cur = None
        for t, level, label, ev in items:
            if cur is None or t - cur["last_t"] > EPISODE_GAP_SEC:
                if cur is not None:
                    episodes.append(cur)
                cur = {
                    "cat": cat, "label": CATEGORY_LABELS.get(cat, label or cat),
                    "start": t, "last_t": t, "max_level": level, "records": 1,
                    "evidences": [ev],
                }
            else:
                cur["last_t"] = t
                cur["max_level"] = max(cur["max_level"], level)
                cur["records"] += 1
                cur["evidences"].append(ev)
        if cur is not None:
            episodes.append(cur)

    episodes.sort(key=lambda e: (e["start"], e["last_t"]))
    return episodes


def _fallback_summary(f):
    """Deterministic driver-facing summary if model output fails guardrails twice."""
    dur = f.get("监测总时长")
    stats = f["风险概况"]
    advices = f.get("驾驶建议参考") or ["继续保持专注驾驶、控制车速并与前车保持安全距离"]
    if not isinstance(stats, list):
        return (
            "总体情况：" + (f"本次监测约{dur}，" if dur else "本次监测中，") +
            "驾驶员整体驾驶表现平稳，未出现明显危险驾驶行为，但仍需保持警惕，平稳不代表绝对安全。\n"
            "驾驶建议：" + advices[0] + "，并注意适时停车休息。"
        )
    lines = [
        "总体情况：" + (f"本次监测时长{dur}，" if dur else "本次监测中，") +
        "驾驶员出现以下需要注意的行为表现：" + "；".join(stats[:3]) + "，对行车安全有一定影响。",
        "重点时段：" + "；".join(f["重点时段"][:3]) + "。这些时刻的风险行为若持续，容易降低对路况变化的反应能力。",
        "驾驶建议：" + "；".join(advices[:3]) + "。",
    ]
    return "\n".join(lines)


def facts(log, duration=None):
    raw_rows = []
    with log.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["time_sec"])
                level = int(row["level"])
            except (TypeError, ValueError, KeyError):
                continue
            raw_rows.append((t, level, row.get("message", ""), row.get("evidence", ""), row.get("event", "")))

    raw_rows.sort(key=lambda r: r[0])
    norm_rows = [(t, lv, msg, ev, ev_key or msg) for t, lv, msg, ev, ev_key in raw_rows]
    episodes = build_episodes(norm_rows)

    # Also keep legacy message counts and first-12 timeline for API compatibility.
    msg_counts = Counter(r[2] for r in raw_rows)
    legacy_timeline = [[round(r[0], 2), r[1], r[2]] for r in raw_rows[:12]]

    cat_stats = {}
    for ep in episodes:
        entry = cat_stats.setdefault(ep["cat"], {
            "label": ep["label"], "episodes": 0, "max_level": 0, "records": 0, "eps": [],
        })
        entry["episodes"] += 1
        entry["max_level"] = max(entry["max_level"], ep["max_level"])
        entry["records"] += ep["records"]
        entry["eps"].append(ep)

    risk_overview = []
    for cat, st in sorted(cat_stats.items(), key=lambda kv: (-kv[1]["max_level"], -kv[1]["episodes"])):
        lvl_counts = Counter(ep["max_level"] for ep in st["eps"])
        dist = "、".join(f"{LEVEL_TEXT[lv]}{lvl_counts[lv]}个" for lv in (3, 2, 1) if lvl_counts.get(lv))
        risk_overview.append(
            f"{st['label']}：共{st['episodes']}个时段（其中{dist}），最高等级为{LEVEL_TEXT[st['max_level']]}"
        )

    # Python pre-selects at most 3 non-overlapping episodes (category-diverse first),
    # so the LLM never has to scan a long raw timeline or do arithmetic.
    def ep_span(ep):
        return ep["last_t"] - ep["start"]

    ranked_eps = sorted(episodes, key=lambda e: (-e["max_level"], -ep_span(e)))
    picked, seen_cats = [], set()
    for want_new_cat in (True, False):
        for ep in ranked_eps:
            if len(picked) >= 3:
                break
            if want_new_cat and ep["cat"] in seen_cats:
                continue
            if any(not (ep["last_t"] < p["start"] or ep["start"] > p["last_t"]) for p in picked):
                continue
            picked.append(ep)
            seen_cats.add(ep["cat"])
    picked.sort(key=lambda e: e["start"])

    focus_list = []
    for ep in picked:
        span = ep_span(ep)
        when = f"约{ep['start']:.0f}秒至{ep['last_t']:.0f}秒" if span >= 2 else f"约{ep['start']:.0f}秒处"
        parts = [
            ep["label"],
            LEVEL_TEXT[ep["max_level"]],
            f"跨度约{span:.0f}秒" if span >= 3 else "持续较短",
        ]
        peaks = _metric_peaks(ep["evidences"])
        for k in list(peaks)[:1]:
            unit = "%" if k == "PERCLOS百分比" else ("秒" if k == "闭眼秒数" else ("度" if k == "俯仰角度" else ""))
            label = "PERCLOS" if k == "PERCLOS百分比" else k
            parts.append(f"{label}最高约{peaks[k]:g}{unit}")
        focus_list.append(f"{when}（{ '，'.join(parts) }）")

    advice_list = [
        DRIVING_ADVICE[cat] for cat, _ in sorted(
            cat_stats.items(), key=lambda kv: (-kv[1]["max_level"], -kv[1]["episodes"]))
        if cat in DRIVING_ADVICE
    ]
    payload = {
        "风险概况": risk_overview if risk_overview else "全程未触发主告警",
        "重点时段": focus_list,
        "驾驶建议参考": advice_list[:4] if advice_list else [
            "继续保持专注驾驶、控制车速并与前车保持安全距离，长途行车注意适时休息"
        ],
    }
    if duration:
        payload["监测总时长"] = f"约{float(duration):.0f}秒（约{float(duration)/60:.1f}分钟）"

    payload["_meta"] = {
        "stats": [
            {"label": st["label"], "episodes": st["episodes"], "max_level": st["max_level"], "records": st["records"]}
            for st in sorted(cat_stats.values(), key=lambda s: (-s["max_level"], -s["episodes"]))
        ],
        "episodes": [
            {
                "start": round(ep["start"], 1), "end": round(ep["last_t"], 1),
                "level": ep["max_level"], "label": ep["label"], "records": ep["records"],
            }
            for ep in sorted(episodes, key=lambda e: (-e["max_level"], -e["start"]))[:30]
        ],
        "counts": dict(msg_counts),
        "timeline": legacy_timeline,
        "has_alerts": bool(episodes),
        "categories": {ep["cat"] for ep in episodes},
    }
    return payload


# Keep return shape of facts(log) clean for callers/tests that serialize it.
def public_facts(log, duration=None):
    data = facts(log, duration)
    meta = data.pop("_meta")
    return data, meta


def _clean_text(text):
    text = (text or "").replace("\\n", "\n").replace("/n", "\n")
    text = (text.replace("**", "").replace("`", "")
            .replace("总体评估：", "总体情况：").replace("重点回顾：", "重点时段："))
    # Normalize legacy/third-segment headings to driver-facing coaching.
    text = re.sub(r"(?m)^(复核建议|安全建议|建议|行车建议)\s*[:：]", "驾驶建议：", text)
    # Remove meta-phrases like "第一段" / "第二段建议可以参考..." that 3B models echo.
    text = re.sub(r"第[一二三四]段[，,：:]?", "", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines).strip()


def _violations(text, present_categories, has_alerts):
    low = text.lower()
    bad = []
    for cat, words in CATEGORY_KEYWORDS.items():
        if cat in present_categories:
            continue
        for w in words:
            if w.lower() in low:
                bad.append(w)
    if not has_alerts:
        for cat, words in CATEGORY_KEYWORDS.items():
            for w in words:
                if w.lower() in low and w not in bad:
                    bad.append(w)
        for w in ("抽烟", "手机", "疲劳", "喝水", "分心"):
            if w in text and w not in bad:
                bad.append(w)
    return sorted(set(bad))


def start_worker():
    global _deps
    if not PYTHON.is_file() or not (MODEL / "config.json").is_file():
        raise RuntimeError("本机 Qwen 模型或 Python 环境未找到，请检查路径")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    # On WSL, importing thousands of files directly from NTFS is slow.
    bundle = RUNTIME / "wsl-packages.tar"
    if bundle.is_file():
        _deps = tempfile.TemporaryDirectory(prefix="dms-inference-")
        subprocess.run(["tar", "-xf", str(bundle), "-C", _deps.name], check=True, timeout=30)
        env["PYTHONPATH"] = _deps.name
    elif (RUNTIME / "wsl_packages").is_dir():
        env["PYTHONPATH"] = str(RUNTIME / "wsl_packages")
    return subprocess.Popen([str(PYTHON), "-B", str(WORKER), str(MODEL)], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf8")


def stop_worker():
    global _worker, _deps, _idle
    if _idle:
        _idle.cancel()
        _idle = None
    if _worker:
        _worker.terminate()
        try:
            _worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _worker.kill()
            _worker.wait()
        _worker.stdin.close()
        _worker.stdout.close()
        _worker = None
    if _deps:
        _deps.cleanup()
        _deps = None


atexit.register(stop_worker)


def release_idle():
    with _lock:
        if threading.current_thread() is _idle:
            stop_worker()


def infer(payload):
    global _worker, _idle
    try:
        if _worker is None or _worker.poll() is not None:
            stop_worker()
            _worker = start_worker()
        if _idle:
            _idle.cancel()
        _worker.stdin.write(payload + "\n")
        _worker.stdin.flush()
        if not select.select([_worker.stdout], [], [], 180)[0]:
            raise RuntimeError("模型加载超时，请重试")
        line = _worker.stdout.readline()
        if not line:
            raise RuntimeError("本机 Qwen 推理失败，请检查显存及模型依赖")
        output = json.loads(line)
        if not output.get("summary"):
            raise RuntimeError("模型未返回总结，请重试")
        _idle = threading.Timer(300, release_idle)
        _idle.daemon = True
        _idle.start()
        return output
    except Exception:
        stop_worker()
        raise


def summarize(log, folder, duration=None):
    payload_dict, meta = public_facts(log, duration)
    payload = json.dumps(payload_dict, ensure_ascii=False)
    digest = hashlib.sha256(
        WORKER.read_bytes() + Path(__file__).read_bytes() + str(MODEL).encode() + payload.encode()
    ).hexdigest()
    dest = folder / (digest + ".json")
    with _lock:
        if dest.exists():
            return json.loads(dest.read_text(encoding="utf8"))

        allowed_floats = [abs(float(x)) for x in re.findall(r"\d+(?:\.\d+)?", payload)]

        def near_allowed(val):
            return any(abs(val - f) <= 1.0 for f in allowed_floats)

        def check(text):
            bad = _violations(text, meta["categories"], meta["has_alerts"])
            meta_found = [w for w in META_PHRASES if w in text]
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if bad or meta_found or len(text) < 20 or len(lines) != len(set(lines)):
                return bad + meta_found or ["重复或空泛"]
            # Guard against borrowing durations from examples or fabricating spans.
            if "监测总时长" not in data and re.search(r"(监测|本次)[^。]{0,10}时长[^。]{0,8}\d", text):
                return ["编造了未提供的监测总时长"]
            if meta["has_alerts"]:
                if not all(k in text for k in ("总体", "重点时段", "驾驶建议")):
                    return ["缺少必要段落"]
                seg = text.split("重点时段", 1)[1].split("驾驶建议", 1)[0]
                cited = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*秒", seg)]
                unknown = [c for c in cited if not near_allowed(c)]
                if unknown:
                    return [f"引用了输入中不存在的时间点{unknown[:2]}"]
            elif "驾驶建议" not in text:
                return ["缺少驾驶建议"]
            return []

        data = json.loads(payload)
        text = _clean_text(infer(payload)["summary"])
        bad = check(text)
        if bad:
            correction = dict(data)
            correction["修改要求"] = (
                f"上次输出不合格（问题：{'、'.join(bad[:3])}）。请作为驾驶安全教练重写：面向驾驶员评价其驾驶行为并给安全驾驶建议，"
                "有告警时严格输出‘总体情况：’‘重点时段：’‘驾驶建议：’三行，重点时段只从给定‘重点时段’列表选用最多3条且不改动时间数字；"
                "无告警时只输出‘总体情况：’‘驾驶建议：’两行且不提任何具体风险动作。"
                "绝不出现‘系统提示’‘回放’‘核对’‘误报’等复盘核对用语，也不提输入中未发生的类别。"
            )
            text2 = _clean_text(infer(json.dumps(correction, ensure_ascii=False))["summary"])
            if not check(text2):
                text = text2
            else:
                text = _fallback_summary(data)

        result = {
            "summary": text,
            "model": "Qwen2.5-3B-Instruct",
            "counts": meta["counts"],
            "timeline": meta["timeline"],
            "stats": meta["stats"],
            "episodes": meta["episodes"],
        }
        folder.mkdir(parents=True, exist_ok=True)
        staging = dest.with_suffix(".tmp")
        staging.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        staging.replace(dest)
        return result
