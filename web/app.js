/* DMS dashboard frontend */
const $ = (id) => document.getElementById(id);
const LEVEL_NAMES = ["正常", "注意", "警告", "严重"];
const LEVEL_CLASS = ["normal", "l1", "l2", "l3"];
const LEVEL_COLORS = ["#22c55e", "#f59e0b", "#fb923c", "#ef4444"];

let liveChart = null;
let trainChart = null;
let paused = false;
let trainDataset = "cigdet";
let hasChart = typeof window.Chart !== "undefined";

function setText(id, text) {
  const el = $(id);
  if (el) el.textContent = text;
}
function num(v, digits = 0) {
  return typeof v === "number" && isFinite(v) ? v.toFixed(digits) : "--";
}
function pct(v) {
  return `${Math.round((v || 0) * 100)}%`;
}

function setBanner(top) {
  const banner = $("alert-banner");
  if (!banner) return;
  if (top) {
    const lv = Math.max(0, Math.min(3, top.level || 0));
    banner.className = `banner ${LEVEL_CLASS[lv]}`;
    banner.textContent = `L${top.level}  ${top.message}`;
  } else {
    banner.className = "banner normal";
    banner.textContent = "正常";
  }
}

function setTag(id, active, danger = false) {
  const el = $(id);
  if (!el) return;
  el.classList.toggle("active", !!active);
  el.classList.toggle("danger", !!danger && !!active);
}

function updateState(s) {
  if (!s || s.loading) {
    setText("warn", "初始化中…");
    return;
  }
  if (s.error) {
    setText("warn", `错误：${s.error}`);
    return;
  }

  setText("chip-driving", s.driving ? "行驶中" : "停车");
  setText("chip-fps", `FPS ${num(s.fps, 1)}`);
  setText("chip-quality", `光照 ${num(s.quality && s.quality.score, 0)}`);
  const calib = $("chip-calib");
  if (calib) calib.classList.toggle("hidden", !s.calibrating);

  setBanner(s.alerts && s.alerts.top);

  const f = s.fatigue || {};
  const score = Number(f.score || 0);
  setText("fatigue-score", num(score, 0));
  setText("fatigue-msg", f.message || "正常");
  setText("closed", `闭眼 ${num(f.closed, 1)}s`);
  setText("perclos", pct(f.perclos));
  setText("ear", num(s.face && s.face.ear, 2));
  setText("distraction", `${num(s.distraction && s.distraction.duration, 1)}s`);
  setText("yawns", `哈欠 ${f.yawns || 0} / 点头 ${f.nods || 0}`);
  setText("gaze", `视线 ${s.face ? s.face.gaze : "--"}`);

  const badge = $("fatigue-level");
  if (badge) {
    const lv = Math.max(0, Math.min(3, f.level || 0));
    badge.textContent = LEVEL_NAMES[lv];
    badge.className = `badge ${lv ? "l" + lv : ""}`;
  }
  const bar = $("fatigue-bar");
  if (bar) {
    bar.style.width = `${Math.max(0, Math.min(100, score))}%`;
    bar.style.background = LEVEL_COLORS[Math.max(0, Math.min(3, f.level || 0))];
  }

  const v = s.vitals || {};
  if (v.valid) {
    setText("hr", `${Math.round(v.hr)} bpm`);
    setText("hr-q", `SQI ${num(v.sqi, 2)}`);
  } else {
    setText("hr", "--");
    setText("hr-q", "");
  }

  setTag("tag-phone", s.behavior && s.behavior.phone > 0);
  setTag("tag-drink", s.behavior && s.behavior.drink);
  setTag("tag-smoke", s.behavior && s.behavior.smoke);
  setTag("tag-presence", s.presence && s.presence.level > 0, true);
  setTag("tag-emergency", s.emergency && s.emergency.level > 0, true);

  setText("quality", num(s.quality && s.quality.score, 0));
  setText("pose", `yaw ${num(s.face && s.face.yaw, 0)}°  pitch ${num(s.face && s.face.pitch, 0)}°`);
  setText("still", `${num(s.emergency && s.emergency.still, 1)}s`);
  setText("face-state", s.face && s.face.detected ? "人脸已检测" : "人脸丢失");

  const warnings = [];
  if (s.alerts && s.alerts.system) {
    s.alerts.system.forEach((e) => warnings.push(e.message));
  }
  if (s.emergency && s.emergency.level > 0) warnings.push(s.emergency.message);
  setText("warn", warnings.join(" | "));
}

function initLiveChart() {
  if (!hasChart || liveChart) return;
  const canvas = $("liveChart");
  if (!canvas) return;
  liveChart = new Chart(canvas.getContext("2d"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "疲劳指数",
          data: [],
          borderColor: "#22c55e",
          backgroundColor: "rgba(34,197,94,.12)",
          fill: true,
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 2,
        },
        {
          label: "PERCLOS %",
          data: [],
          borderColor: "#f59e0b",
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 1.5,
        },
        {
          label: "心率 bpm",
          data: [],
          borderColor: "#38bdf8",
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 1.5,
          yAxisID: "y1",
          spanGaps: true,
        },
      ],
    },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: {
          grid: { color: "#1a2532" },
          ticks: { color: "#64748b", maxTicksLimit: 6 },
        },
        y: {
          min: 0,
          max: 100,
          grid: { color: "#1a2532" },
          ticks: { color: "#64748b" },
        },
        y1: {
          position: "right",
          min: 40,
          max: 180,
          grid: { display: false },
          ticks: { color: "#38bdf8" },
        },
      },
      plugins: {
        legend: { labels: { color: "#94a3b8", boxWidth: 10, font: { size: 11 } } },
      },
    },
  });
}

async function refreshHistory() {
  try {
    const h = await fetch("/api/history").then((r) => r.json());
    if (!Array.isArray(h) || !h.length) return;
    initLiveChart();
    if (!liveChart) return;
    const tail = h.slice(-200);
    liveChart.data.labels = tail.map((x) => Number(x.t).toFixed(1));
    liveChart.data.datasets[0].data = tail.map((x) => x.fatigue);
    liveChart.data.datasets[1].data = tail.map((x) => x.perclos * 100);
    liveChart.data.datasets[2].data = tail.map((x) => (x.hr === null ? null : x.hr));
    liveChart.update("none");
  } catch (e) {
    /* ignore */
  }
}

async function refreshEvents() {
  try {
    const events = await fetch("/api/events").then((r) => r.json());
    const body = $("event-body");
    if (!body) return;
    body.innerHTML = "";
    setText("event-count", `${events.length} 事件`);
    if (!events.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 4;
      td.className = "muted";
      td.textContent = "暂无事件";
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    events.slice(0, 25).forEach((ev) => {
      const tr = document.createElement("tr");
      const time = document.createElement("td");
      time.textContent = `${Number(ev.t).toFixed(1)}s`;
      const level = document.createElement("td");
      level.className = `lv l${ev.level}`;
      level.textContent = `L${ev.level}`;
      const msg = document.createElement("td");
      msg.textContent = ev.message || ev.key;
      const evidence = document.createElement("td");
      evidence.className = "evidence";
      evidence.title = ev.evidence || "";
      evidence.textContent = ev.evidence || "";
      tr.append(time, level, msg, evidence);
      body.appendChild(tr);
    });
  } catch (e) {
    /* ignore */
  }
}

function initTrainChart() {
  if (!hasChart || trainChart) return;
  const canvas = $("trainChart");
  if (!canvas) return;
  trainChart = new Chart(canvas.getContext("2d"), {
    type: "line",
    data: { labels: [], datasets: [] },
    options: {
      animation: false,
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { color: "#1a2532" }, ticks: { color: "#64748b" } },
        y: {
          min: 0,
          max: 1,
          grid: { color: "#1a2532" },
          ticks: { color: "#64748b" },
        },
      },
      plugins: {
        legend: { labels: { color: "#94a3b8", boxWidth: 10, font: { size: 11 } } },
      },
    },
  });
}

function best(rows, key) {
  return rows && rows.length ? Math.max(...rows.map((r) => r[key] || 0)) : 0;
}
function last(rows, key) {
  return rows && rows.length ? rows[rows.length - 1][key] || 0 : 0;
}

async function loadTraining() {
  try {
    const t = await fetch(`/api/training?dataset=${trainDataset}`).then((r) => r.json());
    if (!t.available) {
      setText(
        "train-status",
        `尚未训练 ${trainDataset}（运行 tools/train_smoke.py --prefix ${trainDataset}）`
      );
      if (trainChart) {
        trainChart.data.labels = [];
        trainChart.data.datasets = [];
        trainChart.update("none");
      }
      return;
    }
    const runs = t.runs || {};
    const base = runs.baseline || [];
    const aug = runs.aug || [];
    const small = runs.small || [];
    const source = small.length ? small : aug.length ? aug : base;
    const epochs = source.map((r) => r.epoch);

    initTrainChart();
    if (trainChart) {
      const datasets = [];
      const mk = (rows, key, label, color, dashed) => {
        if (!rows.length) return;
        const map = new Map(rows.map((r) => [r.epoch, r[key]]));
        datasets.push({
          label,
          data: epochs.map((e) => (map.has(e) ? map.get(e) : null)),
          borderColor: color,
          borderDash: dashed ? [5, 4] : [],
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 2,
          spanGaps: true,
        });
      };
      mk(base, "mAP50", "baseline mAP50", "#64748b", false);
      mk(aug, "mAP50", "增强 mAP50", "#22c55e", false);
      mk(small, "mAP50", "960 小目标 mAP50", "#38bdf8", false);
      mk(base, "mAP50_95", "baseline mAP50-95", "#94a3b8", true);
      mk(aug, "mAP50_95", "增强 mAP50-95", "#22c55e", true);
      mk(small, "mAP50_95", "960 小目标 mAP50-95", "#0ea5e9", true);
      trainChart.data.labels = epochs;
      trainChart.data.datasets = datasets;
      trainChart.update("none");
    }

    setText(
      "train-status",
      `${trainDataset}：baseline ${base.length ? base.length + " ep" : "无"} / aug ${aug.length ? aug.length + " ep" : "无"} / small ${small.length ? small.length + " ep" : "无"}`
    );
    const summary = $("train-summary");
    if (summary) {
      const b50 = best(base, "mAP50");
      const a50 = best(aug, "mAP50");
      const s50 = best(small, "mAP50");
      const b95 = best(base, "mAP50_95");
      const a95 = best(aug, "mAP50_95");
      const s95 = best(small, "mAP50_95");
      const delta = a50 && b50 ? ((a50 - b50) * 100).toFixed(1) : "--";
      const deltaSmall = s50 && b50 ? ((s50 - b50) * 100).toFixed(1) : "--";
      summary.innerHTML =
        `<span>baseline mAP50 <b>${(b50 * 100).toFixed(1)}%</b></span>` +
        `<span>增强 mAP50 <b>${(a50 * 100).toFixed(1)}%</b></span>` +
        (small.length
          ? `<span>960 小目标 mAP50 <b>${(s50 * 100).toFixed(1)}%</b></span>`
          : "") +
        `<span>Δ 增强 <b>${delta}%</b></span>` +
        (small.length ? `<span>Δ 小目标 <b>${deltaSmall}%</b></span>` : "") +
        `<span>baseline mAP50-95 <b>${(b95 * 100).toFixed(1)}%</b></span>` +
        `<span>增强 mAP50-95 <b>${(a95 * 100).toFixed(1)}%</b></span>` +
        (small.length
          ? `<span>小目标 mAP50-95 <b>${(s95 * 100).toFixed(1)}%</b></span>`
          : "");
    }
  } catch (e) {
    setText("train-status", "训练数据读取失败");
  }
}

async function loadAugPreview() {
  try {
    const r = await fetch("/api/aug_preview");
    if (!r.ok) return;
    const img = $("aug-preview");
    const empty = $("aug-empty");
    if (img) {
      img.src = `/api/aug_preview?ts=${Date.now()}`;
      img.style.display = "block";
    }
    if (empty) empty.style.display = "none";
  } catch (e) {
    /* ignore */
  }
}

async function tick() {
  try {
    const s = await fetch("/api/state").then((r) => r.json());
    updateState(s);
  } catch (e) {
    /* ignore */
  }
}

document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const action = btn.dataset.action;
    try {
      const r = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      });
      if (!r.ok) return;
      if (action === "pause") {
        paused = !paused;
        btn.textContent = paused ? "继续" : "暂停";
      }
    } catch (e) {
      /* ignore */
    }
  });
});

if (!hasChart) {
  document.querySelectorAll(".chart-wrap").forEach((el) => {
    el.innerHTML = '<div class="muted">Chart.js 未加载（检查网络）</div>';
  });
}

const datasetSelect = $("train-dataset");
if (datasetSelect) {
  datasetSelect.value = trainDataset;
  datasetSelect.addEventListener("change", () => {
    trainDataset = datasetSelect.value;
    loadTraining();
  });
}

tick();
refreshHistory();
refreshEvents();
loadTraining();
loadAugPreview();
setInterval(tick, 500);
setInterval(refreshHistory, 1000);
setInterval(refreshEvents, 1500);
setInterval(loadTraining, 30000);
