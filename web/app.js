/* DMS dashboard frontend */
const $ = (id) => document.getElementById(id);
const LEVEL_NAMES = ["正常", "注意", "警告", "严重"];
const LEVEL_CLASS = ["normal", "l1", "l2", "l3"];

let liveChart = null;
let trainChart = null;
let paused = false;
let ended = false;
let switching = false;
let currentRun = null;
let trainDataset = "cigdet";
let hasChart = typeof window.Chart !== "undefined";
window.addEventListener("charts-ready", () => {
  hasChart = true;
  refreshHistory();
  loadTraining();
});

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
    banner.textContent = ended ? "检测完成" : "暂无告警";
  }
}

function setTag(id, active, danger = false) {
  const el = $(id);
  if (!el) return;
  el.classList.toggle("active", !!active);
  el.classList.toggle("danger", !!danger && !!active);
}

let pulseFrame = "", pulseTime = 0;
function renderPulse(s) {
  const id = [s.run_id,s.idx,s.t,s.paused,s.ended].join("/");
  const now = performance.now();
  if (id !== pulseFrame) { pulseFrame = id; pulseTime = now; }
  const v = s.vitals || {}, last = v.last_estimate;
  const stopped = s.ended || s.paused;
  const lag = stopped ? 0 : (now-pulseTime)/1000;
  const age = last ? Math.max(0,s.t-last.t)+lag : Infinity;
  const live = !!(v.valid && v.hr > 0 && s.face?.detected && !stopped && lag < 2);
  const recent = !!(!live && last && age <= 8 && s.face?.detected && !(s.ended && s.browser_camera));
  const reason = s.ended ? "检测已结束" : s.paused ? "已暂停" : lag >= 2 ? "画面中断" : v.message || "等待采样";
  $("hr").classList.toggle("history-value",recent);
  $("hr").classList.toggle("live-value",live);
  setText("hr-label", live ? "实时心率" : recent ? "上次估算" : "心率估算");
  setText("hr",live ? Math.round(v.hr)+" bpm" : recent ? last.hr+" bpm" : "--");
  if (live) {
    setText("hr-q",(v.regions > 1 ? "多区域一致" : "单区域估算")+" · SQI "+num(v.sqi,2));
  } else if (recent) {
    const when = stopped ? "第 "+num(last.t,1)+" 秒" : Math.ceil(age)+" 秒前";
    setText("hr-q",when+" · "+reason);
  } else setText("hr-q",reason);
}

let lastHrWave = null, lastHrWaveReason = "";
function drawHrWave(wave, reason = "") {
  const canvas = $("hr-wave");
  if (!canvas) return;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  // Grid: center line + subtle quarter lines and 2s ticks.
  ctx.strokeStyle = "rgba(100,116,139,0.12)";
  ctx.lineWidth = 1;
  for (const fy of [0.2, 0.8]) {
    ctx.beginPath(); ctx.moveTo(0, H * fy); ctx.lineTo(W, H * fy); ctx.stroke();
  }
  const span = wave && wave.span ? Math.max(2, wave.span) : 8;
  ctx.setLineDash([3, 4]);
  ctx.strokeStyle = "rgba(100,116,139,0.22)";
  ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
  ctx.setLineDash([]);

  const tag = $("hr-wave-tag");
  if (!wave || !Array.isArray(wave.v) || wave.v.length < 8) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(reason && reason !== "等待采样" ? `暂无波形 · ${reason}` : "波形采集中…（保持面部朝向镜头）", W / 2, H / 2 + 4);
    if (tag) tag.textContent = "rPPG · POS";
    return;
  }

  const vals = wave.v, n = vals.length;
  const padY = H * 0.12;
  const yOf = (v) => H / 2 - Math.max(-1.6, Math.min(1.6, v)) * (H / 2 - padY);
  const xOf = (i) => (i / (n - 1)) * W;
  const fresh = !!wave.fresh;
  const lineColor = fresh ? "#e5486b" : "#d98a1f";

  // Soft area fill under the pulse trace.
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, fresh ? "rgba(229,72,107,0.22)" : "rgba(217,138,31,0.18)");
  grad.addColorStop(1, "rgba(229,72,107,0.01)");
  ctx.beginPath();
  ctx.moveTo(0, H);
  for (let i = 0; i < n; i++) ctx.lineTo(xOf(i), yOf(vals[i]));
  ctx.lineTo(W, H);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    if (i === 0) ctx.moveTo(xOf(i), yOf(vals[i]));
    else ctx.lineTo(xOf(i), yOf(vals[i]));
  }
  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.stroke();

  const ex = xOf(n - 1), ey = yOf(vals[n - 1]);
  ctx.beginPath(); ctx.arc(ex - 1.5, ey, 3, 0, Math.PI * 2);
  ctx.fillStyle = lineColor; ctx.fill();

  ctx.fillStyle = "#94a3b8";
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`-${wave.span || span}s`, 4, H - 4);
  ctx.textAlign = "right";
  ctx.fillText("现在", W - 5, H - 4);

  if (tag) {
    tag.textContent = fresh ? `信号良好 · SQI ${num(wave.sqi, 2)}` : "信号中断保持中";
    tag.style.color = fresh ? "#08765d" : "#b45309";
  }
}

// ---- Attention heatmap (driver egocentric field of view, last 60 s) ----
const ATTN_WIN_SEC = 60;
const ATTN_X0 = -45, ATTN_X1 = 45, ATTN_Y0 = -28, ATTN_Y1 = 32;
let gazeTrail = [], lastGazeSampleT = -1e9, gazeRunId = "", attnLastDraw = 0;
const HEAT_NX = 48, HEAT_NY = 32;
const heatOff = document.createElement("canvas");
heatOff.width = HEAT_NX; heatOff.height = HEAT_NY;
const heatOffCtx = heatOff.getContext("2d");
const heatImg = heatOffCtx.createImageData(HEAT_NX, HEAT_NY);
const heatGrid = new Float32Array(HEAT_NX * HEAT_NY);

const HEAT_LUT = (() => {
  const stops = [
    [0.00, [43, 108, 255], 0],
    [0.07, [43, 108, 255], 65],
    [0.25, [0, 212, 200], 125],
    [0.45, [60, 232, 130], 165],
    [0.65, [255, 212, 59], 195],
    [0.85, [255, 138, 61], 215],
    [1.00, [255, 59, 78], 230],
  ];
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0, a0] = stops[k], [t1, c1, a1] = stops[k + 1];
    const f = Math.max(0, Math.min(1, (t - t0) / Math.max(1e-6, t1 - t0)));
    for (let c = 0; c < 3; c++) lut[i * 4 + c] = Math.round(c0[c] + (c1[c] - c0[c]) * f);
    lut[i * 4 + 3] = Math.round(a0 + (a1 - a0) * f);
  }
  return lut;
})();

function trackAttention(s) {
  if (!s || s.loading || s.error) return;
  const runId = s.run_id || "default";
  if (runId !== gazeRunId || (s.t || 0) < lastGazeSampleT - 0.5) {
    gazeTrail = [];
    lastGazeSampleT = -1e9;
    gazeRunId = runId;
  }
  const f = s.face || {};
  if (!s.paused && !s.ended && f.detected && f.gx != null && f.gy != null && s.t !== lastGazeSampleT) {
    gazeTrail.push({
      t: Number(s.t),
      x: Math.max(ATTN_X0, Math.min(ATTN_X1, Number(f.gx))),
      y: Math.max(ATTN_Y0, Math.min(ATTN_Y1, Number(f.gy))),
    });
    lastGazeSampleT = Number(s.t);
  }
  const nowT = Number(s.t || 0);
  while (gazeTrail.length && nowT - gazeTrail[0].t > ATTN_WIN_SEC) gazeTrail.shift();
  drawHrWave(s.vitals?.wave || null, s.vitals?.message || "");
  lastHrWave = s.vitals?.wave || null;
  lastHrWaveReason = s.vitals?.message || "";

  const nowMs = performance.now();
  if (nowMs - attnLastDraw >= 110) {
    attnLastDraw = nowMs;
    renderAttentionHeatmap(s);
  }
}

function renderAttentionHeatmap(s) {
  const canvas = $("attn-heat");
  if (!canvas) return;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (!W || !H) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const toPx = (x, y) => [(x - ATTN_X0) / (ATTN_X1 - ATTN_X0) * W, (y - ATTN_Y0) / (ATTN_Y1 - ATTN_Y0) * H];

  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, "#101d33");
  bg.addColorStop(1, "#0d1728");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Subtle horizon & windshield reference lines.
  ctx.strokeStyle = "rgba(130,165,215,0.14)";
  ctx.lineWidth = 1;
  const [, horizonY] = toPx(0, -12);
  ctx.beginPath(); ctx.moveTo(0, horizonY); ctx.lineTo(W, horizonY); ctx.stroke();

  // Accumulate time-weighted gaze density over recent samples.
  heatGrid.fill(0);
  const nowT = Number(s?.t || lastGazeSampleT || 0);
  if (gazeTrail.length) {
    const sigma = 2.3, r = 6, s2 = 2 * sigma * sigma;
    const cw = HEAT_NX / (ATTN_X1 - ATTN_X0), ch = HEAT_NY / (ATTN_Y1 - ATTN_Y0);
    for (let k = 0; k < gazeTrail.length; k++) {
      const p = gazeTrail[k];
      const wt = Math.exp(-Math.max(0, nowT - p.t) / 45);
      const cx = (p.x - ATTN_X0) * cw, cy = (p.y - ATTN_Y0) * ch;
      const j0 = Math.max(0, Math.floor(cy - r)), j1 = Math.min(HEAT_NY - 1, Math.ceil(cy + r));
      const i0 = Math.max(0, Math.floor(cx - r)), i1 = Math.min(HEAT_NX - 1, Math.ceil(cx + r));
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          heatGrid[j * HEAT_NX + i] += wt * Math.exp(-((i - cx) * (i - cx) + (j - cy) * (j - cy)) / s2);
        }
      }
    }
    let maxV = 0;
    for (let i = 0; i < heatGrid.length; i++) if (heatGrid[i] > maxV) maxV = heatGrid[i];
    const denom = Math.max(1e-6, maxV * 0.85);
    const data = heatImg.data;
    for (let i = 0; i < heatGrid.length; i++) {
      const idx = Math.max(0, Math.min(255, Math.round(Math.pow(Math.min(1, heatGrid[i] / denom), 0.75) * 255)));
      data[i * 4] = HEAT_LUT[idx * 4];
      data[i * 4 + 1] = HEAT_LUT[idx * 4 + 1];
      data[i * 4 + 2] = HEAT_LUT[idx * 4 + 2];
      data[i * 4 + 3] = HEAT_LUT[idx * 4 + 3];
    }
    heatOffCtx.putImageData(heatImg, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heatOff, 0, 0, HEAT_NX, HEAT_NY, 0, 0, W, H);
    ctx.restore();
  }

  // Zone outlines & labels (drawn above heatmap for legibility).
  const zones = [
    {label: "左侧/后视镜", box: [-41, -20, -11, 11]},
    {label: "前方道路", box: [-15, 15, -11, 11], safe: true},
    {label: "右侧/后视镜", box: [20, 41, -11, 11]},
    {label: "仪表 / 中控", box: [-19, 19, 14, 29]},
  ];
  for (const z of zones) {
    const [x0, y0] = toPx(z.box[0], z.box[2]);
    const [x1, y1] = toPx(z.box[1], z.box[3]);
    ctx.save();
    ctx.strokeStyle = z.safe ? "rgba(90,220,255,0.55)" : "rgba(180,205,240,0.20)";
    ctx.lineWidth = z.safe ? 1.4 : 1;
    ctx.setLineDash(z.safe ? [5, 4] : [3, 4]);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    ctx.restore();
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(235,244,255,0.88)";
    ctx.shadowColor = "rgba(0,0,0,0.75)";
    ctx.shadowBlur = 4;
    ctx.fillText(z.label, (x0 + x1) / 2, (y0 + y1) / 2);
    ctx.shadowBlur = 0;
  }

  // Recent gaze trajectory (last 4 s) + live fixation point.
  const f = s?.face || {};
  const hasNow = !!(f.detected && f.gx != null && f.gy != null && nowT - lastGazeSampleT < 2);
  if (gazeTrail.length > 1) {
    ctx.beginPath();
    let started = false;
    for (const p of gazeTrail) {
      if (nowT - p.t > 4) continue;
      const [px, py] = toPx(p.x, p.y);
      if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "rgba(255,255,255,0.45)";
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }
  if (hasNow) {
    const [px, py] = toPx(f.gx, f.gy);
    ctx.beginPath(); ctx.arc(px, py, 8, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,255,255,0.22)"; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#ffffff"; ctx.stroke();
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "#ff4d6d"; ctx.fill();
  } else if (!gazeTrail.length) {
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(180,200,230,0.65)";
    ctx.fillText("等待驾驶员视线数据…", W / 2, H - 18);
  }

  // Statistics over the 60 s window (fraction of time spent in each zone).
  const total = gazeTrail.length;
  let nFront = 0, nSide = 0, nDown = 0;
  for (const p of gazeTrail) {
    if (Math.abs(p.x) <= 15 && p.y >= -14 && p.y <= 12) nFront++;
    else if (Math.abs(p.x) > 20 && p.y > -16 && p.y < 14) nSide++;
    else if (p.y > 12 && Math.abs(p.x) <= 22) nDown++;
  }
  const fmtPct = (n) => total ? Math.round((n / total) * 100) + "%" : "--";
  setText("attn-front", fmtPct(nFront));
  setText("attn-side", fmtPct(nSide));
  setText("attn-down", fmtPct(nDown));
  setText("attn-front-pct", total ? `前方注视 ${fmtPct(nFront)}` : "前方注视 --");
  let nowLabel = "--";
  if (hasNow) {
    nowLabel = f.gy > 12 ? "下方/中控" : f.gx < -12 ? "左侧" : f.gx > 12 ? "右侧" : "前方";
  }
  setText("attn-now", nowLabel);
}

function updateState(s) {
  window.dmsVoice?.update(s);
  if (!s || s.loading) {
    setText("warn", "初始化中…");
    return;
  }
  if (s.error) {
    setText("warn", `错误：${s.error}`);
    return;
  }

  setText("connection", "系统在线");
  $("connection").classList.add("connected");
  paused = !!s.paused;
  ended = !!s.ended;
  currentRun = s;
  $("ai-current").disabled = !ended;
  $("ai-current").title = ended ? "查看整次驾驶总结" : "整次驾驶结束后自动生成";
  setText("source-name", s.filename);
  const owner = s.face?.checking ? "识别中…" : s.face?.unknown ? "陌生驾驶员（访客）" : s.driver?.name || "访客";
  const identity = s.identity_status ? s.identity_status + " · " + owner : "本次 · " + owner;
  setText("run-owner", owner);
  $("run-owner").title = identity;
  setText("btn-pause", ended ? "播放" : paused ? "继续" : "暂停");
  $("replay").hidden = ended;
  $("play-again").hidden = !ended;
  setText("play-status", ended ? "已结束" : paused ? "已暂停" : "检测中");
  $("play-status").classList.toggle("playing", !ended && !paused);
  const pos = s.ended ? s.duration : (s.t || 0);
  setText("timecode",
    num(pos, 1) + " / " + num(s.duration, 1) + " s");
  $("timeline").value = s.duration ? pos / s.duration : 0;
  updateCameraControls(s);
  setText("chip-driving", s.driving ? "行驶中" : "停车");
  const transport = s.browser_camera && !s.ended && s.transport ? s.transport + " · " : "";
  setText("chip-fps", `${transport}FPS ${num(s.fps, 1)}`);
  $("chip-fps").title = s.browser_camera ? "后端检测帧率 · " + (s.transport || "") + " · 单帧处理 " + s.processing_ms + " ms" : "后端检测帧率";
  setText("chip-quality", `光照 ${num(s.quality && s.quality.score, 0)}`);
  const calib = $("chip-calib");
  if (calib) calib.classList.toggle("hidden", !s.calibrating);

  const handsAlert = s.driving && !s.ended && !s.paused && s.behavior?.hands === 2 &&
    s.alerts?.system?.find(e => e.key === "both_hands");
  setBanner(s.alerts?.top || (handsAlert && {level:1, message:"双手入镜"}));

  const f = s.fatigue || {};
  const score = Number(f.score || 0);
  setText("fatigue-score", num(score, 0));
  setText("closed", `${num(f.closed, 1)}s`);
  setText("perclos", pct(f.perclos));
  setText("ear", num(s.face && s.face.ear, 2));
  setText("distraction", `${num(s.distraction && s.distraction.duration, 1)}s`);
  setText("yawns", f.yawns || 0);
  const nods = $("nods");
  if (f.nods > Number(nods.textContent)) {
    nods.animate([{color:"#1766ea",transform:"scale(1.35)"},{color:"#17253d",transform:"scale(1)"}], 850);
  }
  setText("nods", f.nods || 0);
  $("gauge-pointer").setAttribute("transform", "rotate(" + (Math.min(100, Math.max(0,score))*2.5-125) + " 100 100)");
  const zone = {front:"前方",left:"左侧",right:"右侧",down:"下方",up:"上方",occluded:"遮挡中"};
  setText("gaze", "视线 · " + (s.face?.detected ? zone[s.face.gaze] || "未知" : "--"));

  const badge = $("fatigue-level");
  if (badge) {
    const lv = Math.max(0, Math.min(3, f.level || 0));
    badge.textContent = s.calibrating ? "校准中" : !s.face?.detected ? "未检测到人脸" : (f.message || LEVEL_NAMES[lv]);
    badge.className = `badge ${lv ? "l" + lv : ""}`;
  }
  renderPulse(s);
  trackAttention(s);

  const b = s.behavior || {}, d = s.distraction || {};
  const playingPhone = !!(b.playing_phone || (b.phone > 0 && b.looking_phone));
  setText("tag-phone", "打电话");
  setTag("tag-phone", b.phone > 0 && !playingPhone);
  setTag("tag-play-phone", playingPhone);
  const sideLabel = d.side === "left" ? "向左看" : d.side === "right" ? "向右看" : d.side === "both" ? "左右张望" : "左右看";
  setText("tag-side-look", sideLabel);
  setTag("tag-side-look", !!d.side && d.level > 0);
  setTag("tag-drink", s.behavior && s.behavior.drink);
  setTag("tag-smoke", s.behavior && s.behavior.smoke);
  setTag("tag-presence", s.presence && s.presence.level > 0, true);
  setTag("tag-emergency", s.emergency && s.emergency.level > 0, true);

  setText("pose", `偏航 ${num(s.face && s.face.yaw, 0)}°　俯仰 ${num(s.face && s.face.pitch, 0)}°　左右看 ${d.side_count || 0} 次`);
  setText("still", `${num(s.emergency && s.emergency.still, 1)}s`);
  setText("face-state", s.face?.checking ? "正在核对身份" : s.face?.unknown ? "访客检测中" : s.face?.profile_check
    ? (s.face.detected ? "驾驶员已锁定" : "等待驾驶员入镜")
    : (s.face?.detected ? "人脸已检测" : "人脸丢失"));
  $("face-state").classList.toggle("lost", !s.face?.detected);

  const warnings = [];
  if (s.face?.unknown) warnings.push("陌生驾驶员，当前按访客监测");
  if (s.alerts && s.alerts.system) {
    s.alerts.system.forEach(e => {
      if (e.key !== "both_hands" || handsAlert) warnings.push(e.message);
    });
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
          borderColor: "#3068eb",
          backgroundColor: "rgba(48,104,235,.09)",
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
          borderColor: "#e35878",
          tension: 0.25,
          pointRadius: 0,
          borderWidth: 1.5,
          yAxisID: "y1",
          spanGaps: false,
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
          grid: { color: "#e8edf5" },
          ticks: { color: "#64748b", maxTicksLimit: 6 },
        },
        y: {
          min: 0,
          max: 100,
          grid: { color: "#e8edf5" },
          ticks: { color: "#64748b" },
        },
        y1: {
          position: "right",
          min: 40,
          max: 180,
          grid: { display: false },
          ticks: { color: "#e35878" },
        },
      },
      plugins: {
        legend: { labels: { color: "#63738a", boxWidth: 10, font: { size: 11 } } },
      },
    },
  });
}

let pollingHistory = false, pollingEvents = false;
async function refreshHistory() {
  if (document.hidden || pollingHistory) return;
  pollingHistory = true;
  try {
    const h = await fetch("/api/history?recent=true",{signal:AbortSignal.timeout(5000)}).then((r) => r.json());
    if (!Array.isArray(h) || !h.length) return;
    initLiveChart();
    if (!liveChart) return;
    const tail = h.filter(sample => sample.t >= h[h.length - 1].t - 30);
    liveChart.data.labels = tail.map((x) => Number(x.t).toFixed(1));
    liveChart.data.datasets[0].data = tail.map((x) => x.fatigue);
    liveChart.data.datasets[1].data = tail.map((x) => x.perclos * 100);
    liveChart.data.datasets[2].data = tail.map((x) => (x.hr === null ? null : x.hr));
    liveChart.update("none");
  } catch (e) {
    /* ignore */
  } finally { pollingHistory = false; }
}

async function refreshEvents() {
  if (document.hidden || pollingEvents) return;
  pollingEvents = true;
  try {
    const events = await fetch("/api/events",{signal:AbortSignal.timeout(5000)}).then((r) => r.json());
    const body = $("event-body");
    if (!body) return;
    const fingerprint = JSON.stringify(events);
    if (body.dataset.list === fingerprint) return;
    body.dataset.list = fingerprint;
    body.replaceChildren();
    setText("event-count", events.length + " 条");
    if (!events.length) body.textContent = "暂无告警记录";
    events.forEach(ev => {
      const item = document.createElement("details");
      const head = document.createElement("summary");
      const badge = document.createElement("b");
      badge.className = "lv l" + ev.level;
      badge.textContent = "L" + ev.level;
      const time = document.createElement("time");
      time.textContent = Number(ev.t).toFixed(2) + " s";
      const detail = document.createElement("p");
      detail.textContent = (ev.evidence || "无附加信息").replaceAll("True","是").replaceAll("False","否");
      head.append(badge,ev.message || ev.key,time);
      item.append(head,detail);
      body.append(item);
    });
  } catch (e) {
    /* ignore */
  } finally { pollingEvents = false; }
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
        x: { grid: { color: "#e8edf5" }, ticks: { color: "#64748b" } },
        y: {
          min: 0,
          max: 1,
          grid: { color: "#e8edf5" },
          ticks: { color: "#64748b" },
        },
      },
      plugins: {
        legend: { labels: { color: "#63738a", boxWidth: 10, font: { size: 11 } } },
      },
    },
  });
}

const trainRuns = {
  baseline: ["基线", "#64748b"],
  aug: ["增强", "#3068eb"],
  small: ["小目标", "#d74a70"],
};
let trainingTicket = 0;
let currentTraining = null;

function renderTraining() {
  const metric = $("train-metric").value;
  const loss = metric.endsWith("_loss");
  const fields = metric === "map" ? [["mAP50","mAP50"],["mAP50_95","mAP50-95"]]
    : loss ? [[metric,"训练"],["val_"+metric,"验证"]] : [[metric,""]];
  const runs = Object.entries(currentTraining?.runs || {}).filter(([key,rows]) => trainRuns[key] && rows.length);
  const epochs = [...new Set(runs.flatMap(([,rows]) => rows.map(r => r.epoch)))].sort((a,b) => a-b);
  const summary = $("train-summary");
  summary.replaceChildren();
  $("trainChart").parentElement.hidden = !runs.length;
  if (!runs.length) return;
  const datasets = [];
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const title of ["方案","轮数","最佳 mAP50","mAP50-95","精确率","召回率","F1"]) {
    const th = document.createElement("th");
    th.textContent = title;
    head.append(th);
  }
  const body = table.createTBody();
  for (const [key,rows] of runs) {
    const [name,color] = trainRuns[key];
    const points = new Map(rows.map(row => [row.epoch,row]));
    fields.forEach(([field,label], index) => {
      if (!rows.some(r => Number.isFinite(r[field]))) return;
      datasets.push({
        label: (name+" "+label).trim(), data: epochs.map(e => points.get(e)?.[field] ?? null),
        borderColor: color, backgroundColor: color, borderDash: index ? [5,4] : [],
        borderWidth: 2, pointRadius: rows.length <= 20 ? 2 : 0, tension: .15
      });
    });
    const best = rows.reduce((a,b) => b.mAP50 > a.mAP50 ? b : a);
    const tr = body.insertRow();
    tr.insertCell().textContent = name;
    tr.insertCell().textContent = rows.length;
    for (const field of ["mAP50","mAP50_95","precision","recall","f1"]) {
      const cell = tr.insertCell();
      cell.textContent = Number.isFinite(best[field]) ? (best[field]*100).toFixed(1)+"%" : "—";
      cell.title = "第 "+best.epoch+" 轮";
    }
  }
  summary.append(table);
  initTrainChart();
  if (trainChart) {
    trainChart.data.labels = epochs;
    trainChart.data.datasets = datasets;
    trainChart.options.scales.x.title = {display:true,text:"训练轮次"};
    if (loss) delete trainChart.options.scales.y.max;
    else trainChart.options.scales.y.max = 1;
    trainChart.update("none");
  }
  setText("train-status", loss ? "实线为训练集，虚线为验证集。损失越低越好。"
    : metric === "map" ? "实线为 mAP50，虚线为 mAP50-95。数值越高越好。"
    : {precision:"检出的目标中，有多少是正确的。", recall:"实际目标中，有多少被成功检出。",
       f1:"F1 是精确率和召回率的调和平均值。"}[metric]);
  const source = {cigdet:"CigDet", smoke:"Roboflow 100 · smoke"}[trainDataset]
    || "COCO 2017 小样本实验，每类 48 张训练图、16 张验证图。结果仅用于流程验证";
  setText("train-note", source+"。表中各项指标取自该方案 mAP50 最高的一轮。");
}

async function loadTraining() {
  if ($("training").hidden) return;
  const ticket = ++trainingTicket;
  const task = $("train-dataset").querySelector("[aria-pressed=true]");
  setText("train-title", task.textContent+"训练对比");
  if (currentTraining?.dataset !== trainDataset) {
    currentTraining = null;
    renderTraining();
    setText("train-note","");
    setText("train-status","正在读取训练结果…");
  }
  try {
    const response = await fetch("/api/training?dataset="+encodeURIComponent(trainDataset));
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (ticket !== trainingTicket || data.dataset !== trainDataset) return;
    currentTraining = data;
    renderTraining();
    if (!data.available) {
      setText("train-status","暂无该类别的训练记录");
      setText("train-note","训练命令：python tools/train_smoke.py --prefix "+trainDataset);
    }
  } catch (e) {
    if (ticket === trainingTicket) setText("train-status","训练数据读取失败");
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

let pollingState = false;
let reconnectVideo = false, nextVideoAttempt = 0, nextPoll = 0;
$("live").onerror = () => { reconnectVideo = true; };
async function tick() {
  if (pollingState || document.hidden) return;
  pollingState = true;
  try {
    const response = await fetch("/api/state",{signal:AbortSignal.timeout(4000)});
    if (!response.ok) throw new Error();
    const s = await response.json();
    nextPoll = 0;
    if (reconnectVideo && !compactCamera && !starting && Date.now() >= nextVideoAttempt) {
      reconnectVideo = false;
      nextVideoAttempt = Date.now() + 3000;
      $("live").src = "/video?retry=" + Date.now();
    }
    if (!switching) updateState(s);
  } catch (e) {
    reconnectVideo = true;
    nextPoll = Date.now() + 1000;
    setText("connection", "正在重连");
    window.dmsVoice?.stop();
    $("connection").classList.remove("connected");
  } finally {
    pollingState = false;
  }
}

document.querySelectorAll("[data-action]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (btn.dataset.action === "pause" && ended) return switchVideo(null);
    const action = btn.dataset.action === "pause" && paused ? "resume" : btn.dataset.action;
    try {
      const r = await fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      });
      if (!r.ok) return;
      await tick();
    } catch (e) {
      /* ignore */
    }
  });
});

let requestId = 0;
async function showSummary(runId, owner, filename, tripId) {
  const id = ++requestId;
  const panel = $("ai-dialog");
  setText("ai-source", (tripId ? "整次驾驶" : owner?.name || "访客") + " · " + filename);
  setText("ai-text", "正在本机生成总结，首次加载模型可能需要约一分钟…");
  const facts = $("ai-facts");
  facts.replaceChildren();
  panel.showModal();
  try {
    const query = owner ? "?driver_id=" + encodeURIComponent(owner.id) : "";
    const url = tripId ? "/api/trips/"+encodeURIComponent(tripId)+"/summary" :
      "/api/summary/" + encodeURIComponent(runId) + query;
    const res = await fetch(url, {method:"POST"});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "生成失败，请重试");
    if (id !== requestId) return;
    renderDrivingSummary($("ai-text"), data.summary);
    if (Array.isArray(data.stats)) {
      const totalEp = data.stats.reduce((a, s) => a + s.episodes, 0);
      const heading = document.createElement("strong");
      heading.textContent = totalEp
        ? `主要风险 ${data.stats.length} 类 · 合并为 ${totalEp} 个时段（告警切换刷屏已归并）`
        : "未记录到主告警";
      facts.append(heading);
      for (const s of data.stats) {
        const badge = document.createElement("div");
        badge.textContent = `${s.label}：${s.episodes} 个时段 · 最高 L${s.max_level} · 原始记录 ${s.records} 条`;
        facts.append(badge);
      }
      if (data.episodes && data.episodes.length) {
        const sub = document.createElement("strong");
        sub.textContent = "重点时段（按风险等级排序）";
        facts.append(sub);
        for (const ep of data.episodes.slice(0, 12)) {
          const row = document.createElement("div");
          const time = document.createElement("span");
          time.textContent = ep.start.toFixed(1) + "–" + ep.end.toFixed(1) + " 秒";
          row.append(time, `L${ep.level}　${ep.label}`);
          facts.append(row);
        }
      }
    } else {
      const total = Object.values(data.counts).reduce((a,b) => a+b, 0);
      const heading = document.createElement("strong");
      heading.textContent = "主告警记录 · " + total + " 条";
      facts.append(heading);
      for (const [sec, level, label] of data.timeline) {
        const row = document.createElement("div");
        const time = document.createElement("span");
        time.textContent = sec.toFixed(2) + " 秒";
        row.append(time, "L" + level + "　" + label);
        facts.append(row);
      }
    }
  } catch (err) {
    if (id === requestId) setText("ai-text", err.message);
  }
}
$("close-ai").onclick = () => $("ai-dialog").close();
$("ai-current").onclick = () => {
  if (currentRun?.ended && !switching) {
    showSummary(currentRun.run_id, currentRun.driver, currentRun.filename, currentRun.trip_id);
  }
};

const driverSelect = $("driver-select");
const autoId = $("auto-id");
const photo = $("photo");
const enrolled = new Set();
try { autoId.checked = localStorage.getItem("dms.autoId") === "true"; } catch {}
const selectionKey = "dms.driver";
function driverName() {
  return driverSelect.selectedOptions[0].textContent;
}
function needsCameraEnrollment() {
  return !autoId.checked && !!driverSelect.value && !enrolled.has(driverSelect.value);
}
function showSelection() {
  const hasFace = enrolled.has(driverSelect.value);
  if (!enrolled.size && autoId.checked) {
    autoId.checked = false;
    driverSelect.value = "";
  }
  autoId.disabled = !enrolled.size;
  $("face-panel").hidden = !driverSelect.value;
  $("remove-photo").hidden = !hasFace;
  $("capture-profile").hidden = hasFace || !driverSelect.value;
  $("delete-driver").hidden = !driverSelect.value;
  setText("photo-status", "JPG、PNG 或 WebP，最多 10 MB");
  setText("choose-photo", hasFace ? "更换照片" : "上传照片");
  setText("face-title", hasFace ? "已录入人脸" : "待摄像头录入");
  setText("face-help", hasFace ? "仅保存人脸特征。可上传单人正面照替换。" :
    "点击「摄像头录入」即可当场拍照，也可以上传单人正面照。");
  setText("profile-name", autoId.checked ? "自动识别" : driverName());
  $("driver-history").disabled = !driverSelect.value;
  setText("driver-note", autoId.checked ? "自动识别已开启。关闭后可手动指定驾驶员。" :
    needsCameraEnrollment() ? "可在此录入人脸，或下次开始检测时录入。" :
    driverSelect.value ? "下次检测将记入所选档案" : "访客检测不计入个人档案");
  try { localStorage.setItem("dms.autoId", String(autoId.checked)); } catch {}
  try { localStorage.setItem(selectionKey, driverSelect.value); } catch {}
}
autoId.onchange = showSelection;
driverSelect.onchange = () => { autoId.checked = false; showSelection(); };
$("choose-photo").onclick = () => { photo.value = ""; photo.click(); };
async function updatePhoto(file) {
  const id = driverSelect.value;
  if (!id) return;
  if (file && file.size > 10485760) return setText("photo-status", "照片不能超过 10 MB");
  const busy = [driverSelect, autoId, $("capture-profile"), $("remove-photo"), $("choose-photo"), $("delete-driver"), $("register-driver"), $("profile-close")];
  busy.forEach(el => el.disabled = true);
  setText("photo-status", file ? "正在本机提取特征…" : "正在移除…");
  let message;
  try {
    const res = await fetch("/api/drivers/" + id + "/face",
      file ? {method:"PUT", body:file} : {method:"DELETE"});
    if (!res.ok) throw new Error((await res.json()).detail);
    if (file) enrolled.add(id);
    else enrolled.delete(id);
    autoId.checked = !!file || (autoId.checked && enrolled.size > 0);
    if (!file && !autoId.checked) driverSelect.value = "";
    message = file ? "已录入，下次检测时自动识别。" : "已移除，历史记录保留。";
  } catch (err) {
    message = err.message;
  } finally {
    photo.value = "";
    busy.forEach(el => el.disabled = false);
    showSelection();
    setText(driverSelect.value ? "photo-status" : "driver-note", message);
  }
}
photo.onchange = () => { if (photo.files[0]) updatePhoto(photo.files[0]); };
$("remove-photo").onclick = () => {
  if (confirm("移除「" + driverName() + "」的人脸特征？已有检测记录不受影响。")) updatePhoto(null);
};
$("delete-driver").onclick = async () => {
  const id = driverSelect.value;
  const name = driverName();
  if (!id || !confirm("确定删除驾驶员「" + name + "」？\n\n姓名和人脸特征将永久删除，历史记录将从页面移除。主机上的视频、日志和总结文件会保留。同名重新注册也无法恢复原记录。")) return;
  const controls = [...$("profile-dialog").querySelectorAll("button, input, select")];
  const disabled = controls.map(el => el.disabled);
  controls.forEach(el => el.disabled = true);
  let message;
  try {
    const res = await fetch("/api/drivers/" + encodeURIComponent(id), {method:"DELETE"});
    if (!res.ok) throw new Error((await res.json()).detail || "删除失败");
    enrolled.delete(id);
    [...driverSelect.options].find(option => option.value === id)?.remove();
    driverSelect.value = "";
    autoId.checked = false;
    message = "「" + name + "」已删除，已切换到访客模式。";
    tick();
  } catch (err) {
    message = "未能删除驾驶员。" + err.message;
  } finally {
    controls.forEach((el,i) => el.disabled = disabled[i]);
    showSelection();
    setText("driver-note", message);
  }
};
async function loadProfiles() {
  try {
    const res = await fetch("/api/drivers");
    if (!res.ok) throw new Error();
    const profiles = await res.json();
    const current = driverSelect.value;
    let saved = "";
    try { saved = localStorage.getItem(selectionKey); } catch {}
    driverSelect.replaceChildren(new Option("访客模式", ""));
    enrolled.clear();
    profiles.forEach(p => {
      if (p.enrolled) enrolled.add(p.id);
      driverSelect.add(new Option(p.name, p.id));
    });
    if (profiles.some(p => p.id === (current || saved))) driverSelect.value = current || saved;
    showSelection();
  } catch {
    setText("driver-note", "未能读取档案，请刷新页面");
  }
}
function profileFields() {
  $("driver-form").hidden = true;
  $("profile-fields").hidden = false;
  $("profile-dialog").scrollTop = 0;
  if ($("profile-dialog").open) driverSelect.focus();
}
$("profile-dialog").addEventListener("close", profileFields);
function showRegistration(id = "") {
  const form = $("driver-form");
  form.reset();
  form.dataset.driver = id;
  registrationCamera.stop();
  $("profile-fields").hidden = true;
  form.hidden = false;
  $("driver-name").readOnly = !!id;
  $("driver-name").value = id ? driverName() : "";
  setText("registration-title", id ? "录入人脸" : "注册驾驶员");
  setText("registration-status", "");
  $("profile-dialog").scrollTop = 0;
  if (id) registrationCamera.camera.click();
  else $("driver-name").focus();
}
$("register-driver").onclick = () => showRegistration();
$("capture-profile").onclick = () => showRegistration(driverSelect.value);
const registrationCamera = setupRegistration($("profile-dialog"), $("driver-name"), $("registration-status"),
  $("save-driver"), $("close-registration"), profile => {
    if (!$("driver-form").dataset.driver) driverSelect.add(new Option(profile.name, profile.id));
    driverSelect.value = profile.id;
    if (profile.enrolled) enrolled.add(profile.id);
    autoId.checked = !!profile.enrolled;
    showSelection();
    profileFields();
    setText("driver-note", profile.enrolled ? "人脸已录入，已开启自动识别。" : "姓名已注册，可开启摄像头录入。");
  }, profileFields);
$("close-records").onclick = () => $("records").close();
$("driver-history").onclick = async () => {
  const id = driverSelect.value;
  const owner = {id, name:driverName()};
  setText("records-name", driverName() + " · 按完整驾驶统计（最近 50 次）");
  const list = $("records-list");
  list.textContent = "正在读取…";
  $("records").showModal();
  const fmtDuration = sec => {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    return s >= 60 ? Math.floor(s / 60) + "分" + (s % 60) + "秒" : s + "秒";
  };
  try {
    const res = await fetch("/api/drivers/" + id + "/runs");
    if (!res.ok) throw new Error();
    const runs = await res.json();
    if (driverSelect.value !== id) return;
    list.textContent = runs.length ? "" : "还没有完整驾驶记录，开启摄像头检测后停止（或播完视频）即可生成。";
    runs.forEach(run => {
      const card = document.createElement("article");
      const title = document.createElement("strong");
      title.textContent = run.filename + (run.ongoing ? " · 正在检测" :
        run.filename === "浏览器摄像头" ? "" : run.replay ? " · 重播" : " · 导入");
      const info = document.createElement("small");
      const status = run.ongoing ? "进行中" : run.completed ? "已完成" : "未完成（已归档）";
      info.textContent = new Date(run.started).toLocaleString() + " · " + status +
        " · 时长 " + fmtDuration(run.duration) + " · 全程 " + run.events.length + " 条事件";
      card.append(title, info);
      run.events.forEach(event => {
        const row = document.createElement("div");
        row.textContent = event.time_sec + " 秒　L" + event.level + "　" + event.message;
        card.append(row);
      });
      if (!run.events.length) {
        const empty = document.createElement("div");
        empty.textContent = "本次驾驶未触发主告警";
        card.append(empty);
      }
      if (run.trip_id && !run.ongoing) {
        const button = document.createElement("button");
        button.className = "summary-button";
        button.textContent = "整次驾驶 AI 总结";
        button.onclick = () => showSummary(run.trip_id, owner, run.filename, run.trip_id);
        card.append(button);
      }
      list.append(card);
    });
  } catch { list.textContent = "读取失败，请稍后重试"; }
};
loadProfiles();

const modal = $("import-dialog");
let selected = null;
function selectClip(file) {
  selected = file || null;
  setText("file-label", file ? file.name : "点击选择视频，或拖放到此处");
  const tooBig = file && file.size > 512 * 1024 ** 2;
  setText("import-status", tooBig ? "文件超过 512 MB" : file ? (file.size / 1048576).toFixed(2) + " MB" : "");
  $("start-import").disabled = !file || tooBig;
}
$("open-import").onclick = () => {
  setText("import-owner", autoId.checked ? "自动比对已录入的驾驶员，无法确认时作为访客播放。" :
    "驾驶员 · " + driverName() + "　导入后自动从头播放。");
  $("clip").value = "";
  selectClip(null);
  modal.showModal();
};
$("cancel-import").onclick = () => modal.close();
$("clip").onchange = e => selectClip(e.target.files[0]);
const drop = $("drop-area");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = e => {
  e.preventDefault();
  drop.classList.remove("over");
  if (!$("clip").disabled) selectClip(e.dataTransfer.files[0]);
};
modal.oncancel = e => { if ($("clip").disabled) e.preventDefault(); };
async function switchVideo(file) {
  window.dmsVoice?.stop();
  if (switching) return;
  switching = true;
  $("replay-error").hidden = true;
  const status = file ? "import-status" : "timecode";
  const controls = ["start-import", "cancel-import", "clip", "replay", "open-import", "play-again", "btn-pause"];
  controls.forEach(id => $(id).disabled = true);
  setText(status, file ? "正在导入并初始化检测…" : "重新加载中…");
  $("player").classList.add("busy");
  setText("play-again", "正在重新播放…");
  try {
    const driver_id = autoId.checked ? "auto" : driverSelect.value || null;
    const params = new URLSearchParams();
    if (file) params.set("name", file.name);
    if (driver_id) params.set("driver_id", driver_id);
    const url = file ? "/api/import?" + params : "/api/control";
    const res = await fetch(url, {method:"POST", headers:file ? {} : {"Content-Type":"application/json"},
      body:file || JSON.stringify({action:"replay", driver_id})});
    if (!res.ok) throw new Error((await res.json()).detail || "视频加载失败");
    modal.close();
    ended = paused = false;
    currentRun = null;
    $("ai-current").disabled = true;
    $("play-again").hidden = true;
    $("timeline").value = 0;
    setText("btn-pause", "暂停");
    refreshEvents();
    refreshHistory();
  } catch (err) {
    if (file) setText(status, err.message);
    else {
      $("replay-error").hidden = false;
      setText("replay-error", "重播失败，请重试或重新导入视频。" + err.message);
    }
  } finally {
    switching = false;
    tick();
    controls.forEach(id => $(id).disabled = false);
    $("player").classList.remove("busy");
    setText("play-again", "↻ 重新播放");
  }
}
$("import-form").onsubmit = e => { e.preventDefault(); if (selected) switchVideo(selected); };
$("replay").onclick = () => switchVideo(null);
$("play-again").onclick = () => switchVideo(null);

const trainButtons = document.querySelectorAll("#train-dataset button");
for (const button of trainButtons) {
  button.onclick = () => {
    trainDataset = button.dataset.task;
    for (const option of trainButtons) option.setAttribute("aria-pressed",String(option === button));
    loadTraining();
  };
}
$("train-metric").onchange = renderTraining;
tick();
refreshHistory();
refreshEvents();
setInterval(() => { if (Date.now() >= nextPoll) tick(); }, 100);
setInterval(() => {
  if (currentRun && !document.hidden) {
    if (performance.now() - pulseTime >= 2000) renderPulse(currentRun);
    if (performance.now() - attnLastDraw >= 200) {
      attnLastDraw = performance.now();
      renderAttentionHeatmap(currentRun);
    }
  }
},250);
document.addEventListener("visibilitychange", tick);
setInterval(refreshHistory, 1000);
setInterval(refreshEvents, 1500);
setInterval(loadTraining, 30000);

for (let n = 0; n <= 50; n++) {
  const tickMark = document.createElementNS("http://www.w3.org/2000/svg", "path");
  tickMark.setAttribute("d", "M100 13V" + (n % 5 ? 26 : 31));
  tickMark.setAttribute("stroke", n < 20 ? "#13b88b" : n < 30 ? "#f0bb42" : n < 40 ? "#fb9147" : "#ed6370");
  tickMark.setAttribute("stroke-width", "4");
  tickMark.setAttribute("transform", "rotate(" + (n * 5 - 125) + " 100 100)");
  $("gauge-scale").append(tickMark);
}
function navigate(training) {
  $("monitor").hidden = training;
  $("training").hidden = !training;
  $("nav-monitor").setAttribute("aria-pressed", String(!training));
  $("nav-training").setAttribute("aria-pressed", String(training));
  if (training) {
    loadTraining();
    loadAugPreview();
    trainChart?.resize();
  } else {
    liveChart?.resize();
    refreshHistory();
    refreshEvents();
  }
}
$("nav-training").onclick = () => navigate(true);
$("nav-monitor").onclick = () => navigate(false);
$("profile").onclick = async () => {
  $("profile").disabled = true;
  try {
    await loadProfiles();
    $("profile-dialog").showModal();
  } finally { $("profile").disabled = false; }
};
$("profile-close").onclick = () => $("profile-dialog").close();
$("fullscreen").onclick = async () => {
  const player = $("player");
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (player.requestFullscreen) {
    try { await player.requestFullscreen(); }
    catch { player.classList.toggle("expanded"); }
  } else player.classList.toggle("expanded");
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape") $("player").classList.remove("expanded");
});
document.querySelectorAll("dialog").forEach(dialog => {
  dialog.addEventListener("click", event => {
    if (event.target !== dialog || $("clip").disabled) return;
    const r = dialog.getBoundingClientRect();
    if (event.clientX < r.left || event.clientX > r.right ||
        event.clientY < r.top || event.clientY > r.bottom) dialog.close();
  });
});
