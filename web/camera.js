/* Only a user gesture opens the preview. No frame leaves until Start. */
const camEl = id => document.getElementById(id);
const camDialog = camEl("cam-dialog");
const camVideo = camEl("cam-preview");
const devices = camEl("cam-devices");
const canvas = document.createElement("canvas");
const ctx = canvas.getContext("2d", {alpha:false});
let cameraToken = "", captureEpoch = 0, starting = false, frameTimer = null;
let frameSocket = null;
let clearTransport = () => {};
let compactCamera = false, preferLocal = false, lastOverlayAt = -Infinity;

function updateRemoteView() {
  if (!compactCamera) return;
  const waiting = performance.now() - lastOverlayAt > 1600;
  const local = preferLocal || waiting;
  camEl("local-view").hidden = !local;
  camEl("remote-view").hidden = local;
  camEl("view-mode").textContent = preferLocal ? "显示检测标注" : "本地预览";
  camEl("play-status").textContent = !local ? "实时检测" :
    waiting ? "本地预览 · 等待检测" : "本地预览 · 检测中";
}
camEl("view-mode").onclick = () => {
  preferLocal = !preferLocal;
  updateRemoteView();
};

function compactView(active) {
  if (active === compactCamera) return;
  compactCamera = active;
  preferLocal = false;
  lastOverlayAt = -Infinity;
  const local = camEl("local-view"), live = camEl("live");
  camEl("view-mode").hidden = !active;
  local.srcObject = active ? camVideo.srcObject : null;
  local.hidden = !active;
  live.hidden = active;
  if (active) {
    live.removeAttribute("src");
    updateRemoteView();
  } else {
    camEl("remote-view").hidden = true;
    camEl("remote-view").width = 0;
    live.src = "/video?resume=" + Date.now();
  }
}

function cameraMessage(message) {
  camEl("cam-status").textContent = message;
}

function stopTracks() {
  ++captureEpoch;
  clearInterval(frameTimer);
  clearTransport();
  compactView(false);
  clearTransport = () => {};
  frameSocket?.close();
  frameSocket = null;
  camVideo.srcObject?.getTracks().forEach(t => t.stop());
  camVideo.srcObject = null;
  canvas.width = canvas.height = 0;
  camEl("cam-start").disabled = true;
}

function stopCamera(message = "") {
  window.dmsVoice?.stop();
  const token = cameraToken;
  cameraToken = "";
  stopTracks();
  if (token) fetch("/api/camera/stop", {
    method:"POST", headers:{"X-Camera-Token":token}, keepalive:true
  }).catch(() => {});
  if (message) {
    camEl("replay-error").hidden = false;
    camEl("replay-error").textContent = message;
  }
}

async function preview(deviceId) {
  stopTracks();
  const epoch = captureEpoch;
  devices.hidden = true;
  const retry = camEl("cam-retry");
  if (retry) retry.hidden = true;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    cameraMessage("浏览器不支持摄像头。请使用 HTTPS 私网地址或本机 localhost，在 Chrome 或 Edge 中打开。");
    return;
  }
  cameraMessage("正在请求摄像头权限…");
  try {
    const video = {width:{ideal:640},height:{ideal:480},frameRate:{ideal:20,max:30}};
    if (deviceId) video.deviceId = {exact:deviceId};
    else video.facingMode = "user";
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio:false,video});
    } catch (err) {
      if (epoch !== captureEpoch || !camDialog.open) return;
      if (err.name !== "OverconstrainedError" && !(deviceId && err.name === "NotFoundError")) throw err;
      stream = await navigator.mediaDevices.getUserMedia({audio:false,video:true});
    }
    if (epoch !== captureEpoch || !camDialog.open) {
      stream.getTracks().forEach(t => t.stop());
      return;
    }
    const track = stream.getVideoTracks()[0];
    track.onended = () => {
      if (epoch !== captureEpoch) return;
      const msg = "摄像头已断开，请检查设备后重新开启。";
      stopCamera(msg);
      cameraMessage(msg);
      if (retry) retry.hidden = false;
    };
    camVideo.srcObject = stream;
    await camVideo.play();
    if (epoch !== captureEpoch) return;
    const scale = Math.min(1, 640 / Math.max(camVideo.videoWidth,camVideo.videoHeight));
    canvas.width = Math.round(camVideo.videoWidth * scale / 2) * 2;
    canvas.height = Math.round(camVideo.videoHeight * scale / 2) * 2;
    cameraMessage("仅本机预览 · " + canvas.width + " × " + canvas.height);
    camEl("cam-start").disabled = false;
    // Device switching is optional. A working stream does not require enumeration.
    try {
      const cams = (await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="videoinput");
      if (epoch !== captureEpoch || !camDialog.open) return;
      devices.replaceChildren(...cams.map((d,i)=>new Option(d.label || "摄像头 " + (i+1), d.deviceId)));
      devices.value = track.getSettings().deviceId || "";
      devices.hidden = cams.length < 2;
    } catch { if (epoch === captureEpoch) devices.hidden = true; }
  } catch (err) {
    if (epoch !== captureEpoch) return;
    stopTracks();
    if (retry) retry.hidden = false;
    const errors = {NotAllowedError:"未获摄像头权限，请允许此网站使用摄像头后重试。",
      NotFoundError:"没有找到摄像头，请连接设备后重试。", NotReadableError:"无法读取摄像头，可能被其他程序占用。"};
    cameraMessage((errors[err.name] || "无法打开摄像头，请检查浏览器权限或切换设备。") + " (" + err.name + ")");
  }
}

function drawRemote(view, picture, marks) {
  if (view.width !== picture.width || view.height !== picture.height) {
    view.width = picture.width;
    view.height = picture.height;
  }
  const g = view.getContext("2d");
  // Flip the display only. The encoder and enrollment use the original canvas.
  g.save();
  g.setTransform(-1,0,0,1,view.width,0);
  g.drawImage(picture,0,0);
  const dot = ([x,y],color,r) => {
    g.beginPath(); g.arc(x,y,r,0,Math.PI*2);
    g.fillStyle=color; g.fill(); g.lineWidth=1; g.strokeStyle="#102037"; g.stroke();
  };
  const line = ([x,y],[u,v]) => {
    g.beginPath(); g.moveTo(x,y); g.lineTo(u,v);
    g.strokeStyle="#142840"; g.lineWidth=3; g.stroke();
    g.strokeStyle="#4afcff"; g.lineWidth=1; g.stroke();
  };
  const box = ([x,y,u,v,label],color) => {
    g.lineWidth=4; g.strokeStyle="#132739"; g.strokeRect(x,y,u-x,v-y);
    g.lineWidth=2; g.strokeStyle=color; g.strokeRect(x,y,u-x,v-y);
    if (label) {
      g.save();
      g.resetTransform();
      g.font="bold 14px sans-serif"; g.fillStyle="#102032";
      const width = g.measureText(label).width+10;
      const left = Math.max(0,Math.min(view.width-width,view.width-u));
      g.fillRect(left,Math.max(0,y-20),width,20);
      g.fillStyle="#6afaff"; g.fillText(label,left+5,Math.max(15,y-5));
      g.restore();
    }
  };
  if (marks.box) box(marks.box,["#00de52","#ffcc00","#ff8732","#ff3540"][marks.level] || "#ff3540");
  marks.face?.forEach((p,i)=> i<marks.face.length-4 ? dot(p,"#60ff80",2) : dot(p,"#ffca14",3));
  for (const hand of marks.hands) {
    g.globalAlpha=.58;
    for (let i=1;i<21;i++) line(hand[i%4===1?0:i-1],hand[i]);
    for (const i of [5,9,13]) line(hand[i],hand[i+4]);
    g.globalAlpha=1;
    hand.forEach((p,i)=>i && i%4===0 ? dot(p,"#ffca14",5) : dot(p,"white",3));
  }
  if (marks.prop) line(...marks.prop);
  for (const b of marks.objects) {
    const lbl = b[4] || "";
    box(b, lbl.includes("抽烟") ? "#ff3540" : /玩手机|打电话|喝水/.test(lbl) ? "#ff8732" : "#30b0ff");
  }
  if (marks.smoke_box) box(marks.smoke_box,"#ff3540");
  g.restore();
}

function pump(token, stream = false, vp8 = false) {
  let seq = 0, inflight = 0, previous = -1;
  const started = performance.now();
  let lastAck = started, lastSent = -Infinity, rtt = 80, retryAt = 0;
  let failures = 0, acknowledged = 0;
  let ready = false, nextConnect = 0, opened = 0;
  const pending = new Map();
  const view = camEl("remote-view");
  const pictures = [];
  let encoder = null, useVP8 = vp8 && typeof VideoEncoder !== "undefined";
  let lastDrawnSeq = 0;
  function showOverlay(marks) {
    if (!marks || marks.seq <= lastDrawnSeq || cameraToken !== token) return;
    const picture = pictures[marks.seq % 28];
    if (!picture || picture.seq !== marks.seq) return;
    drawRemote(view,picture,marks);
    lastDrawnSeq = marks.seq;
    lastOverlayAt = performance.now();
    updateRemoteView();
  }
  function releaseStream() {
    if (encoder && encoder.state !== "closed") encoder.close();
    encoder = null;
    pictures.length = 0;
  }
  clearTransport = releaseStream;
  function setupEncoder(socket) {
    if (!useVP8) return;
    const error = () => { if (frameSocket === socket) { useVP8 = false; socket.close(); } };
    try {
      encoder = new VideoEncoder({error,output(chunk) {
        if (frameSocket !== socket || socket.readyState !== 1) return;
        const n = Math.round(chunk.timestamp / 50000);
        if (!pending.has(n)) return;
        const packet = new Uint8Array(8+chunk.byteLength);
        const header = new DataView(packet.buffer);
        header.setUint32(0,n | 0x80000000);
        header.setUint32(4,Math.round(pending.get(n)-started));
        chunk.copyTo(packet.subarray(8));
        socket.send(packet);
      }});
      encoder.configure({codec:"vp8",width:canvas.width,height:canvas.height,
        bitrate:240000,framerate:20,latencyMode:"realtime"});
    } catch { error(); }
  }
  function connect(now) {
    nextConnect = now + 10000;
    let socket;
    try {
      const url = new URL("/api/camera/stream?overlay=1", location.href);
      url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(url);
    } catch { return; }
    opened = now;
    frameSocket = socket;
    socket.onopen = () => {
      if (frameSocket === socket && cameraToken === token) socket.send(token);
    };
    socket.onmessage = event => {
      if (frameSocket !== socket || cameraToken !== token) return;
      if (event.data === "ready") {
        setupEncoder(socket);
        ready = true;
        retryAt = 0;
        return;
      }
      const response = JSON.parse(event.data);
      const n = response.ack ?? response;
      showOverlay(response.overlay);
      if (!pending.has(n)) return;
      lastAck = performance.now();
      rtt = .8 * rtt + .2 * (lastAck - pending.get(n));
      for (const sent of pending.keys()) if (sent <= n) pending.delete(sent);
      acknowledged = Math.max(acknowledged,n);
      if (failures) camEl("replay-error").hidden = true;
      failures = retryAt = 0;
    };
    socket.onclose = event => {
      if (frameSocket !== socket) return;
      if (event?.code === 1003) useVP8 = false;
      releaseStream();
      ready = false;
      pending.clear();
      frameSocket = null;
      nextConnect = performance.now() + 1500;
    };
  }
  frameTimer = setInterval(() => {
    if (cameraToken !== token) return;
    const now = performance.now();
    if (stream) updateRemoteView();
    if (now - lastAck > 8000) {
      stopCamera("连接超时，摄像头已停止。网络恢复后请重新开启。");
      return;
    }
    if (stream && !frameSocket && now >= nextConnect) connect(now);
    if (frameSocket && ((!ready && now - opened > 6500) ||
        (pending.size && now - pending.values().next().value > 5000))) {
      releaseStream();
      frameSocket.close();
      frameSocket = null;
      ready = false;
      pending.clear();
      nextConnect = now + 1500;
    }
    // Keep HTTP available during negotiation. Never queue stale camera frames.
    const slow = rtt > 180 || failures > 0;
    const socket = ready && frameSocket?.readyState === 1 ? frameSocket : null;
    // Give the socket a head start instead of competing with full JPEG uploads.
    if (stream && !socket && frameSocket && (now-opened < 1800 || inflight || now-lastSent < 850)) return;
    const congested = pending.size >= (encoder ? 16 : 10) || rtt > 950;
    if (socket ? (pending.size >= (encoder ? 20 : 14) || socket.bufferedAmount > 65536 ||
        encoder?.encodeQueueSize > 1 ||
        now - lastSent < (congested ? 90 : 40)) :
        (now < retryAt || now - lastSent < (slow ? 90 : 40) || inflight >= (slow ? 3 : 2))) return;
    if (camVideo.readyState < 2 || camVideo.currentTime === previous) return;
    lastSent = now;
    previous = camVideo.currentTime;
    const n = ++seq;
    const elapsed = Math.round(performance.now() - started);
    ctx.drawImage(camVideo,0,0,canvas.width,canvas.height);
    if (stream && view?.getContext) {
      const picture = pictures[n % 28] ??= document.createElement("canvas");
      if (picture.width !== canvas.width || picture.height !== canvas.height) {
        picture.width = canvas.width;
        picture.height = canvas.height;
      }
      picture.seq = n;
      picture.getContext("2d").drawImage(canvas,0,0);
      if (socket && encoder) {
        let frame;
        try {
          frame = new VideoFrame(canvas,{timestamp:n*50000});
          pending.set(n,now);
          encoder.encode(frame,{keyFrame:n%60===0});
        }
        catch { useVP8=false; socket.close(); }
        finally { frame?.close(); }
        return;
      }
    }
    inflight++;
    canvas.toBlob(async blob => {
      try {
        if (cameraToken !== token || !blob) return;
        if (socket) {
          if (frameSocket !== socket || socket.readyState !== 1 || n <= acknowledged) return;
          const header = new DataView(new ArrayBuffer(8));
          header.setUint32(0,n);
          header.setUint32(4,elapsed);
          socket.send(new Blob([header,blob]));
          pending.set(n,now);
          return;
        }
        const res = await fetch("/api/camera/frame?seq=" + n + "&elapsed_ms=" + elapsed + (stream ? "&compact=true" : ""), {
          method:"POST", headers:{"X-Camera-Token":token},body:blob, signal:AbortSignal.timeout(stream ? 5500 : 3000)
        });
        if (cameraToken !== token || n <= acknowledged) return;
        if ([401,403,409,413,422].includes(res.status)) {
          stopCamera("摄像头会话已失效或画面无效，请重新开启。");
          return;
        }
        if (!res.ok) throw new Error();
        if (stream && res.json) showOverlay((await res.json()).overlay);
        if (cameraToken !== token || n <= acknowledged) return;
        acknowledged = n;
        lastAck = performance.now();
        rtt = .7 * rtt + .3 * (lastAck - now);
        if (failures) camEl("replay-error").hidden = true;
        failures = retryAt = 0;
      } catch {
        if (cameraToken !== token || n <= acknowledged) return;
        retryAt = performance.now() + Math.min(800, 100 * 2 ** Math.min(failures++,3));
        camEl("replay-error").hidden = false;
        camEl("replay-error").textContent = "网络波动，正在尝试恢复实时检测…";
      } finally { inflight--; }
    }, "image/jpeg", stream ? (!socket || congested ? .40 : .60) : slow ? .75 : .9);
  },50);
}

let pendingFace = "";
function describeCamera() {
  pendingFace = needsCameraEnrollment() ? driverSelect.value : "";
  camEl("cam-start").textContent = pendingFace ? "录入并开始检测" : "开始检测";
  camEl("cam-info").textContent = pendingFace
    ? "为「" + driverName() + "」录入人脸。请本人单独正对镜头，开始时自动截取一帧，仅在 DMS 主机保存人脸特征。"
    : (autoId.checked ? "自动识别驾驶员" : driverName()) + " · 使用当前电脑的摄像头，不采集声音。";
}

async function enrollCameraFrame(id, image, epoch) {
  const profiles = await fetch("/api/drivers", {cache:"no-store", signal:AbortSignal.timeout(8000)});
  if (!profiles.ok) throw new Error("无法核对驾驶员档案，请重试");
  const profile = (await profiles.json()).find(p => p.id === id);
  if (!profile || profile.enrolled) throw new Error("档案已变更，请刷新页面后重试");
  if (epoch !== captureEpoch || !camDialog.open) return;
  const jpeg = Uint8Array.from(atob(image), c => c.charCodeAt(0));
  const res = await fetch("/api/drivers/" + id + "/face", {
    method:"PUT", headers:{"Content-Type":"image/jpeg","If-None-Match":"*"},
    body:jpeg, signal:AbortSignal.timeout(20000)
  });
  if (!res.ok) throw new Error((await res.json()).detail || "录入失败，请重试");
  enrolled.add(id);
  if (driverSelect.value === id) {
    autoId.checked = true;
    showSelection();
  }
}

camEl("open-camera").onclick = () => {
  if (cameraToken) return stopCamera();
  camEl("replay-error").hidden = true;
  describeCamera();
  camDialog.showModal();
  preview();
};
devices.onchange = () => preview(devices.value);
if (camEl("cam-retry")) camEl("cam-retry").onclick = () => preview();
camEl("cam-cancel").onclick = () => camDialog.close();
camDialog.onclose = () => { if (!cameraToken) stopTracks(); };
camEl("cam-stop").onclick = () => stopCamera();
camEl("cam-start").onclick = async () => {
  if (starting || !camVideo.srcObject) return;
  const epoch = captureEpoch;
  const driver = autoId.checked ? "auto" : driverSelect.value;
  const remote = location.hostname.endsWith(".ts.net");
  if (pendingFace !== (needsCameraEnrollment() ? driver : "")) {
    describeCamera();
    return;
  }
  starting = true;
  devices.disabled = camEl("cam-start").disabled = true;
  cameraMessage("正在连接检测服务…");
  try {
    const images = [];
    for (let i=0; i<(driver==="auto" ? 4 : 1); i++) {
      if (i) await new Promise(resolve => setTimeout(resolve,160));
      if (epoch !== captureEpoch) return;
      ctx.drawImage(camVideo,0,0,canvas.width,canvas.height);
      images.push(canvas.toDataURL("image/jpeg",remote && !pendingFace ? .70 : .86).split(",")[1]);
    }
    if (pendingFace) {
      cameraMessage("正在录入人脸…");
      await enrollCameraFrame(driver, images[0], epoch);
      if (epoch !== captureEpoch || !camDialog.open) return;
      describeCamera();
      cameraMessage("已录入「" + driverName() + "」，正在开始检测…");
    }
    if (remote) compactView(true);
    const res = await fetch("/api/camera/start" + (driver ? "?driver_id="+encodeURIComponent(driver) : ""), {
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(images),signal:AbortSignal.timeout(45000)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "连接失败");
    cameraToken = data.token;
    if (epoch !== captureEpoch || !camDialog.open) return stopCamera();
    compactView(!!data.stream);
    pump(cameraToken, data.stream, data.vp8);
    camDialog.close();
    tick();
    refreshEvents();
  } catch (err) {
    if (epoch === captureEpoch) {
      compactView(false);
      cameraMessage("无法开始检测，" + err.message);
      camEl("cam-start").disabled = false;
    }
  } finally { starting = false; devices.disabled = false; }
};

function updateCameraControls(s) {
  const cam = !!s.browser_camera;
  const live = cam && !s.ended;
  const button = camEl("open-camera");
  button.disabled = starting || switching || (live && !cameraToken);
  button.classList.toggle("stop",!!cameraToken);
  button.querySelector("span").textContent = cameraToken ? "停止摄像头" : live ? "摄像头使用中" : "开启摄像头";
  camEl("cam-stop").hidden = !cameraToken;
  camEl("open-import").disabled = live || !!cameraToken || switching;
  camEl("btn-pause").hidden = live;
  camEl("timeline").hidden = cam;
  camEl("live").hidden = compactCamera || (cam && s.ended);
  camEl("live").classList.toggle("camera-mirror",cam && !s.preview_mirrored);
  camEl("cam-off").hidden = !cam || !s.ended;
  if (cam) {
    camEl("replay").hidden = camEl("play-again").hidden = true;
    camEl("btn-pause").textContent = "返回视频";
    camEl("play-status").textContent = live ? "实时检测" : "已停止";
    updateRemoteView();
    camEl("timecode").textContent = "采集 " + Number(s.t || 0).toFixed(1) + " s";
  }
}

function leaveCamera() {
  if (camDialog.open) camDialog.close();
  if (cameraToken || camVideo.srcObject || starting) stopCamera();
}
window.addEventListener("pagehide",leaveCamera);
document.addEventListener("visibilitychange",()=>{ if (document.hidden) leaveCamera(); });
