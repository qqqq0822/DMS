/* A registration preview is independent of the monitoring session. */
function setupRegistration(dialog, name, status, save, cancel, onSuccess, onBack) {
  const form = name.form;
  const preview = document.createElement("video");
  preview.autoplay = preview.muted = preview.playsInline = true;
  preview.className = "enroll-preview";
  preview.hidden = true;
  const camera = document.createElement("button");
  camera.type = "button";
  camera.className = "enroll-camera";
  const hint = document.createElement("p");
  hint.textContent = "请本人单独正对镜头。点击拍照注册时才发送一帧到 DMS 主机，只保存人脸特征。";
  status.before(camera, preview, hint);
  let epoch = 0, saving = false, ready = false;
  function stop() {
    epoch++;
    preview.srcObject?.getTracks().forEach(track => track.stop());
    preview.srcObject = null;
    preview.hidden = true;
    ready = false;
    camera.textContent = "开启摄像头录入人脸";
    save.textContent = form.dataset.driver ? "拍照录入" : "仅注册姓名";
    save.disabled = saving || !!form.dataset.driver;
  }
  stop();
  dialog.addEventListener("close",stop);
  dialog.addEventListener("cancel", e => { if (saving) e.preventDefault(); });
  cancel.onclick = () => { stop(); if (onBack) onBack(); else dialog.close(); };
  window.addEventListener("pagehide",stop);
  document.addEventListener("visibilitychange",()=>{
    if (document.hidden && dialog.open && !saving) stop();
  });
  camera.onclick = async () => {
    status.textContent = "";
    if (!preview.hidden) return stop();
    const ticket = ++epoch;
    preview.hidden = false;
    camera.textContent = "关闭摄像头";
    save.disabled = true;
    status.textContent = "正在连接本机摄像头…";
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("请使用 HTTPS 或 localhost 打开页面");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio:false, video:{facingMode:"user",width:{ideal:960},height:{ideal:720}}
      });
      if (ticket !== epoch || !dialog.open) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      preview.srcObject = stream;
      stream.getVideoTracks()[0].onended = () => {
        if (ticket !== epoch || saving) return;
        stop();
        status.textContent = "摄像头断开，请重新开启";
      };
      await preview.play();
      if (ticket !== epoch) return;
      ready = true;
      save.disabled = false;
      save.textContent = form.dataset.driver ? "拍照录入" : "拍照并注册";
      status.textContent = "";
    } catch (err) {
      if (ticket !== epoch) return;
      stop();
      status.textContent = err.name === "NotAllowedError" ? "请允许当前网站使用摄像头" :
        err.name === "NotReadableError" ? "摄像头被占用，请先停止检测后重试" : err.message;
    }
  };
  form.onsubmit = async event => {
    event.preventDefault();
    const id = form.dataset.driver;
    if (saving || (!ready && (id || !preview.hidden))) return;
    const body = {name:name.value.trim()};
    if (!body.name) { status.textContent = "请填写姓名或昵称"; return; }
    saving = true;
    save.disabled = cancel.disabled = camera.disabled = name.disabled = true;
    status.textContent = ready ? "正在核对人脸…" : "正在注册…";
    try {
      if (ready) {
        if (preview.readyState < 2 || !preview.videoWidth) throw new Error("请等预览清晰后重新拍摄");
        const canvas = document.createElement("canvas");
        const scale = Math.min(1,960/Math.max(preview.videoWidth,preview.videoHeight));
        canvas.width = Math.round(preview.videoWidth*scale);
        canvas.height = Math.round(preview.videoHeight*scale);
        canvas.getContext("2d").drawImage(preview,0,0,canvas.width,canvas.height);
        body.image = canvas.toDataURL("image/jpeg",.9).split(",")[1];
        if (!body.image) throw new Error("拍照失败，请重试");
      }
      const res = id ? await fetch("/api/drivers/"+encodeURIComponent(id)+"/face", {
        method:"PUT", headers:{"Content-Type":"image/jpeg","If-None-Match":"*"},
        body:Uint8Array.from(atob(body.image), c=>c.charCodeAt(0)), signal:AbortSignal.timeout(30000)
      }) : await fetch(body.image ? "/api/drivers/capture" : "/api/drivers",{
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify(body), signal:AbortSignal.timeout(30000)
      });
      const profile = await res.json();
      if (!res.ok) throw new Error(profile.detail || "注册失败");
      stop();
      if (!onBack) dialog.close();
      onSuccess(id ? {id,name:body.name,enrolled:true} : profile);
    } catch (err) {
      status.textContent = err.message;
    } finally {
      saving = false;
      save.disabled = cancel.disabled = camera.disabled = name.disabled = false;
      if (document.hidden || preview.srcObject?.active === false) stop();
    }
  };
  return {stop, camera};
}
