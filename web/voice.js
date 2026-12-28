/* Playback stays on the viewing device. No camera or driver data goes to a speech service. */
(() => {
  const toggle = document.getElementById("voice-toggle");
  const test = document.getElementById("voice-test");
  const clips = {};
  for (const name of ["fatigue","hands","test"]) {
    clips[name] = new Audio("/static/voice-"+name+".wav");
    clips[name].preload = "auto";
  }
  let enabled = true, blocked = false, playing = "", run, frame, lastFrame = 0;
  let due = {}, active = [], serial = 0;
  try { enabled = localStorage.getItem("dms.voice") !== "off"; } catch {}
  function render() {
    toggle.textContent = !enabled ? "语音已关" : blocked ? "点击启用语音" : "语音已开";
    toggle.setAttribute("aria-pressed",String(enabled && !blocked));
    toggle.classList.toggle("blocked",blocked);
    test.disabled = !enabled || playing === "fatigue" || playing === "hands";
  }
  function stop() {
    active = [];
    if (playing) {
      serial++;
      clips[playing].pause();
      playing = "";
      render();
    }
  }
  function play(key) {
    const id = ++serial, clip = clips[key];
    playing = key;
    render();
    clip.currentTime = 0;
    clip.onended = () => {
      if (serial !== id) return;
      playing = "";
      render();
      next();
    };
    clip.play().catch(() => {
      if (serial !== id) return;
      playing = "";
      blocked = true;
      delete due[key];
      render();
    });
  }
  function next() {
    const now = performance.now();
    if (!enabled || blocked || playing || document.hidden || now-lastFrame > 2000) return;
    const key = active.find(k => now >= (due[k] || 0));
    if (key) {
      due[key] = now + (key === "fatigue" ? 15000 : 10000);
      play(key);
    }
  }
  function update(s) {
    if (!s || s.loading || s.error || s.paused || s.ended || !s.driving || document.hidden) {
      if (playing !== "test") stop();
      else active = [];
      return;
    }
    if (run !== s.run_id) {
      if (playing !== "test") stop();
      run = s.run_id;
      due = {};
      frame = null;
    }
    if (frame !== s.idx) { frame = s.idx; lastFrame = performance.now(); }
    const hands = s.behavior?.hands === 2 && s.alerts?.system?.some(e => e.key === "both_hands");
    if (playing === "hands" && !hands) stop();
    active = [];
    if (s.fatigue?.level >= 2) active.push("fatigue");
    if (hands) active.push("hands");
    next();
  }
  toggle.onclick = () => {
    enabled = blocked || !enabled;
    blocked = false;
    stop();
    try { localStorage.setItem("dms.voice",enabled ? "on" : "off"); } catch {}
    render();
    if (enabled) play("test");
  };
  test.onclick = () => {
    if (!enabled || test.disabled) return;
    blocked = false;
    stop();
    play("test");
  };
  document.addEventListener("visibilitychange",()=>{ if (document.hidden) stop(); });
  window.addEventListener("pagehide",stop);
  window.dmsVoice = {update,stop};
  render();
})();
