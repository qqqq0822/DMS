"use strict";
const el = id => document.getElementById(id);
let people = [], selected = null, version = 0, summaryVersion = 0;
let showHistory = false;
const api = "/api/drivers";
async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "请求失败，请刷新重试");
  return data;
}
function item(tag, text, cls = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = cls;
  return node;
}
function notice(text, error = false) {
  el("notice").textContent = text;
  el("notice").className = error ? "error" : "";
}
function render(preferred = selected?.id) {
  showHistory = false;
  const term = el("search").value.trim().toLowerCase(), filter = el("filter").value;
  const filtered = people.filter(p => p.name.toLowerCase().includes(term) &&
    (!filter || p.enrolled === (filter === "yes")));
  selected = filtered.find(p => p.id === preferred) || filtered[0];
  el("people").replaceChildren();
  for (const p of filtered) {
    const row = item("button", "", "person");
    row.setAttribute("aria-pressed", String(p === selected));
    row.append(item("span",p.name),item("small",p.enrolled ? "已录入" : "待录入",p.enrolled ? "yes" : ""));
    row.onclick = () => render(p.id);
    el("people").append(row);
  }
  if (!selected) el("people").append(item("p", people.length ? "没有符合条件的驾驶员" : "暂无驾驶员，请先注册", "muted"));
  el("empty").hidden = !!selected;
  el("detail").hidden = !selected;
  const ticket = ++version;
  if (!selected) return;
  el("person").textContent = selected.name;
  el("remove").hidden = !selected.enrolled;
  el("capture").hidden = selected.enrolled;
  el("hint").textContent = selected.enrolled ? "已录入人脸，可自动识别" : "待录入人脸，请本人单独正对镜头。";
  historyFor(selected,ticket);
}
async function refresh(id = selected?.id) {
  refreshTrips();
  const seq = ++refresh.seq;
  try {
    const data = await request(api);
    if (seq !== refresh.seq) return;
    people = data;
    const count = people.filter(p => p.enrolled).length;
    el("total").textContent = people.length;
    el("known").textContent = count;
    el("pending").textContent = people.length - count;
    render(id);
  } catch (err) { notice(err.message,true); }
}
refresh.seq = 0;
el("history-toggle").onclick = () => {
  showHistory = !showHistory;
  historyFor(selected, ++version);
};
async function historyFor(person, ticket) {
  const box = el("history");
  const toggle = el("history-toggle");
  toggle.hidden = true;
  box.textContent = "正在读取记录…";
  try {
    const records = (await request(api + "/" + person.id + "/runs"))
      .filter(run => run.ongoing || run.filename !== "浏览器摄像头" || run.duration !== 0);
    if (ticket !== version) return;
    if (records.length <= 1) showHistory = false;
    toggle.hidden = records.length <= 1;
    toggle.textContent = showHistory ? "收起历史记录" : "查看历史记录（"+(records.length-1)+"）";
    toggle.setAttribute("aria-expanded",String(showHistory));
    const runs = showHistory ? records : records.slice(0,1);
    box.replaceChildren();
    if (!runs.length) box.append(item("p","暂无检测记录","muted"));
    const choices = new Map();
    const tools = item("div","","bar record-tools");
    const all = item("input","");
    all.type = "checkbox";
    const label = item("label","");
    label.append(all, "全选本页");
    const batch = item("button","批量删除","delete-record");
    tools.append(label,batch);
    const picked = () => [...choices].filter(([check]) => check.checked).map(([,run]) => run);
    function updateSelection() {
      const n = picked().length;
      all.checked = n > 0 && n === choices.size;
      all.indeterminate = n > 0 && n < choices.size;
      batch.disabled = !n;
      batch.textContent = "批量删除（" + n + "）";
    }
    all.onchange = () => {
      for (const check of choices.keys()) check.checked = all.checked;
      updateSelection();
    };
    batch.onclick = () => removeRecords(picked(),true);
    async function removeRecords(records,bulk) {
      if (!records.length || ticket !== version) return;
      const first = records[0];
      const target = bulk ? "选中的 " + records.length + " 条检测记录" :
        "这条检测记录\n" + new Date(first.started).toLocaleString("zh-CN") + " · " + first.filename;
      if (!confirm("确定删除「"+person.name+"」的"+target+"？\n\n没有其他驾驶员关联的行程总结也将从列表移除。本地文件保留，后台无法恢复。")) return;
      const controls = [...box.querySelectorAll("input,button")].filter(c => !c.disabled);
      controls.forEach(c => c.disabled = true);
      try {
        const url = api + "/" + encodeURIComponent(person.id) + "/runs/";
        if (bulk) {
          await request(url+"batch-delete", {method:"POST",headers:{"Content-Type":"application/json"},
            body:JSON.stringify({trip_ids:records.map(r => r.trip_id)})});
        } else {
          await request(url+encodeURIComponent(first.trip_id), {method:"DELETE"});
        }
        notice("已删除「"+person.name+"」的 "+records.length+" 条检测记录");
        if (selected?.id === person.id) historyFor(person,++version);
        refreshTrips();
      } catch (err) {
        controls.forEach(c => c.disabled = false);
        notice(err.message,true);
      }
    }
    for (const run of runs) {
      const card = item("details","");
      const prefix = run.ongoing ? "本次检测 · " : run === records[0] ? "最近一次 · " : "";
      const title = item("summary",prefix + run.filename);
      const status = run.ongoing ? " · 进行中" : (run.completed ? " · 已完成" : " · 未完成（已归档）");
      const dur = run.duration != null ? " · 时长 " + Math.round(run.duration) + " 秒" : "";
      title.append(item("small",new Date(run.started).toLocaleString("zh-CN") + status + dur +
        " · 全程 " + run.events.length + " 条事件"));
      card.append(title);
      for (const event of run.events) card.append(item("p",event.time_sec+" 秒　L"+event.level+"　"+event.message));
      if (run.trip_id && !run.ongoing) {
        const button = item("button","整次驾驶 AI 总结");
        button.onclick = () => report(null,{id:run.trip_id,filename:run.filename});
        card.append(button);
      } else if (!run.events.length) card.append(item("p","暂无事件"));
      const row = item("div","","record-row");
      const check = item("input","");
      check.type = "checkbox";
      check.disabled = !run.trip_id || !!run.ongoing;
      check.setAttribute("aria-label", "选择 "+new Date(run.started).toLocaleString("zh-CN")+" "+run.filename);
      if (showHistory) row.append(check);
      else row.classList.add("latest-record");
      row.append(card);
      if (run.trip_id && !run.ongoing) {
        choices.set(check,run);
        check.onchange = updateSelection;
        const del = item("button","删除记录","delete-record");
        del.onclick = () => removeRecords([run],false);
        row.append(del);
      }
      box.append(row);
    }
    if (showHistory && choices.size) {
      box.prepend(tools);
      updateSelection();
    }
  } catch (err) { if (ticket === version) box.textContent = err.message; }
}
let tripsVersion = 0;
async function refreshTrips() {
  const ticket = ++tripsVersion;
  const box = el("trips");
  try {
    const trips = await request("/api/trips");
    if (ticket !== tripsVersion) return;
    if (box.dataset.ids === JSON.stringify(trips)) return;
    box.dataset.ids = JSON.stringify(trips);
    box.textContent = trips.length ? "" : "整次驾驶结束后自动生成总结。";
    for (const trip of trips) {
      const row = item("div","","bar");
      row.append(item("span",new Date(trip.started).toLocaleString("zh-CN")+" · "+trip.filename+
        " · 时长 "+Math.round(trip.duration)+" 秒 · "+(trip.completed ? "已完成" : "未完成")+
        (trip.segments > 1 ? "（中途换过驾驶员，已合并）" : "")));
      const open = item("button","查看整次总结");
      open.onclick = () => report(null,trip);
      row.append(open);
      box.append(row);
    }
  } catch (err) {
    if (ticket !== tripsVersion) return;
    delete box.dataset.ids;
    box.textContent = err.message;
  }
}
setInterval(()=>{if (!document.hidden && el("trips").parentElement.open) refreshTrips();},5000);
async function report(person,run) {
  const id = ++summaryVersion;
  el("source").textContent = (person?.name || "整次驾驶")+" · "+run.filename;
  el("report").textContent = "正在使用本地模型生成总结…";
  el("summary").showModal();
  try {
    const url = person ? "/api/summary/"+run.id+"?driver_id="+person.id : "/api/trips/"+run.id+"/summary";
    const data = await request(url,{method:"POST"});
    if (id === summaryVersion) renderDrivingSummary(el("report"), data.summary);
  } catch (err) { if (id === summaryVersion) el("report").textContent = err.message; }
}
function resetFilters() { el("search").value = el("filter").value = ""; }
async function remove(faceOnly) {
  const person = selected;
  if (!person || !confirm(faceOnly ? "移除「"+person.name+"」的人脸特征？检测记录将保留。" :
      "确定删除驾驶员「"+person.name+"」？姓名、人脸特征及历史记录关联将永久删除。主机上的视频、日志和总结文件会保留。同名注册无法恢复原记录。")) return;
  el("del").disabled = el("remove").disabled = true;
  try {
    await request(api+"/"+person.id+(faceOnly?"/face":""),{method:"DELETE"});
    try {
      if (localStorage.getItem("dms.driver") === person.id) localStorage.removeItem("dms.driver");
    } catch {}
    notice(person.name + (faceOnly ? " 的人脸特征已移除" : " 的档案已删除"));
    await refresh();
  } catch (err) { notice(err.message,true); }
  finally { el("del").disabled = el("remove").disabled = false; }
}
el("search").oninput = el("filter").onchange = () => render();
const renameDialog = el("rename-dialog"), renameName = el("rename-name");
el("rename").onclick = () => {
  if (!selected) return;
  renameDialog.dataset.driver = selected.id;
  renameName.value = selected.name;
  el("rename-error").textContent = "";
  renameDialog.showModal();
  renameName.select();
};
el("rename-cancel").onclick = () => renameDialog.close();
renameDialog.oncancel = e => { if (el("rename-save").disabled) e.preventDefault(); };
el("rename-form").onsubmit = async e => {
  e.preventDefault();
  const id = renameDialog.dataset.driver;
  const save = el("rename-save");
  if (save.disabled) return;
  save.disabled = el("rename-cancel").disabled = renameName.readOnly = true;
  try {
    const driver = await request(api+"/"+encodeURIComponent(id), {
      method:"PATCH", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({name:renameName.value})
    });
    renameDialog.close();
    if (!driver.name.toLowerCase().includes(el("search").value.trim().toLowerCase())) el("search").value = "";
    notice("驾驶员已重命名为「"+driver.name+"」");
    refresh(id);
  } catch (err) {
    el("rename-error").textContent = err.message;
    renameName.focus();
    renameName.select();
  } finally {
    save.disabled = el("rename-cancel").disabled = renameName.readOnly = false;
  }
};
el("del").onclick = () => remove(false);
el("remove").onclick = () => remove(true);
el("close").onclick = () => el("summary").close();
el("refresh").onclick = () => { notice(""); refresh(); };
el("capture").onclick = () => {
  localStorage.setItem("dms.driver",selected.id);
  localStorage.setItem("dms.autoId","false");
};
el("create").onclick = () => {
  el("new-form").reset();
  el("problem").textContent = "";
  el("register").showModal();
};
setupRegistration(el("register"), el("name"), el("problem"), el("save"), el("cancel"), p => {
  resetFilters();
  if (p.enrolled) {
    try { localStorage.setItem("dms.autoId","true"); } catch {}
  }
  notice("已注册「"+p.name+"」"+(p.enrolled ? "，人脸已录入。" : "，可前往监测中心录入人脸。"));
  refresh(p.id);
});
refresh();
