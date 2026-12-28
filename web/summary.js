"use strict";

// Current trips and archived reports share the same plain-text format.
function renderDrivingSummary(container, summary) {
  const text = (summary || "").trim();
  const marker = /(?:驾驶建议|行车建议|安全建议|(?:^|\n)建议)\s*[:：]/.exec(text);
  const analysis = (marker ? text.slice(0, marker.index) : text).trim();
  const advice = marker ? text.slice(marker.index + marker[0].length).trim() : "";
  container.replaceChildren();

  function card(title, kind) {
    const section = document.createElement("section");
    section.className = "driving-report " + kind;
    const heading = document.createElement("h3");
    heading.textContent = title;
    section.append(heading);
    container.append(section);
    return section;
  }

  if (analysis) {
    const section = card("驾驶分析", "analysis");
    for (const part of analysis.split(/\n+|(?=重点时段\s*[:：])/)) {
      const line = part.trim().replace(/^(?:总体情况|驾驶分析)\s*[:：]\s*/, "");
      if (!line) continue;
      const p = document.createElement("p");
      p.textContent = line;
      section.append(p);
    }
  }
  if (advice) {
    const section = card("驾驶建议", "advice");
    const list = document.createElement("ul");
    for (const part of advice.split(/[；\n]+/)) {
      if (!part.trim()) continue;
      const li = document.createElement("li");
      li.textContent = part.trim();
      list.append(li);
    }
    section.append(list);
  }
  if (!text) container.textContent = "暂无驾驶总结";
}
