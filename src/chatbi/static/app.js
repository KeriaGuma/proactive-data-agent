(() => {
  let sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
  let pendingClarificationId = null;
  let lastQuestion = "";
  let chartInstance = null;

  const principalSelect = document.getElementById("principalSelect");
  const modeSelect = document.getElementById("modeSelect");
  const timeline = document.getElementById("timeline");
  const traceList = document.getElementById("traceList");
  const chartBox = document.getElementById("chartBox");
  const artifactView = document.getElementById("artifactView");
  const citationView = document.getElementById("citationView");
  const feedbackBox = document.getElementById("feedbackBox");
  const feedbackForm = document.getElementById("feedbackForm");
  const fbSql = document.getElementById("fbSql");
  const fbNote = document.getElementById("fbNote");
  const fbStatus = document.getElementById("fbStatus");
  const skillSaveRow = document.getElementById("skillSaveRow");
  const skillNameInput = document.getElementById("skillNameInput");
  const saveSkillBtn = document.getElementById("saveSkillBtn");
  const skillSaveStatus = document.getElementById("skillSaveStatus");
  const skillList = document.getElementById("skillList");
  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");

  async function refreshSkills() {
    const res = await fetch("/api/v1/skills");
    const data = await res.json();
    const skills = data.skills || [];
    if (!skills.length) {
      skillList.textContent = "暂无已保存技能（完成一次问数或归因后可点击上方固化）";
      return;
    }
    skillList.innerHTML = skills
      .map(
        (s) =>
          `<div class="skill-item"><div><strong>${s.name}</strong> <span style="color:#38bdf8">[${s.kind}]</span></div><button type="button" class="btn-secondary" data-skill-id="${s.id}">▶ 零模型重跑</button></div>`
      )
      .join("");
    skillList.querySelectorAll("button[data-skill-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sid = btn.getAttribute("data-skill-id");
        appendTrace("SKILL_REPLAY", `Running ${sid} (0 LLM calls, live RLS=${principalSelect.value})`);
        const r = await fetch(`/api/v1/skills/${sid}/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Tenant-Principal": principalSelect.value || "hq_analyst" },
          body: JSON.stringify({}),
        });
        const out = await r.json();
        if (!r.ok) {
          appendMessage("agent", `<span style="color:#f87171">${out.detail || r.status}</span>`);
          return;
        }
        const resObj = out.result || {};
        if (out.kind === "investigation_sop") {
          appendMessage("agent", `<strong>Skill《${out.skill_name}》重放完成</strong>（0 次模型调用，缓存命中 ${out.cache_hits} 次）`);
          artifactView.innerHTML = `<pre class="sql-box">${JSON.stringify(resObj.report.overview, null, 2)}</pre>`;
        } else {
          appendMessage("agent", `<strong>Skill《${out.skill_name}》重放完成</strong> · ${resObj.row_count} 行（0 次模型调用，缓存命中 ${out.cache_hits} 次）`);
          renderChart(resObj.columns, resObj.preview);
          artifactView.innerHTML = renderTable(resObj.columns, resObj.preview) + (resObj.sql ? `<pre class="sql-box">${resObj.sql}</pre>` : "");
        }
      });
    });
  }

  saveSkillBtn.addEventListener("click", async () => {
    const name = skillNameInput.value.trim();
    if (!name) return;
    skillSaveStatus.textContent = "保存中...";
    const r = await fetch("/api/v1/skills", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Tenant-Principal": principalSelect.value || "hq_analyst" },
      body: JSON.stringify({ session_id: sessionId, name, description: lastQuestion }),
    });
    const out = await r.json();
    if (r.ok) {
      skillSaveStatus.textContent = `已固化 [${out.skill.kind}]`;
      skillNameInput.value = "";
      refreshSkills();
    } else {
      skillSaveStatus.textContent = `失败: ${out.detail || r.status}`;
    }
  });

  function renderChart(columns, rows) {
    if (!columns || columns.length < 2 || !rows || rows.length < 2) {
      chartBox.textContent = "单值结果无需图表，包含维度与数值列时自动渲染";
      return;
    }
    const labels = rows.slice(0, 12).map((r) => String(r[0] ?? "NULL"));
    const values = rows.slice(0, 12).map((r) => Number(r[1]));
    if (values.some((v) => Number.isNaN(v))) {
      chartBox.textContent = "非数值序列，暂不渲染图表";
      return;
    }
    const isTime = /month|date|day|quarter|year/i.test(columns[0]);
    if (window.echarts) {
      chartBox.innerHTML = "";
      chartBox.style.height = "220px";
      chartInstance = window.echarts.init(chartBox);
      chartInstance.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        grid: { left: 55, right: 16, top: 20, bottom: 32 },
        xAxis: { type: "category", data: labels, axisLabel: { color: "#94a3b8", fontSize: 10 } },
        yAxis: { type: "value", axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { lineStyle: { color: "#334155" } } },
        series: [{ name: columns[1], type: isTime ? "line" : "bar", smooth: isTime, data: values, itemStyle: { color: "#38bdf8" } }],
      });
    } else {
      // Offline zero-dependency SVG fallback
      const maxVal = Math.max(...values.map(Math.abs), 1);
      const bars = labels
        .map((lbl, i) => {
          const pct = Math.round((Math.abs(values[i]) / maxVal) * 100);
          return `<div style="display:flex;align-items:center;gap:8px;margin:3px 0"><span style="width:72px;overflow:hidden;text-overflow:ellipsis">${lbl}</span><div style="flex:1;background:#0b1120;height:12px;border-radius:3px"><div style="width:${pct}%;background:#38bdf8;height:100%;border-radius:3px"></div></div><span style="width:70px;text-align:right">${values[i]}</span></div>`;
        })
        .join("");
      chartBox.innerHTML = `<div style="width:100%">${bars}</div>`;
    }
  }

  feedbackForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    fbStatus.textContent = "提交中...";
    const resp = await fetch("/api/v1/feedback", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Tenant-Principal": principalSelect.value || "hq_analyst",
      },
      body: JSON.stringify({ question: lastQuestion || "manual", corrected_sql: fbSql.value, note: fbNote.value }),
    });
    const res = await resp.json();
    if (resp.ok) {
      fbStatus.textContent = `已入库回流 Hybrid RAG（当前 Few-shot 样本库共 ${res.few_shot_corpus_size} 条）`;
      fbNote.value = "";
    } else {
      fbStatus.textContent = `提交失败: ${res.detail || resp.status}`;
    }
  });

  async function initCatalog() {
    const res = await fetch("/api/v1/catalog");
    const data = await res.json();
    principalSelect.innerHTML = data.principals
      .map((p) => `<option value="${p.id}">${p.display_name}</option>`)
      .join("");
  }

  function appendMessage(role, html) {
    const empty = timeline.querySelector(".empty-hint");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = `msg msg-${role}`;
    div.innerHTML = html;
    timeline.appendChild(div);
    timeline.scrollTop = timeline.scrollHeight;
  }

  function appendTrace(tag, detail) {
    const li = document.createElement("li");
    li.className = "trace-item";
    li.textContent = `[${tag}] ${detail}`;
    traceList.appendChild(li);
  }

  function renderTable(columns, rows) {
    if (!columns || !columns.length) return "";
    const head = `<tr>${columns.map((c) => `<th>${c}</th>`).join("")}</tr>`;
    const body = (rows || [])
      .slice(0, 15)
      .map((r) => `<tr>${r.map((v) => `<td>${v ?? "NULL"}</td>`).join("")}</tr>`)
      .join("");
    return `<table class="data-grid"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderCitations(citations) {
    if (!citations || !citations.length) {
      citationView.textContent = "暂无引用";
      return;
    }
    citationView.innerHTML = citations
      .map(
        (c) =>
          `<div style="margin-bottom:6px"><strong>${c.chunk_id}</strong> (${c.heading}) · sha256: <code>${(c.doc_sha256 || "").slice(0, 12)}</code></div>`
      )
      .join("");
  }

  document.getElementById("newSessionBtn").addEventListener("click", () => {
    sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
    pendingClarificationId = null;
    timeline.innerHTML = "";
    traceList.innerHTML = "";
    artifactView.textContent = "已切换新会话";
    citationView.textContent = "暂无引用";
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = messageInput.value.trim();
    if (!message) return;
    lastQuestion = message;
    messageInput.value = "";
    traceList.innerHTML = "";
    appendMessage("user", message);

    const payload = {
      session_id: sessionId,
      message,
      mode: modeSelect.value,
      clarification_id: pendingClarificationId,
    };
    pendingClarificationId = null;

    const resp = await fetch("/api/v1/chat/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Tenant-Principal": principalSelect.value || "hq_analyst",
      },
      body: JSON.stringify(payload),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        const lines = frame.split("\n");
        const evLine = lines.find((l) => l.startsWith("event: "));
        const dataLine = lines.find((l) => l.startsWith("data: "));
        if (!evLine || !dataLine) continue;
        const evName = evLine.slice(7).trim();
        const evObj = JSON.parse(dataLine.slice(6));
        const d = evObj.data || {};

        if (evName === "route_selected") {
          appendTrace("ROUTE", `${d.route} (${d.reason})`);
        } else if (evName === "context_retrieved") {
          appendTrace("HYBRID_RAG", `FK-Closed Tables: ${(d.tables_fk_closed || []).join(", ")} | Chunks: ${(d.chunks_fused || []).length}`);
        } else if (evName === "ambiguity_check" && (d.unresolved_terms || []).length) {
          appendTrace("AMBIGUITY_GATE", `Unresolved: ${d.unresolved_terms.join(", ")}`);
        } else if (evName === "model_step") {
          appendTrace(`STEP_${d.step}`, `Calling tool: ${d.tool}`);
        } else if (evName === "cache_hit") {
          appendTrace("CACHE_HIT", `${d.kind} (${d.cache_key})`);
        } else if (evName === "hypothesis_update") {
          appendTrace("HYPOTHESIS", `${d.id} (${d.kind}) -> ${d.status}`);
        } else if (evName === "awaiting_user") {
          pendingClarificationId = d.id;
          appendMessage("agent", `<strong>需确认口径 [${d.term}]：</strong> ${d.question}`);
        } else if (evName === "completed") {
          renderCitations(d.rag_citations || []);
          if (d.kind === "investigation_report") {
            const ov = d.report.overview || {};
            appendMessage(
              "agent",
              `<strong>异动调查完成</strong> · 数据库查询 ${d.report.database_executions} 次 · 拆解维度 ${(d.report.dimension_breakdowns || []).length} 个 · 假设检验 ${(d.report.hypotheses || []).length} 项`
            );
            artifactView.innerHTML = `<pre class="sql-box">${JSON.stringify(ov, null, 2)}</pre>`;
            skillSaveRow.style.display = "flex";
            skillSaveStatus.textContent = "";
          } else {
            appendMessage("agent", `<strong>查询完成</strong> · 共 ${d.row_count} 行（缓存命中 ${d.cache_hits || 0} 次）`);
            renderChart(d.columns, d.preview);
            artifactView.innerHTML =
              renderTable(d.columns, d.preview) + (d.sql ? `<pre class="sql-box">${d.sql}</pre>` : "");
            skillSaveRow.style.display = "flex";
            skillSaveStatus.textContent = "";
            feedbackBox.style.display = "block";
            fbSql.value = d.sql || "";
            fbStatus.textContent = "";
          }
        } else if (evName === "error") {
          appendMessage("agent", `<span style="color:#f87171">${d.error}</span>`);
        }
      }
    }
  });

  initCatalog();
  refreshSkills();
})();
