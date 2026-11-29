(() => {
  let sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
  let pendingClarificationId = null;
  let lastQuestion = "";
  let chartInstance = null;
  let sessionToken = null;
  let currentRole = "admin";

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

  const tabProactive = document.getElementById("tabProactive");
  const tabChat = document.getElementById("tabChat");
  const proactiveView = document.getElementById("proactiveView");
  const chatView = document.getElementById("chatView");
  const openAlertBadge = document.getElementById("openAlertBadge");
  const daemonStatusBadge = document.getElementById("daemonStatusBadge");
  const feishuModeBadge = document.getElementById("feishuModeBadge");
  const scanSummaryText = document.getElementById("scanSummaryText");
  const runScanBtn = document.getElementById("runScanBtn");
  const forceScanBtn = document.getElementById("forceScanBtn");
  const toggleDaemonBtn = document.getElementById("toggleDaemonBtn");
  const alertsFeed = document.getElementById("alertsFeed");
  const feishuPreviewBox = document.getElementById("feishuPreviewBox");
  const ontologyView = document.getElementById("ontologyView");
  let daemonRunning = false;

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function authHeaders() {
    const headers = { "Content-Type": "application/json" };
    if (sessionToken) {
      headers["Authorization"] = `Bearer ${sessionToken}`;
    } else {
      headers["X-Tenant-Principal"] = principalSelect.value || "hq_analyst";
    }
    return headers;
  }

  async function acquireSession(principalId) {
    try {
      const res = await fetch("/api/v1/auth/demo-switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ principal: principalId || "hq_analyst" }),
      });
      if (res.ok) {
        const data = await res.json();
        sessionToken = data.token || null;
        currentRole = data.role || "analyst";
        toggleDaemonBtn.disabled = currentRole !== "admin";
      }
    } catch (_err) {
      sessionToken = null;
    }
  }

  async function refreshSkills() {
    const res = await fetch("/api/v1/skills", { headers: authHeaders() });
    const data = await res.json();
    const skills = data.skills || [];
    if (!skills.length) {
      skillList.textContent = "暂无已保存技能（完成一次问数或归因后可点击上方固化）";
      return;
    }
    skillList.innerHTML = skills
      .map(
        (s) =>
          `<div class="skill-item"><div><strong>${esc(s.name)}</strong> <span style="color:#38bdf8">[${esc(s.kind)}]</span></div><button type="button" class="btn-secondary" data-skill-id="${esc(s.id)}">▶ 零模型重跑</button></div>`
      )
      .join("");
    skillList.querySelectorAll("button[data-skill-id]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sid = btn.getAttribute("data-skill-id");
        appendTrace("SKILL_REPLAY", `Running ${sid} (0 LLM calls, live RLS=${principalSelect.value})`);
        const r = await fetch(`/api/v1/skills/${encodeURIComponent(sid)}/run`, {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({}),
        });
        const out = await r.json();
        if (!r.ok) {
          appendMessage("agent", `<span style="color:#f87171">${esc(out.detail || r.status)}</span>`);
          return;
        }
        const resObj = out.result || {};
        if (out.kind === "investigation_sop") {
          appendMessage(
            "agent",
            `<strong>Skill《${esc(out.skill_name)}》重放完成</strong>（0 次模型调用，缓存命中 ${esc(out.cache_hits)} 次）`
          );
          artifactView.innerHTML = `<pre class="sql-box">${esc(JSON.stringify(resObj.report.overview, null, 2))}</pre>`;
        } else {
          appendMessage(
            "agent",
            `<strong>Skill《${esc(out.skill_name)}》重放完成</strong> · ${esc(resObj.row_count)} 行（0 次模型调用，缓存命中 ${esc(out.cache_hits)} 次）`
          );
          renderChart(resObj.columns, resObj.preview);
          artifactView.innerHTML =
            renderTable(resObj.columns, resObj.preview) +
            (resObj.sql ? `<pre class="sql-box">${esc(resObj.sql)}</pre>` : "");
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
      headers: authHeaders(),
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
      chartBox.replaceChildren();
      chartBox.style.height = "220px";
      chartInstance = window.echarts.init(chartBox);
      chartInstance.setOption({
        backgroundColor: "transparent",
        tooltip: { trigger: "axis" },
        grid: { left: 55, right: 16, top: 20, bottom: 32 },
        xAxis: { type: "category", data: labels, axisLabel: { color: "#94a3b8", fontSize: 10 } },
        yAxis: { type: "value", axisLabel: { color: "#94a3b8", fontSize: 10 }, splitLine: { lineStyle: { color: "#334155" } } },
        series: [{ name: String(columns[1]), type: isTime ? "line" : "bar", smooth: isTime, data: values, itemStyle: { color: "#38bdf8" } }],
      });
    } else {
      const maxVal = Math.max(...values.map(Math.abs), 1);
      const bars = labels
        .map((lbl, i) => {
          const pct = Math.round((Math.abs(values[i]) / maxVal) * 100);
          return `<div style="display:flex;align-items:center;gap:8px;margin:3px 0"><span style="width:72px;overflow:hidden;text-overflow:ellipsis">${esc(lbl)}</span><div style="flex:1;background:#0b1120;height:12px;border-radius:3px"><div style="width:${pct}%;background:#38bdf8;height:100%;border-radius:3px"></div></div><span style="width:70px;text-align:right">${esc(values[i])}</span></div>`;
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
      headers: authHeaders(),
      body: JSON.stringify({ question: lastQuestion || "manual", corrected_sql: fbSql.value, note: fbNote.value }),
    });
    const res = await resp.json();
    if (resp.ok) {
      const st = res.feedback?.status === "approved" ? "已入库回流 Hybrid RAG" : "已提交待管理员审核（防跨租户投毒）";
      fbStatus.textContent = `${st}（当前全局生效样本 ${res.few_shot_corpus_size} 条）`;
      fbNote.value = "";
    } else {
      fbStatus.textContent = `提交失败: ${res.detail || resp.status}`;
    }
  });

  async function initCatalog() {
    const res = await fetch("/api/v1/catalog");
    const data = await res.json();
    principalSelect.replaceChildren();
    for (const p of data.principals || []) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.display_name;
      principalSelect.appendChild(opt);
    }
    await acquireSession(principalSelect.value);
  }

  function appendMessage(role, safeHtml) {
    const empty = timeline.querySelector(".empty-hint");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = `msg msg-${role}`;
    div.innerHTML = safeHtml;
    timeline.appendChild(div);
    timeline.scrollTop = timeline.scrollHeight;
  }

  function appendUserText(text) {
    const empty = timeline.querySelector(".empty-hint");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = "msg msg-user";
    div.textContent = text;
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
    const head = `<tr>${columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>`;
    const body = (rows || [])
      .slice(0, 15)
      .map((r) => `<tr>${r.map((v) => `<td>${esc(v ?? "NULL")}</td>`).join("")}</tr>`)
      .join("");
    return `<table class="data-grid"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderSupportingEvidence(sup) {
    if (!sup || !Array.isArray(sup.omitted_columns) || !sup.omitted_columns.length) return "";
    const cols = sup.omitted_columns.map((c) => esc(c)).join("、");
    const note = sup.note ? `<p style="font-size:12px;color:#94a3b8;margin:6px 0">${esc(sup.note)}</p>` : "";
    const tbl = renderTable(sup.preview_columns || [], sup.preview || []);
    const src = sup.source_artifact ? `<div style="font-size:11px;color:#64748b;margin-top:4px">完整分析产物：<code>${esc(sup.source_artifact)}</code></div>` : "";
    return `<details class="supporting-evidence" style="margin-top:10px"><summary style="cursor:pointer;font-size:13px">查看分母与支撑列（${cols}）</summary>${note}${tbl}${src}</details>`;
  }

  function renderCitations(citations) {
    if (!citations || !citations.length) {
      citationView.textContent = "暂无引用";
      return;
    }
    citationView.innerHTML = citations
      .map(
        (c) =>
          `<div style="margin-bottom:6px"><strong>${esc(c.chunk_id)}</strong> (${esc(c.heading)}) · sha256: <code>${esc((c.doc_sha256 || "").slice(0, 12))}</code></div>`
      )
      .join("");
  }

  document.getElementById("newSessionBtn").addEventListener("click", () => {
    sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
    pendingClarificationId = null;
    timeline.replaceChildren();
    traceList.replaceChildren();
    artifactView.textContent = "已切换新会话";
    citationView.textContent = "暂无引用";
  });

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = messageInput.value.trim();
    if (!message) return;
    lastQuestion = message;
    messageInput.value = "";
    traceList.replaceChildren();
    appendUserText(message);

    const payload = {
      session_id: sessionId,
      message,
      mode: modeSelect.value,
      clarification_id: pendingClarificationId,
    };
    pendingClarificationId = null;

    const resp = await fetch("/api/v1/chat/stream", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify(payload),
    });

    if (!resp.ok || !resp.body) {
      const errJson = await resp.json().catch(() => ({}));
      appendMessage("agent", `<span style="color:#f87171">${esc(errJson.detail || resp.status)}</span>`);
      return;
    }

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
        } else if (evName === "context_compacted") {
          appendTrace("COMPACT", `Step ${d.step}: folded ${d.folded_messages} messages`);
        } else if (evName === "hypothesis_update") {
          appendTrace("HYPOTHESIS", `${d.id} (${d.kind}) -> ${d.status}`);
        } else if (evName === "awaiting_user") {
          pendingClarificationId = d.id;
          appendMessage("agent", `<strong>需确认口径 [${esc(d.term)}]：</strong> ${esc(d.question)}`);
        } else if (evName === "completed") {
          renderCitations(d.rag_citations || []);
          if (d.kind === "investigation_report") {
            const ov = d.report.overview || {};
            appendMessage(
              "agent",
              `<strong>异动调查完成</strong> · 数据库查询 ${esc(d.report.database_executions)} 次 · 拆解维度 ${esc((d.report.dimension_breakdowns || []).length)} 个 · 假设检验 ${esc((d.report.hypotheses || []).length)} 项`
            );
            artifactView.innerHTML = `<pre class="sql-box">${esc(JSON.stringify(ov, null, 2))}</pre>`;
            skillSaveRow.style.display = "flex";
            skillSaveStatus.textContent = "";
          } else {
            appendMessage("agent", `<strong>查询完成</strong> · 共 ${esc(d.row_count)} 行（缓存命中 ${esc(d.cache_hits || 0)} 次）`);
            renderChart(d.columns, d.preview);
            artifactView.innerHTML =
              renderTable(d.columns, d.preview) +
              renderSupportingEvidence(d.supporting_evidence) +
              (d.sql ? `<pre class="sql-box">${esc(d.sql)}</pre>` : "");
            skillSaveRow.style.display = "flex";
            skillSaveStatus.textContent = "";
            feedbackBox.style.display = "block";
            fbSql.value = d.sql || "";
            fbStatus.textContent = "";
          }
        } else if (evName === "error") {
          appendMessage("agent", `<span style="color:#f87171">${esc(d.error)}</span>`);
        }
      }
    }
  });

  function switchTab(name) {
    const isPro = name === "proactive";
    proactiveView.style.display = isPro ? "grid" : "none";
    chatView.style.display = isPro ? "none" : "grid";
    tabProactive.classList.toggle("active", isPro);
    tabChat.classList.toggle("active", !isPro);
  }
  tabProactive.addEventListener("click", () => switchTab("proactive"));
  tabChat.addEventListener("click", () => switchTab("chat"));

  async function refreshOntology() {
    const res = await fetch("/api/v1/ontology", { headers: authHeaders() });
    const ont = await res.json();
    const entities = (ont.entities || []).map((e) => `<span class="ont-chip">${esc(e.name)} (${esc(e.id)})</span>`).join("");
    const metrics = Object.entries(ont.metric_tree || {})
      .map(([k, v]) => `<div>• <strong>${esc(k)}</strong>: ${esc(v.formula || v.name)} → 下钻 <code>${esc((v.drilldown_order || []).join(" → "))}</code></div>`)
      .join("");
    const events = (ont.events || [])
      .map((ev) => `<div>• <strong>${esc(ev.name)}</strong> (${esc(ev.start)}~${esc(ev.end)}) [${ev.suppress_alert ? "降噪" : "标注"} · ${esc(ev.source)}]</div>`)
      .join("");
    const monitors = (ont.monitors || [])
      .map((m) => `<div>• <strong>${esc(m.name)}</strong> (${esc(m.metric)} · ${esc(m.principal)})</div>`)
      .join("");
    ontologyView.innerHTML = `
      <div class="ont-section"><h5>1. 实体与路由 (${(ont.entities || []).length})</h5><div>${entities}</div></div>
      <div class="ont-section"><h5>2. 指标因果拆解树</h5>${metrics}</div>
      <div class="ont-section"><h5>3. 业务事件日历 · 抗告警疲劳 (${(ont.events || []).length})</h5>${events || "无"}</div>
      <div class="ont-section" style="border:none"><h5>4. 常驻监控策略 (${(ont.monitors || []).length})</h5>${monitors}</div>
    `;
  }

  async function showFeishuCard(alertId) {
    feishuPreviewBox.textContent = "加载飞书卡片中...";
    const res = await fetch(`/api/v1/proactive/outbox?alert_id=${encodeURIComponent(alertId)}`, { headers: authHeaders() });
    const data = await res.json();
    const feishuRec = (data.receipts || []).find((r) => r.channel === "feishu") || (data.receipts || [])[0];
    if (!feishuRec) {
      feishuPreviewBox.textContent = "该告警（如已降噪静默项）未发送飞书卡片，可点击告警上的“重新推送飞书”生成预览。";
      return;
    }
    feishuPreviewBox.innerHTML = `
      <div style="margin-bottom:6px"><strong>渠道</strong>: ${esc(feishuRec.channel)} · <strong>模式</strong>: ${esc(feishuRec.mode)} · <strong>状态</strong>: ${esc(feishuRec.status)} · <strong>目标</strong>: ${esc(feishuRec.target)}</div>
      <pre class="sql-box">${esc(JSON.stringify(feishuRec.payload, null, 2))}</pre>
    `;
  }

  async function actOnAlert(alertId, action) {
    const payload = { action };
    if (action === "false_positive") {
      const evName = window.prompt("输入已知业务事件名称（将自动写入业务本体，后续同类波动自动降噪）：", "人工确认已知经营波动");
      if (evName === null) return;
      payload.register_event_name = evName;
      payload.suppress_future = true;
    }
    const res = await fetch(`/api/v1/proactive/alerts/${encodeURIComponent(alertId)}/action`, {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify(payload),
    });
    const out = await res.json();
    if (!res.ok) {
      alert(`操作失败: ${out.detail || res.status}`);
      return;
    }
    if (action === "repush_feishu") {
      await showFeishuCard(alertId);
    }
    await refreshProactive();
    await refreshOntology();
  }

  function renderAlertCard(a) {
    const rca = a.rca || {};
    const tf = rca.two_factor;
    const drivers = rca.top_drivers || [];
    const second = rca.second_order_drivers || [];
    const audit = a.audit || {};
    let rcaHtml = "";
    if (tf || drivers.length) {
      const tfLine = tf
        ? `<div><strong>两因素分解</strong>：订单量贡献 <code>${esc(tf.orders_effect)}</code> · 单均贡献 <code>${esc(tf.per_order_effect)}</code></div>`
        : "";
      const dLines = drivers
        .slice(0, 3)
        .map((d) => `<div>• <code>${esc(d.dimension)}=${esc(d.key)}</code>：变动 <strong>${esc(d.delta)}</strong>（占比 ${esc(d.contribution_pct)}）</div>`)
        .join("");
      const sLine = second.length
        ? `<div style="color:#38bdf8">↳ 二阶正交下钻：<code>${esc(second[0].parent_filter)} → ${esc(second[0].dimension)}=${esc(second[0].key)}</code>（${esc(second[0].delta)}）</div>`
        : "";
      rcaHtml = `<div class="alert-rca">${tfLine}${dLines}${sLine}</div>`;
    }
    const supHtml = (a.suppressed_by || []).length
      ? `<div class="muted-text">🛡️ 已命中业务本体事件：${a.suppressed_by.map((e) => esc(e.name)).join("、")}（静默归档，不刷屏飞书）</div>`
      : "";
    const sevClass = ["P1", "P2", "P3", "INFO"].includes(a.severity) ? a.severity : "INFO";
    return `
      <div class="alert-card sev-${sevClass}">
        <div class="alert-head">
          <strong>${esc(a.title)}</strong>
          <div class="alert-badges">
            <span class="status-pill status-info">${esc(a.severity)}</span>
            <span class="status-pill status-idle">${esc(a.alert_type)}</span>
            <span class="status-pill ${a.status === "open" ? "status-ok" : "status-idle"}">${esc(a.status)}</span>
          </div>
        </div>
        <div class="alert-meta">${esc(a.summary)}</div>
        ${supHtml}
        ${rcaHtml}
        <div class="muted-text">审计：AST 护栏 ${esc(audit.ast_guardrail || "PASSED")} · RLS <code>${esc(a.principal)}</code> · LLM 调用 ${esc(audit.llm_calls ?? 0)} 次 · ID <code>${esc(a.id)}</code></div>
        <div class="alert-actions">
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="feishu">📨 飞书卡片</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="acknowledge">✓ 确认跟进</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="resolve">✅ 结案</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="false_positive">🛡️ 标为已知事件(回流本体)</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="repush_feishu">↗ 重推飞书</button>
        </div>
      </div>
    `;
  }

  async function refreshProactive() {
    const [stRes, alRes] = await Promise.all([
      fetch("/api/v1/proactive/status", { headers: authHeaders() }),
      fetch("/api/v1/proactive/alerts", { headers: authHeaders() }),
    ]);
    const st = await stRes.json();
    const al = await alRes.json();
    daemonRunning = !!st.daemon_running;
    daemonStatusBadge.textContent = daemonRunning ? `守护进程：运行中 (${st.interval_seconds}s)` : "守护进程：未启动";
    daemonStatusBadge.className = `status-pill ${daemonRunning ? "status-ok" : "status-idle"}`;
    toggleDaemonBtn.textContent = daemonRunning ? "⏹ 停止守护" : "▶ 启动常驻守护";
    feishuModeBadge.textContent = st.feishu_configured ? "飞书接口：Live Webhook" : "飞书接口：Dry-Run 卡片预览";
    openAlertBadge.textContent = String((st.alert_counts || {}).open || 0);

    const alerts = al.alerts || [];
    if (!alerts.length) {
      alertsFeed.innerHTML = `<div class="empty-hint"><h3>当前权限（${esc(al.principal)}）暂无告警记录</h3><p>点击上方 <strong>🔍 立即巡检</strong>，主动看护引擎将按四层业务本体扫描监控规则并生成自动归因报告与飞书卡片。</p></div>`;
      return;
    }
    alertsFeed.innerHTML = alerts.map(renderAlertCard).join("");
    alertsFeed.querySelectorAll("button[data-alert-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-alert-id");
        const act = btn.getAttribute("data-act");
        if (act === "feishu") showFeishuCard(id);
        else actOnAlert(id, act);
      });
    });
  }

  async function triggerScan(force) {
    scanSummaryText.textContent = "正在执行零幻觉主动巡检与本体归因...";
    const res = await fetch("/api/v1/proactive/scan", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ force }),
    });
    const out = await res.json();
    scanSummaryText.textContent = `巡检完成：扫描 ${out.monitors_scanned} 条规则 · 新触发 ${out.triggered_open} · 本体降噪 ${out.suppressed_by_ontology} · 去重跳过 ${out.dedup_skipped}`;
    await refreshProactive();
  }

  runScanBtn.addEventListener("click", () => triggerScan(false));
  forceScanBtn.addEventListener("click", () => triggerScan(true));
  toggleDaemonBtn.addEventListener("click", async () => {
    const res = await fetch("/api/v1/proactive/daemon", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ action: daemonRunning ? "stop" : "start" }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      alert(`无权控制常驻守护进程: ${err.detail || res.status}`);
      return;
    }
    await refreshProactive();
  });

  principalSelect.addEventListener("change", async () => {
    await acquireSession(principalSelect.value);
    await refreshProactive();
  });

  initCatalog().then(() => {
    refreshSkills();
    refreshOntology();
    refreshProactive();
  });
})();
