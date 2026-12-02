(() => {
  let sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
  let pendingClarificationId = null;
  let lastQuestion = "";
  let chartInstance = null;
  let sessionToken = null;
  let currentRole = "admin";
  let activeChatGoal = null;

  let feishuRawMode = false;
  let currentFeishuPayload = null;
  let currentFeishuAlertId = null;
  let currentFeishuThreadId = null;

  let currentBriefingId = null;
  let currentShareScope = "executive";
  let alertsCache = [];

  const principalSelect = document.getElementById("principalSelect");
  const modeSelect = document.getElementById("modeSelect");
  const guardrailModeSelect = document.getElementById("guardrailModeSelect");
  const timeline = document.getElementById("timeline");
  const traceList = document.getElementById("traceList");
  const checkpointBadge = document.getElementById("checkpointBadge");
  const cancelRunBtn = document.getElementById("cancelRunBtn");
  const resumeRunBtn = document.getElementById("resumeRunBtn");
  const refreshTraceBtn = document.getElementById("refreshTraceBtn");
  const traceWaterfall = document.getElementById("traceWaterfall");
  const mcpSqlInput = document.getElementById("mcpSqlInput");
  const mcpValidateBtn = document.getElementById("mcpValidateBtn");
  const mcpValidateResult = document.getElementById("mcpValidateResult");
  let activeStreamController = null;
  let latestCheckpointRunId = null;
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
  const chatContextBanner = document.getElementById("chatContextBanner");

  const tabProactive = document.getElementById("tabProactive");
  const tabBriefing = document.getElementById("tabBriefing");
  const tabChat = document.getElementById("tabChat");
  const proactiveView = document.getElementById("proactiveView");
  const briefingView = document.getElementById("briefingView");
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
  const feishuToastBanner = document.getElementById("feishuToastBanner");
  const toggleFeishuRawBtn = document.getElementById("toggleFeishuRawBtn");
  const feishuThreadPanel = document.getElementById("feishuThreadPanel");
  const feishuThreadMessages = document.getElementById("feishuThreadMessages");
  const feishuThreadForm = document.getElementById("feishuThreadForm");
  const feishuThreadInput = document.getElementById("feishuThreadInput");
  const ontologyView = document.getElementById("ontologyView");

  const briefingWindowSelect = document.getElementById("briefingWindowSelect");
  const scopeExecBtn = document.getElementById("scopeExecBtn");
  const scopeTraceBtn = document.getElementById("scopeTraceBtn");
  const genBriefingBtn = document.getElementById("genBriefingBtn");
  const subBriefingBtn = document.getElementById("subBriefingBtn");
  const briefingCanvas = document.getElementById("briefingCanvas");
  const briefingHistoryList = document.getElementById("briefingHistoryList");
  const subscriptionList = document.getElementById("subscriptionList");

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

  function switchTab(name) {
    proactiveView.style.display = name === "proactive" ? "grid" : "none";
    briefingView.style.display = name === "briefing" ? "grid" : "none";
    chatView.style.display = name === "chat" ? "grid" : "none";
    tabProactive.classList.toggle("active", name === "proactive");
    tabBriefing.classList.toggle("active", name === "briefing");
    tabChat.classList.toggle("active", name === "chat");
  }
  tabProactive.addEventListener("click", () => switchTab("proactive"));
  tabBriefing.addEventListener("click", () => {
    switchTab("briefing");
    refreshBriefingsList();
    refreshSubscriptions();
  });
  tabChat.addEventListener("click", () => switchTab("chat"));

  // ── Skills & Interactive Chat ──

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
      if (chartInstance) {
        chartInstance.dispose();
      }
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
    if (guardrailModeSelect && data.default_guardrail_mode) {
      guardrailModeSelect.value = data.default_guardrail_mode;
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

  function clearChatContextBanner() {
    activeChatGoal = null;
    chatContextBanner.style.display = "none";
    chatContextBanner.replaceChildren();
  }

  document.getElementById("newSessionBtn").addEventListener("click", () => {
    if (activeStreamController) {
      activeStreamController.abort();
      activeStreamController = null;
    }
    sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
    pendingClarificationId = null;
    latestCheckpointRunId = null;
    clearChatContextBanner();
    timeline.replaceChildren();
    traceList.replaceChildren();
    artifactView.textContent = "已切换新会话";
    citationView.textContent = "暂无引用";
    if (checkpointBadge) {
      checkpointBadge.textContent = "WAL: 0";
      checkpointBadge.className = "status-pill status-idle";
    }
    if (resumeRunBtn) resumeRunBtn.disabled = true;
    if (traceWaterfall) traceWaterfall.textContent = "完成一次推理或断点续传后自动渲染 OTel Span 耗时瀑布流";
  });

  async function refreshCheckpointsAndTraces() {
    try {
      const [cpRes, trRes] = await Promise.all([
        fetch(`/api/v1/sessions/${encodeURIComponent(sessionId)}/checkpoints`, { headers: authHeaders() }),
        fetch(`/api/v1/sessions/${encodeURIComponent(sessionId)}/traces`, { headers: authHeaders() }),
      ]);
      if (cpRes.ok) {
        const cpData = await cpRes.json();
        const cps = cpData.checkpoints || [];
        if (checkpointBadge) {
          if (cps.length) {
            const latest = cps[0];
            latestCheckpointRunId = latest.run_id || null;
            checkpointBadge.textContent = `WAL: ${cps.length} (step ${latest.step ?? 0} · ${latest.status || "saved"})`;
            checkpointBadge.className = "status-pill status-ok";
          } else {
            latestCheckpointRunId = null;
            checkpointBadge.textContent = "WAL: 0";
            checkpointBadge.className = "status-pill status-idle";
          }
        }
        if (resumeRunBtn) {
          resumeRunBtn.disabled = cps.length === 0;
        }
      }
      if (trRes.ok && traceWaterfall) {
        const trData = await trRes.json();
        renderTraceWaterfall(trData.spans || []);
      }
    } catch (_err) {
      // Non-fatal UI refresh failure
    }
  }

  function renderTraceWaterfall(spans) {
    if (!traceWaterfall) return;
    if (!spans || !spans.length) {
      traceWaterfall.textContent = "当前会话暂无持久化 OTel Span（发起一次问数、归因或断点续传后刷新可见）";
      return;
    }
    const items = spans.slice(-30).map((s, idx) => {
      const dur = Math.max(0.1, Number(s.duration_ms || 0));
      const endMs = s.created ? Date.parse(s.created) : idx * 10 + dur;
      const startMs = Number.isFinite(endMs) ? endMs - dur : idx * 10;
      return { ...s, dur, startMs, endMs: Number.isFinite(endMs) ? endMs : startMs + dur };
    });
    const minStart = Math.min(...items.map((i) => i.startMs));
    const maxEnd = Math.max(...items.map((i) => i.endMs), minStart + 1);
    const totalSpan = Math.max(1, maxEnd - minStart);

    const header = `<div class="wf-summary"><span>Trace Spans: <strong>${items.length}</strong> · 跨度 <strong>${Math.round(totalSpan)} ms</strong></span><span>Trace ID: <code>${esc((items[items.length - 1].trace_id || "").slice(0, 14))}</code></span></div>`;
    const rows = items
      .map((s) => {
        const leftPct = Math.max(0, Math.min(96, ((s.startMs - minStart) / totalSpan) * 100));
        const widthPct = Math.max(2, Math.min(100 - leftPct, (s.dur / totalSpan) * 100));
        const nm = String(s.name || "span");
        let kind = "";
        if (s.status && s.status !== "ok") kind = "kind-error";
        else if (/llm|model|route/i.test(nm)) kind = "kind-llm";
        else if (/tool|sql|exec/i.test(nm)) kind = "kind-tool";
        const attrs = s.attributes && typeof s.attributes === "object"
          ? Object.entries(s.attributes)
              .filter(([, v]) => v !== null && v !== undefined && v !== "")
              .slice(0, 4)
              .map(([k, v]) => `${esc(k)}=${esc(typeof v === "object" ? JSON.stringify(v) : v)}`)
              .join(" · ")
          : "";
        return `<div class="wf-row"><span class="wf-label" title="${esc(nm)}">${esc(nm)}</span><div class="wf-track"><div class="wf-bar ${kind}" style="left:${leftPct.toFixed(1)}%;width:${widthPct.toFixed(1)}%"></div></div><span class="wf-ms">${s.dur.toFixed(1)}ms</span>${attrs ? `<div class="wf-attrs">${attrs}</div>` : ""}</div>`;
      })
      .join("");
    traceWaterfall.innerHTML = header + rows;
  }

  async function consumeSSEStream(resp) {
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
          appendTrace("ROUTE", `${d.route} (${d.reason || ""})${d.tier ? ` · tier=${d.tier}` : ""}`);
        } else if (evName === "context_retrieved") {
          appendTrace("HYBRID_RAG", `FK-Closed Tables: ${(d.tables_fk_closed || []).join(", ")} | Chunks: ${(d.chunks_fused || []).length}`);
        } else if (evName === "ambiguity_check" && (d.unresolved_terms || []).length) {
          appendTrace("AMBIGUITY_GATE", `Unresolved: ${d.unresolved_terms.join(", ")}`);
        } else if (evName === "ood_refused") {
          appendTrace("OOD_REFUSED", `0-Token Refusal: ${d.reason || "out_of_domain"}`);
          appendMessage("agent", `<strong>🚫 域外拒答（0 Token）：</strong> ${esc(d.message || d.reason || "当前数仓不包含该问题所需数据")}`);
        } else if (evName === "model_fallback") {
          appendTrace("FALLBACK", `${d.from_model || ""} -> ${d.to_model || ""} (${d.reason || ""})`);
        } else if (evName === "checkpoint_resumed") {
          appendTrace("WAL_RESUME", `Resumed run ${d.run_id || ""} from step ${d.step ?? 0}`);
        } else if (evName === "cancelled") {
          appendTrace("CANCELLED", d.reason || "Client cancelled stream");
          appendMessage("agent", `<span style="color:#fbbf24">⏹ 推理已取消，当前进度已落盘至 WAL Checkpoint，可点击右侧「⏯ 断点续传」恢复。</span>`);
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
          clearChatContextBanner();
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
            appendMessage("agent", `<strong>查询完成</strong> · 共 ${esc(d.row_count)} 行（缓存命中 ${esc(d.cache_hits || 0)} 次 · 护栏 ${esc(guardrailModeSelect ? guardrailModeSelect.value : "strict")}）`);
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
  }

  async function runStreamRequest(url, payload) {
    if (activeStreamController) {
      activeStreamController.abort();
    }
    activeStreamController = new AbortController();
    if (cancelRunBtn) cancelRunBtn.style.display = "inline-block";
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify(payload),
        signal: activeStreamController.signal,
      });
      await consumeSSEStream(resp);
    } catch (err) {
      if (err && err.name === "AbortError") {
        appendTrace("SSE_ABORT", "Disconnected upstream stream; checkpoint preserved");
        appendMessage("agent", `<span style="color:#fbbf24">⏹ 已主动断开 SSE 连接，服务端已同步取消上游推理。可点击「⏯ 断点续传」从 WAL 检查点恢复。</span>`);
      } else {
        appendMessage("agent", `<span style="color:#f87171">${esc(err?.message || err)}</span>`);
      }
    } finally {
      activeStreamController = null;
      if (cancelRunBtn) cancelRunBtn.style.display = "none";
      await refreshCheckpointsAndTraces();
    }
  }

  if (cancelRunBtn) {
    cancelRunBtn.addEventListener("click", () => {
      if (activeStreamController) {
        activeStreamController.abort();
      }
    });
  }

  if (resumeRunBtn) {
    resumeRunBtn.addEventListener("click", async () => {
      appendTrace("RESUME_REQ", `POST /api/v1/chat/resume (session=${sessionId})`);
      const payload = {
        session_id: sessionId,
        guardrail_mode: guardrailModeSelect ? guardrailModeSelect.value : "strict",
      };
      if (latestCheckpointRunId) payload.run_id = latestCheckpointRunId;
      await runStreamRequest("/api/v1/chat/resume", payload);
    });
  }

  if (refreshTraceBtn) {
    refreshTraceBtn.addEventListener("click", () => refreshCheckpointsAndTraces());
  }

  const MCP_PRESETS = {
    chasm: "SELECT SUM(oi.price) AS gmv\nFROM orders o\nJOIN order_items oi ON o.order_id = oi.order_id\nJOIN order_payments op ON o.order_id = op.order_id",
    pii: "SELECT customer_id, customer_zip_code_prefix\nFROM customers\nLIMIT 5",
    cte_bypass: "WITH orders AS (SELECT * FROM orders)\nSELECT COUNT(*) FROM orders",
    safe: "SELECT c.customer_state, ROUND(SUM(oi.price), 2) AS item_sales\nFROM orders o\nJOIN order_items oi ON o.order_id = oi.order_id\nJOIN customers c ON o.customer_id = c.customer_id\nWHERE o.order_status NOT IN ('canceled', 'unavailable')\nGROUP BY c.customer_state\nORDER BY item_sales DESC\nLIMIT 5",
  };

  document.querySelectorAll("button[data-mcp-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-mcp-preset");
      if (mcpSqlInput && MCP_PRESETS[key]) {
        mcpSqlInput.value = MCP_PRESETS[key];
      }
    });
  });

  async function runMcpValidate() {
    if (!mcpSqlInput || !mcpValidateResult) return;
    const sql = mcpSqlInput.value.trim();
    if (!sql) return;
    const mode = guardrailModeSelect ? guardrailModeSelect.value : "strict";
    mcpValidateResult.textContent = `正在通过 POST /api/v1/mcp (validate_sql, mode=${mode}) 预检...`;
    try {
      const resp = await fetch("/api/v1/mcp", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: "ui-validate-" + Date.now(),
          method: "tools/call",
          params: {
            name: "validate_sql",
            arguments: { sql, mode },
          },
        }),
      });
      const rpc = await resp.json();
      const rawTxt = rpc?.result?.content?.[0]?.text;
      if (!resp.ok || !rawTxt) {
        mcpValidateResult.innerHTML = `<span class="mcp-badge block">ERROR</span> ${esc(rpc?.error?.message || rpc?.detail || resp.status)}`;
        return;
      }
      const data = JSON.parse(rawTxt);
      const blocking = data.blocking || [];
      const warnings = data.warnings || [];
      let badge = `<span class="mcp-badge pass">PASSED</span>`;
      if (!data.security_passed) {
        badge = `<span class="mcp-badge block">SECURITY BLOCKED (不可降级)</span>`;
      } else if (!data.allowed) {
        badge = `<span class="mcp-badge block">BLOCKED (${blocking.length})</span>`;
      } else if (warnings.length) {
        badge = `<span class="mcp-badge warn">ALLOWED WITH WARNINGS (${warnings.length})</span>`;
      }
      const floorNote = data.mode !== mode ? ` <span style="color:var(--warn)">(服务端底线 ${esc(data.mode)} 防降级)</span>` : "";
      const meta = `<span>mode=<code>${esc(data.mode)}</code>${floorNote} · principal=<code>${esc(data.principal)}</code> · RLS重写=${data.rls_rewritten ? "<strong>是</strong>" : "否"}</span>`;
      const secBlock = data.security_error
        ? `<div class="mcp-diag is-block"><strong>[RLS / RBAC 安全红线拦截]</strong> ${esc(data.security_error)}</div>`
        : "";
      const diagHtml = [
        ...blocking.map((b) => {
          const ln = b.location?.line || b.line;
          const sc = b.location?.scope || b.scope;
          const fix = b.suggested_fix || b.repair_hint;
          return `<div class="mcp-diag is-block"><strong>[BLOCK · ${esc(b.name)}]</strong>${ln ? ` (Line ${esc(ln)}${sc ? ` · ${esc(sc)}` : ""})` : ""}: ${esc(b.message || b.detail || "")}${fix ? `<div class="muted-text">💡 修复建议：${esc(fix)}</div>` : ""}</div>`;
        }),
        ...warnings.map((w) => {
          const ln = w.location?.line || w.line;
          const sc = w.location?.scope || w.scope;
          const fix = w.suggested_fix || w.repair_hint;
          return `<div class="mcp-diag"><strong>[WARN · ${esc(w.name)}]</strong>${ln ? ` (Line ${esc(ln)}${sc ? ` · ${esc(sc)}` : ""})` : ""}: ${esc(w.message || w.detail || "")}${fix ? `<div class="muted-text">💡 修复建议：${esc(fix)}</div>` : ""}</div>`;
        }),
      ].join("");
      const rlsSqlHtml = data.rls_rewritten && data.effective_sql
        ? `<details style="margin-top:6px"><summary style="cursor:pointer;color:var(--accent)">查看 AST 零拷贝 RLS 重写后 SQL</summary><pre class="sql-box">${esc(data.effective_sql)}</pre></details>`
        : "";
      mcpValidateResult.innerHTML = `<div>${badge}${meta}</div>${secBlock}${diagHtml}${rlsSqlHtml}`;
    } catch (err) {
      mcpValidateResult.innerHTML = `<span class="mcp-badge block">ERROR</span> ${esc(err?.message || err)}`;
    }
  }

  if (mcpValidateBtn) {
    mcpValidateBtn.addEventListener("click", runMcpValidate);
  }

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
      guardrail_mode: guardrailModeSelect ? guardrailModeSelect.value : "strict",
      clarification_id: pendingClarificationId,
    };
    if (activeChatGoal) {
      payload.goal = activeChatGoal;
    }
    pendingClarificationId = null;

    await runStreamRequest("/api/v1/chat/stream", payload);
  });

  // ── Ontology & Bidirectional Feishu Sandbox ──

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
      .map((m) => `<div>• <strong>${esc(m.name)}</strong> (<code>${esc(m.metric)}</code> · ${esc(m.window_policy || "static")}${m.subspace_spotlight ? " · 暗雷扫描" : ""})</div>`)
      .join("");
    ontologyView.innerHTML = `
      <div class="ont-section"><h5>1. 实体与路由 (${(ont.entities || []).length})</h5><div>${entities}</div></div>
      <div class="ont-section"><h5>2. 指标因果拆解树</h5>${metrics}</div>
      <div class="ont-section"><h5>3. 业务事件日历 · 抗告警疲劳 (${(ont.events || []).length})</h5>${events || "无"}</div>
      <div class="ont-section" style="border:none"><h5>4. 常驻监控策略 (${(ont.monitors || []).length})</h5>${monitors}</div>
    `;
  }

  function showToast(msg) {
    feishuToastBanner.textContent = `✓ 飞书回调响应：${msg}`;
    feishuToastBanner.style.display = "block";
    setTimeout(() => {
      feishuToastBanner.style.display = "none";
    }, 4500);
  }

  function renderFeishuPayload() {
    if (!currentFeishuPayload) {
      feishuPreviewBox.textContent = "点击左侧告警卡片上的“📨 飞书交互”即可在此体验飞书卡片按钮原地回调与告警线程 @DataAgent 追问";
      return;
    }
    if (feishuRawMode) {
      feishuPreviewBox.innerHTML = `<pre class="sql-box">${esc(JSON.stringify(currentFeishuPayload, null, 2))}</pre>`;
      return;
    }
    const card = currentFeishuPayload.card || currentFeishuPayload;
    const hdr = card.header || {};
    const tpl = hdr.template || "blue";
    const title = (hdr.title && hdr.title.content) || "飞书交互卡片";
    const elems = card.elements || [];

    const bodyParts = [];
    const actionBtns = [];
    for (const el of elems) {
      if (el.tag === "markdown") {
        bodyParts.push(`<div>${esc(el.content)}</div>`);
      } else if (el.tag === "note") {
        const noteTxt = (el.elements || []).map((n) => esc(n.content || "")).join(" ");
        bodyParts.push(`<div class="muted-text" style="border-top:1px solid #334155;padding-top:6px">${noteTxt}</div>`);
      } else if (el.tag === "action") {
        for (const act of el.actions || []) {
          const label = (act.text && act.text.content) || "操作";
          if (act.value) {
            actionBtns.push(
              `<button type="button" class="${act.type === "primary" ? "btn-primary" : "btn-secondary"}" data-fs-val="${esc(JSON.stringify(act.value))}">${esc(label)}</button>`
            );
          } else if (act.url) {
            actionBtns.push(`<a href="${esc(act.url)}" class="btn-secondary" style="text-decoration:none;font-size:11px;padding:5px 10px">${esc(label)} ↗</a>`);
          }
        }
      }
    }
    feishuPreviewBox.innerHTML = `
      <div class="feishu-sim-card">
        <div class="feishu-sim-hdr tpl-${esc(tpl)}">${esc(title)}</div>
        <div class="feishu-sim-body">${bodyParts.join("")}</div>
        ${actionBtns.length ? `<div class="feishu-sim-actions">${actionBtns.join("")}</div>` : ""}
      </div>
    `;

    feishuPreviewBox.querySelectorAll("button[data-fs-val]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const valObj = JSON.parse(btn.getAttribute("data-fs-val"));
        btn.disabled = true;
        btn.textContent = "回调处理中...";
        const res = await fetch("/api/v1/integrations/feishu/card-action", {
          method: "POST",
          headers: authHeaders(),
          body: JSON.stringify({ action: { value: valObj } }),
        });
        const out = await res.json();
        if (!res.ok) {
          alert(`飞书卡片回调失败: ${out.detail || res.status}`);
          btn.disabled = false;
          return;
        }
        if (out.toast && out.toast.content) showToast(out.toast.content);
        if (out.card) {
          currentFeishuPayload = { msg_type: "interactive", card: out.card };
          renderFeishuPayload();
        }
        await refreshProactive();
        await refreshOntology();
      });
    });
  }

  toggleFeishuRawBtn.addEventListener("click", () => {
    feishuRawMode = !feishuRawMode;
    toggleFeishuRawBtn.classList.toggle("active", feishuRawMode);
    toggleFeishuRawBtn.textContent = feishuRawMode ? "💬 切换可视化卡片" : "{ } 切换原始 JSON";
    renderFeishuPayload();
  });

  async function showFeishuCard(alertId) {
    currentFeishuAlertId = alertId;
    currentFeishuThreadId = `thr_${alertId}`;
    feishuThreadMessages.replaceChildren();
    feishuThreadPanel.style.display = "flex";
    feishuPreviewBox.textContent = "加载飞书交互卡片中...";
    const res = await fetch(`/api/v1/proactive/outbox?alert_id=${encodeURIComponent(alertId)}`, { headers: authHeaders() });
    const data = await res.json();
    const feishuRec = (data.receipts || []).find((r) => r.channel === "feishu") || (data.receipts || [])[0];
    if (!feishuRec || !feishuRec.payload || !feishuRec.payload.card) {
      feishuPreviewBox.textContent = "该告警（如已降噪静默项）默认未推送飞书，可点击卡片上的“↗ 重推飞书”生成交互卡片，或直接在下方线程追问。";
      currentFeishuPayload = null;
      return;
    }
    currentFeishuPayload = feishuRec.payload;
    renderFeishuPayload();
  }

  feishuThreadForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = feishuThreadInput.value.trim();
    if (!q) return;
    feishuThreadInput.value = "";
    const userDiv = document.createElement("div");
    userDiv.className = "muted-text";
    userDiv.textContent = `👤 群成员追问：${q}`;
    feishuThreadMessages.appendChild(userDiv);

    const pendingDiv = document.createElement("div");
    pendingDiv.className = "feishu-thread-reply";
    pendingDiv.textContent = "🤖 Data Agent 正在继承告警上下文与租户 RLS 查询数仓...";
    feishuThreadMessages.appendChild(pendingDiv);
    feishuThreadMessages.scrollTop = feishuThreadMessages.scrollHeight;

    const res = await fetch("/api/v1/integrations/feishu/thread-ask", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        question: q,
        thread_id: currentFeishuThreadId,
        alert_id: currentFeishuAlertId,
      }),
    });
    const out = await res.json();
    if (!res.ok) {
      pendingDiv.innerHTML = `<span style="color:#f87171">追问失败: ${esc(out.detail || res.status)}</span>`;
      return;
    }
    currentFeishuThreadId = out.thread_id;
    pendingDiv.innerHTML = `
      <div><strong>🤖 Data Agent</strong> <span class="muted-text">[RLS: ${esc(out.principal)} · ${esc(out.mode)}]</span></div>
      <div style="margin-top:4px">${esc(out.answer_text)}</div>
      ${renderTable(out.columns, out.rows)}
    `;
    feishuThreadMessages.scrollTop = feishuThreadMessages.scrollHeight;
  });

  // ── Proactive Alerts, Deep Research & Jump-to-Chat ──

  function renderDeepResearchBlock(dr) {
    if (!dr) return "";
    const corrChips = (dr.correlated_metrics || [])
      .map((m) => `<span class="dr-chip">${esc(m.name)}: <strong>${esc(m.pct_display)}</strong></span>`)
      .join("");
    const rev = dr.unstructured_signals || {};
    const topics = ((rev.after || {}).top_complaint_topics || [])
      .map((t) => `<span class="dr-chip" style="border-color:#f87171">🗣️ ${esc(t.label)} (${esc(t.share_of_low_score_pct)}%)</span>`)
      .join("");
    const acts = (dr.recommended_actions || [])
      .map((a, idx) => `<div>${idx + 1}. ${esc(a)}</div>`)
      .join("");
    const cites = (dr.playbook_citations || [])
      .map((c) => `<code>${esc(c.chunk_id)}</code> (${esc(c.heading)})`)
      .join(" · ");
    return `
      <div class="deep-research-box">
        <div><strong>🧠 Plan+ReAct 跨指标与非结构化评价融合结论</strong> <span class="muted-text">[${esc(dr.mode)} · ${esc(dr.elapsed_ms)}ms]</span></div>
        <div style="margin-top:4px">${esc(dr.executive_conclusion)}</div>
        ${corrChips || topics ? `<div class="dr-chips">${corrChips}${topics}</div>` : ""}
        ${acts ? `<div style="margin-top:6px"><strong>💡 推荐运营动作：</strong>${acts}</div>` : ""}
        ${cites ? `<div class="muted-text" style="margin-top:4px">📚 规则溯源：${cites}</div>` : ""}
      </div>
    `;
  }

  function renderAlertCard(a) {
    const rca = a.rca || {};
    const snap = a.metrics_snapshot || {};
    const tf = rca.two_factor;
    const drivers = rca.top_drivers || [];
    const second = rca.second_order_drivers || [];
    const audit = a.audit || {};
    const zb = snap.zscore_baseline;
    const winTag = snap.window_policy && snap.window_policy !== "static" ? `<span class="status-pill status-info">${esc(snap.window_policy)}</span>` : "";
    const zTag = zb ? `<span class="status-pill status-idle">Z=${esc(zb.z_score)}σ</span>` : "";

    let rcaHtml = "";
    if (tf || drivers.length) {
      const tfLine = tf
        ? `<div><strong>两因素分解</strong>：订单量贡献 <code>${esc(tf.orders_effect)}</code> · 单均贡献 <code>${esc(tf.per_order_effect)}</code></div>`
        : "";
      const dLines = drivers
        .slice(0, 3)
        .map((d) => `<div>• <code>${esc(d.dimension)}=${esc(d.key)}</code>：变动 <strong>${esc(d.delta)}</strong>（幅度/占比 ${esc(d.contribution_pct)}）</div>`)
        .join("");
      const sLine = second.length
        ? `<div style="color:#38bdf8">↳ 二阶正交下钻：<code>${esc(second[0].parent_filter)} → ${esc(second[0].dimension)}=${esc(second[0].key)}</code>（${esc(second[0].delta)}）</div>`
        : "";
      rcaHtml = `<div class="alert-rca">${tfLine}${dLines}${sLine}</div>`;
    }
    const supHtml = (a.suppressed_by || []).length
      ? `<div class="muted-text">🛡️ 已命中业务本体事件：${a.suppressed_by.map((e) => esc(e.name)).join("、")}（静默归档，不刷屏飞书）</div>`
      : "";
    const sevClass = a.alert_type === "masked_subspace_anomaly" ? "SUBSPACE" : (["P1", "P2", "P3", "INFO"].includes(a.severity) ? a.severity : "INFO");
    return `
      <div id="card-${esc(a.id)}" class="alert-card sev-${sevClass}">
        <div class="alert-head">
          <strong>${esc(a.title)}</strong>
          <div class="alert-badges">
            ${winTag}
            ${zTag}
            <span class="status-pill status-info">${esc(a.severity)}</span>
            <span class="status-pill status-idle">${esc(a.alert_type)}</span>
            <span class="status-pill ${a.status === "open" ? "status-ok" : "status-idle"}">${esc(a.status)}</span>
          </div>
        </div>
        <div class="alert-meta">${esc(a.summary)}</div>
        ${supHtml}
        ${rcaHtml}
        ${renderDeepResearchBlock(a.deep_research)}
        <div class="muted-text">审计：AST 护栏 ${esc(audit.ast_guardrail || "PASSED")} · RLS <code>${esc(a.principal)}</code> · ID <code>${esc(a.id)}</code></div>
        <div class="alert-actions">
          <button type="button" class="btn-primary" data-alert-id="${esc(a.id)}" data-act="deep_research">🔬 AI 深度研究</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="jump_chat">💬 转入对话追问</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="feishu">📨 飞书交互</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="acknowledge">✓ 确认跟进</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="resolve">✅ 结案</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="false_positive">🛡️ 标为已知事件</button>
          <button type="button" class="btn-secondary" data-alert-id="${esc(a.id)}" data-act="repush_feishu">↗ 重推飞书</button>
        </div>
      </div>
    `;
  }

  function jumpAlertToChat(alertId) {
    const target = alertsCache.find((x) => x.id === alertId);
    if (!target) return;
    sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
    activeChatGoal = {
      metric: target.metric,
      before: target.before,
      after: target.after,
      mode: "investigate",
    };
    modeSelect.value = "investigate";
    switchTab("chat");
    chatContextBanner.style.display = "flex";
    chatContextBanner.innerHTML = `<span>🔗 已挂载告警深潜上下文：<strong>${esc(target.title)}</strong>（${esc(target.before.start)}~${esc(target.after.end)}）</span>`;
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn-tiny";
    cancelBtn.textContent = "解除绑定";
    cancelBtn.addEventListener("click", clearChatContextBanner);
    chatContextBanner.appendChild(cancelBtn);
    messageInput.value = `请针对告警「${target.monitor_name}」（${target.before.start}~${target.after.end}）进一步拆解二阶根因与业务影响。`;
    messageInput.focus();
  }

  async function actOnAlert(alertId, action, triggerBtn) {
    if (action === "deep_research") {
      if (triggerBtn) {
        triggerBtn.disabled = true;
        triggerBtn.textContent = "🔬 深度研究中...";
      }
      const res = await fetch(`/api/v1/proactive/alerts/${encodeURIComponent(alertId)}/deep-research`, {
        method: "POST",
        headers: authHeaders(),
      });
      const out = await res.json();
      if (!res.ok) {
        alert(`深度研究执行失败: ${out.detail || res.status}`);
      }
      await refreshProactive();
      if (currentFeishuAlertId === alertId) {
        await actOnAlert(alertId, "repush_feishu");
      }
      return;
    }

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
    feishuModeBadge.textContent = st.feishu_configured ? "飞书接口：Live Webhook" : "飞书接口：内置双向沙箱";
    openAlertBadge.textContent = String((st.alert_counts || {}).open || 0);

    const alerts = al.alerts || [];
    alertsCache = alerts;
    if (!alerts.length) {
      alertsFeed.innerHTML = `<div class="empty-hint"><h3>当前权限（${esc(al.principal)}）暂无告警记录</h3><p>点击上方 <strong>🔍 立即巡检</strong>，主动看护引擎将按四层业务本体与动态水位线扫描监控规则（含局部暗雷扫描）。</p></div>`;
      return;
    }
    alertsFeed.innerHTML = alerts.map(renderAlertCard).join("");
    alertsFeed.querySelectorAll("button[data-alert-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-alert-id");
        const act = btn.getAttribute("data-act");
        if (act === "feishu") showFeishuCard(id);
        else if (act === "jump_chat") jumpAlertToChat(id);
        else actOnAlert(id, act, btn);
      });
    });
  }

  async function triggerScan(force) {
    scanSummaryText.textContent = "正在执行动态水位异动看护与子空间暗雷扫描...";
    const res = await fetch("/api/v1/proactive/scan", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ force }),
    });
    const out = await res.json();
    scanSummaryText.textContent = `巡检完成：扫描 ${out.monitors_scanned} 条规则 · 触发告警 ${out.triggered_open} · 本体降噪 ${out.suppressed_by_ontology} · 去重跳过 ${out.dedup_skipped}`;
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

  // ── Phase 2: Executive Business Briefings & Dual Share Scope ──

  function renderBriefingReport(rep) {
    const kpis = (rep.kpi_scorecard || [])
      .map(
        (k) => `
        <div class="kpi-tile">
          <div class="kpi-label">${esc(k.label)}</div>
          <div class="kpi-val">${esc(k.after_display)}</div>
          <div class="kpi-delta ${esc(k.health)}">环比 ${esc(k.delta_pct_display)} <span class="muted-text">(前值 ${esc(k.before_display)})</span></div>
        </div>`
      )
      .join("");

    const growths = (rep.growth_highlights || [])
      .map((g) => `<div>• <code>${esc(g.dimension)}=${esc(g.key)}</code>：<strong style="color:#34d399">${esc(g.delta_display)}</strong> (${esc(g.pct_display)})</div>`)
      .join("") || "<div class='muted-text'>本期无显著正向拉升项</div>";

    const risks = (rep.risk_drags || [])
      .map((r) => `<div>• <code>${esc(r.dimension)}=${esc(r.key)}</code>：<strong style="color:#f87171">${esc(r.delta_display)}</strong> (${esc(r.pct_display)})</div>`)
      .join("") || "<div class='muted-text'>本期无显著负向拖累项</div>";

    const voice = rep.customer_voice_unstructured || {};
    const voiceAfter = voice.after || {};
    const voiceTopics = (voiceAfter.top_complaint_topics || [])
      .map((t) => `<span class="dr-chip" style="border-color:#fbbf24">🗣️ ${esc(t.label)}: ${esc(t.mentions)} 单 (${esc(t.share_of_low_score_pct)}%)</span>`)
      .join("");

    const actions = (rep.recommended_actions || [])
      .map((a, i) => `<div style="margin:4px 0">${i + 1}. ${esc(a)}</div>`)
      .join("");

    let traceBlock = "";
    if (rep.active_share_scope === "full_trace") {
      const steps = (rep.execution_trace || []).map((s) => `<div>${esc(s)}</div>`).join("");
      const sqlItems = (rep.sql_audit_trail || [])
        .slice(0, 6)
        .map((s) => `<div style="margin-top:6px"><strong>[${esc(s.metric)}] AST RLS 生效 SQL：</strong><pre class="sql-box">${esc(s.effective_rls_sql)}</pre></div>`)
        .join("");
      const prov = (rep.rag_provenance || [])
        .map((p) => `<code>${esc(p.chunk_id)}</code> (${esc(p.heading)} · sha256:${esc(p.doc_sha256)})`)
        .join(" | ");
      traceBlock = `
        <div class="deep-research-box" style="margin-top:12px">
          <div><strong>🔍 AI 执行计划与 AST RLS SQL 审计凭证（Full Trace 视图专属）</strong></div>
          <div class="muted-text" style="margin-top:4px">${steps}</div>
          ${sqlItems}
          ${prov ? `<div class="muted-text" style="margin-top:8px">📚 知识溯源：${prov}</div>` : ""}
        </div>
      `;
    }

    briefingCanvas.innerHTML = `
      <div class="alert-card">
        <div class="alert-head">
          <strong>${esc(rep.title)}</strong>
          <div class="alert-badges">
            <span class="status-pill status-info">${rep.active_share_scope === "executive" ? "仅结论视图 (Executive)" : "完整审计轨迹 (Full Trace)"}</span>
            <span class="status-pill status-ok">RLS: ${esc(rep.principal)}</span>
          </div>
        </div>
        <div class="alert-rca"><strong>📌 管理层经营综述</strong><div style="margin-top:4px">${esc(rep.executive_summary)}</div></div>
        <div class="kpi-grid">${kpis}</div>
        <div class="dual-cols">
          <div class="alert-rca"><strong>🚀 核心增长引擎</strong><div style="margin-top:6px">${growths}</div></div>
          <div class="alert-rca"><strong>⚠️ 核心风险拖累</strong><div style="margin-top:6px">${risks}</div></div>
        </div>
        <div class="alert-rca">
          <strong>🗣️ 非结构化客户评价语义洞察（隐私脱敏聚合）</strong>
          <div class="muted-text" style="margin-top:4px">本期评价均分 ${esc(voiceAfter.avg_score ?? "—")} · 低分差评率 ${esc(voiceAfter.low_score_rate_pct ?? 0)}%（环比 ${esc(voice.low_score_rate_delta_pp >= 0 ? "+" + voice.low_score_rate_delta_pp : voice.low_score_rate_delta_pp)} pp）</div>
          ${voiceTopics ? `<div class="dr-chips">${voiceTopics}</div>` : ""}
        </div>
        <div class="alert-rca"><strong>🎯 下周期建议运营动作</strong><div style="margin-top:4px">${actions}</div></div>
        ${traceBlock}
        <div class="muted-text">审计哈希：Semantic <code>${esc((rep.audit || {}).semantic_hash)}</code> · Ontology <code>${esc((rep.audit || {}).ontology_hash)}</code> · Report ID <code>${esc(rep.id)}</code></div>
      </div>
    `;
  }

  async function loadBriefingById(reportId) {
    currentBriefingId = reportId;
    const res = await fetch(`/api/v1/proactive/briefings/${encodeURIComponent(reportId)}?scope=${encodeURIComponent(currentShareScope)}`, {
      headers: authHeaders(),
    });
    if (!res.ok) return;
    const data = await res.json();
    renderBriefingReport(data.report);
  }

  async function refreshBriefingsList() {
    const res = await fetch(`/api/v1/proactive/briefings?scope=${encodeURIComponent(currentShareScope)}`, { headers: authHeaders() });
    if (!res.ok) return;
    const data = await res.json();
    const list = data.reports || [];
    if (!list.length) {
      briefingHistoryList.textContent = "暂无已生成报告，点击左侧“✨ 生成智能经营报告”创建";
      return;
    }
    briefingHistoryList.innerHTML = list
      .map(
        (r) =>
          `<div class="skill-item"><div><strong>${esc(r.period_label)}</strong> <span class="muted-text">[${esc(r.principal)}]</span></div><button type="button" class="btn-secondary" data-rpt-id="${esc(r.id)}">查看</button></div>`
      )
      .join("");
    briefingHistoryList.querySelectorAll("button[data-rpt-id]").forEach((btn) => {
      btn.addEventListener("click", () => loadBriefingById(btn.getAttribute("data-rpt-id")));
    });
    if (!currentBriefingId && list[0]) {
      renderBriefingReport(list[0]);
      currentBriefingId = list[0].id;
    }
  }

  async function refreshSubscriptions() {
    const res = await fetch("/api/v1/proactive/subscriptions", { headers: authHeaders() });
    if (!res.ok) return;
    const data = await res.json();
    const subs = data.subscriptions || [];
    if (!subs.length) {
      subscriptionList.textContent = "暂无定时订阅策略";
      return;
    }
    subscriptionList.innerHTML = subs
      .map(
        (s) =>
          `<div class="skill-item"><div><strong>${esc(s.name)}</strong><div class="muted-text">${esc(s.cron_label)} · ${esc(s.window_policy)} · ${esc(s.share_scope)}</div></div><span class="status-pill status-ok">已启用</span></div>`
      )
      .join("");
  }

  function setShareScope(scope) {
    currentShareScope = scope;
    scopeExecBtn.classList.toggle("active", scope === "executive");
    scopeTraceBtn.classList.toggle("active", scope === "full_trace");
    if (currentBriefingId) {
      loadBriefingById(currentBriefingId);
    }
  }
  scopeExecBtn.addEventListener("click", () => setShareScope("executive"));
  scopeTraceBtn.addEventListener("click", () => setShareScope("full_trace"));

  genBriefingBtn.addEventListener("click", async () => {
    genBriefingBtn.disabled = true;
    genBriefingBtn.textContent = "正在合成经营洞察报告...";
    try {
      const res = await fetch("/api/v1/proactive/briefings/generate", {
        method: "POST",
        headers: authHeaders(),
        body: JSON.stringify({
          window_policy: briefingWindowSelect.value,
          share_scope: currentShareScope,
          push_feishu: true,
        }),
      });
      const out = await res.json();
      if (!res.ok) {
        alert(`生成报告失败: ${out.detail || res.status}`);
        return;
      }
      currentBriefingId = out.report.id;
      renderBriefingReport(out.report);
      await refreshBriefingsList();
    } finally {
      genBriefingBtn.disabled = false;
      genBriefingBtn.textContent = "✨ 生成智能经营报告";
    }
  });

  subBriefingBtn.addEventListener("click", async () => {
    const name = window.prompt("输入常驻经营报告订阅名称：", `${principalSelect.value} 周一经营晨报`);
    if (!name) return;
    const res = await fetch("/api/v1/proactive/subscriptions", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({
        name,
        window_policy: briefingWindowSelect.value,
        cron_label: "每周一 09:00 推送飞书",
        share_scope: currentShareScope,
      }),
    });
    if (res.ok) {
      await refreshSubscriptions();
    }
  });

  principalSelect.addEventListener("change", async () => {
    currentBriefingId = null;
    await acquireSession(principalSelect.value);
    await refreshProactive();
    await refreshBriefingsList();
    await refreshSubscriptions();
  });

  async function handleUrlDeepLink() {
    const params = new URLSearchParams(window.location.search);
    const tab = params.get("tab");
    const alertId = params.get("alert_id");
    const reportId = params.get("report_id");
    const scope = params.get("scope");

    if (scope === "executive" || scope === "full_trace") {
      currentShareScope = scope;
      scopeExecBtn.classList.toggle("active", scope === "executive");
      scopeTraceBtn.classList.toggle("active", scope === "full_trace");
    }
    if (tab === "briefing" || reportId) {
      switchTab("briefing");
      await refreshBriefingsList();
      await refreshSubscriptions();
      if (reportId) await loadBriefingById(reportId);
    } else if (tab === "chat") {
      switchTab("chat");
    } else if (alertId) {
      switchTab("proactive");
      const cardEl = document.getElementById(`card-${alertId}`);
      if (cardEl) {
        cardEl.classList.add("highlight-pulse");
        cardEl.scrollIntoView({ behavior: "smooth", block: "center" });
        await showFeishuCard(alertId);
      }
    }
  }

  initCatalog().then(async () => {
    await Promise.all([refreshSkills(), refreshOntology(), refreshProactive()]);
    await handleUrlDeepLink();
  });
})();
