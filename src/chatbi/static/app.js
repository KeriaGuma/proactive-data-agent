(() => {
  let sessionId = "sess_" + Math.random().toString(36).slice(2, 10);
  let pendingClarificationId = null;

  const principalSelect = document.getElementById("principalSelect");
  const modeSelect = document.getElementById("modeSelect");
  const timeline = document.getElementById("timeline");
  const traceList = document.getElementById("traceList");
  const artifactView = document.getElementById("artifactView");
  const citationView = document.getElementById("citationView");
  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");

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
          } else {
            appendMessage("agent", `<strong>查询完成</strong> · 共 ${d.row_count} 行（缓存命中 ${d.cache_hits || 0} 次）`);
            artifactView.innerHTML =
              renderTable(d.columns, d.preview) + (d.sql ? `<pre class="sql-box">${d.sql}</pre>` : "");
          }
        } else if (evName === "error") {
          appendMessage("agent", `<span style="color:#f87171">${d.error}</span>`);
        }
      }
    }
  });

  initCatalog();
})();
