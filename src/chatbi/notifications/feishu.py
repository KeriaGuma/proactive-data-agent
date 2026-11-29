"""Feishu (飞书) Custom Bot Interactive Card builder and HMAC-SHA256 webhook adapter."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time
from typing import Any

import httpx

from chatbi.contracts import uid
from chatbi.notifications.base import DeliveryReceipt
from chatbi.ontology.model import AlertRecord

_HEADER_TEMPLATES = {
    ("business_anomaly", "P1"): "red",
    ("business_anomaly", "P2"): "orange",
    ("business_anomaly", "P3"): "yellow",
    ("masked_subspace_anomaly", "P1"): "purple",
    ("masked_subspace_anomaly", "P2"): "orange",
    ("data_quality", "P1"): "blue",
    ("data_quality", "P2"): "blue",
    ("suppressed_digest", "INFO"): "grey",
}


def compute_feishu_sign(timestamp: str, secret: str) -> str:
    """Official Feishu custom bot webhook HMAC-SHA256 signature."""
    string_to_sign = f"{timestamp}\n{secret}".encode("utf-8")
    digest = hmac.new(string_to_sign, digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def build_feishu_card(
    alert: AlertRecord,
    *,
    workbench_base_url: str = "http://127.0.0.1:8010",
    target_channel: str = "",
) -> dict[str, Any]:
    """Render an authentic Feishu Interactive Card (msg_type='interactive') with RCA & audit trail."""
    template = _HEADER_TEMPLATES.get((alert.alert_type, alert.severity), "blue")
    snap = alert.metrics_snapshot or {}
    rca = alert.rca or {}
    audit = alert.audit or {}

    before_val = snap.get("before_value", "—")
    after_val = snap.get("after_value", "—")
    delta_val = snap.get("delta", "—")
    pct_val = snap.get("pct_change_display", "—")

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": (
                f"**监控规则**：{alert.monitor_name} (`{alert.monitor_id}`)\n"
                f"**数据范围**：`{alert.principal}` · 基期 `{alert.before.start} ~ {alert.before.end}` vs 本期 `{alert.after.start} ~ {alert.after.end}`\n"
                f"**核心变化**：基期 **{before_val}** → 本期 **{after_val}**（差额 **{delta_val}**，变化率 **{pct_val}**）"
            ),
        },
        {"tag": "hr"},
    ]

    # Two-factor decomposition & root-cause summary
    decomp = rca.get("two_factor")
    if decomp:
        elements.append(
            {
                "tag": "markdown",
                "content": (
                    "**📐 两因素对称分解（规模 vs 单均）**\n"
                    f"- 订单量贡献：`{decomp.get('orders_effect', '—')}`（{decomp.get('before_orders', '—')} → {decomp.get('after_orders', '—')} 单）\n"
                    f"- 单均金额贡献：`{decomp.get('per_order_effect', '—')}`（{decomp.get('before_per_order', '—')} → {decomp.get('after_per_order', '—')}）"
                ),
            }
        )

    top_drivers = rca.get("top_drivers") or []
    if top_drivers:
        lines = ["**🔍 自动归因 Top 贡献分组（本体下钻）**"]
        for d in top_drivers[:4]:
            dim = d.get("dimension", "")
            key = d.get("key", "")
            delta = d.get("delta", "")
            share = d.get("contribution_pct", "")
            lines.append(f"- `{dim}={key}`：变动 **{delta}**（贡献占比 {share}）")
        second = rca.get("second_order_drivers") or []
        if second:
            top2 = second[0]
            lines.append(
                f"- ↳ 二阶正交下钻（`{top2.get('parent_filter', '')}` → `{top2.get('dimension', '')}={top2.get('key', '')}`）："
                f"变动 **{top2.get('delta', '')}**"
            )
        elements.append({"tag": "markdown", "content": "\n".join(lines)})

    if alert.deep_research:
        dr = alert.deep_research
        act_lines = "\n".join(f"  {idx+1}. {act}" for idx, act in enumerate((dr.get("recommended_actions") or [])[:3]))
        elements.append(
            {
                "tag": "markdown",
                "content": (
                    f"**🧠 AI 深度研究结论（跨指标 + 非结构化评价融合 · `{dr.get('mode', '')}`）**\n"
                    f"{dr.get('executive_conclusion', '')}\n"
                    + (f"**💡 推荐行动**：\n{act_lines}" if act_lines else "")
                ),
            }
        )

    if alert.suppressed_by:
        ev_names = "、".join(e.get("name", "") for e in alert.suppressed_by)
        elements.append(
            {
                "tag": "markdown",
                "content": f"**🛡️ 业务本体事件降噪**：已命中已知事件（{ev_names}），自动降级为静默简报以防告警疲劳。",
            }
        )

    # Auditability footer, bidirectional Feishu callback buttons & Workbench deep-link
    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "note",
                "elements": [
                    {
                        "tag": "plain_text",
                        "content": (
                            f"审计凭证 | 状态: {alert.status} | AST 护栏: {audit.get('ast_guardrail', 'PASSED')} | "
                            f"语义哈希: {str(audit.get('semantic_hash', ''))[:10]} | "
                            f"路由群组: {target_channel or 'default'} | "
                            f"Alert ID: {alert.id}"
                        ),
                    }
                ],
            },
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "🔬 深度研究归因"},
                        "type": "primary",
                        "value": {"alert_id": alert.id, "action": "deep_research", "principal": alert.principal},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "✓ 确认跟进"},
                        "type": "default",
                        "value": {"alert_id": alert.id, "action": "acknowledge", "principal": alert.principal},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "🛡️ 标为已知事件"},
                        "type": "default",
                        "value": {"alert_id": alert.id, "action": "false_positive", "principal": alert.principal},
                    },
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "打开工作台深潜"},
                        "type": "default",
                        "url": f"{workbench_base_url.rstrip('/')}/?tab=proactive&alert_id={alert.id}",
                    },
                ],
            },
        ]
    )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True, "enable_forward": False},
            "header": {
                "template": template,
                "title": {
                    "tag": "plain_text",
                    "content": f"[{alert.severity}] {alert.title}",
                },
            },
            "elements": elements,
        },
    }


def build_feishu_briefing_card(
    report: dict[str, Any],
    *,
    share_scope: str = "executive",
    workbench_base_url: str = "http://127.0.0.1:8010",
) -> dict[str, Any]:
    """Render an Executive Business Briefing as a Feishu Interactive Card supporting Dual Share Scope."""
    kpis = report.get("kpi_scorecard") or []
    kpi_lines = [f"- **{k['label']}**：`{k['after_display']}`（环比 **{k['delta_pct_display']}**）" for k in kpis[:6]]
    actions = report.get("recommended_actions") or []
    act_lines = [f"{i+1}. {a}" for i, a in enumerate(actions[:3])]

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": (
                f"**报告范围**：`{report.get('principal_display', report.get('principal'))}` · **周期**：`{report.get('period_label')}`\n"
                f"**分享粒度**：`{'仅管理层结论 (Executive)' if share_scope == 'executive' else '含 AI 推理轨迹与 SQL 凭证 (Full Trace)'}`\n\n"
                f"**📌 经营综述**\n{report.get('executive_summary', '')}"
            ),
        },
        {"tag": "hr"},
        {"tag": "markdown", "content": "**📊 核心指标矩阵**\n" + "\n".join(kpi_lines)},
    ]
    if act_lines:
        elements.append({"tag": "markdown", "content": "**🎯 下周期行动建议**\n" + "\n".join(act_lines)})

    if share_scope == "full_trace" and report.get("sql_audit_trail"):
        sql_cnt = len(report["sql_audit_trail"])
        trace_lines = "\n".join(f"- {step}" for step in (report.get("execution_trace") or []))
        elements.append(
            {
                "tag": "markdown",
                "content": f"**🔍 AI 执行计划与 SQL 审计轨迹（共核验 {sql_cnt} 条 AST RLS 查询）**\n{trace_lines}",
            }
        )

    rid = report.get("id", "")
    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "action",
                "actions": [
                    {
                        "tag": "button",
                        "text": {"tag": "plain_text", "content": "在工作台查看完整报告"},
                        "type": "primary",
                        "url": f"{workbench_base_url.rstrip('/')}/?tab=briefing&report_id={rid}&scope={share_scope}",
                    }
                ],
            },
        ]
    )
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True, "enable_forward": False},
            "header": {
                "template": "wathet",
                "title": {"tag": "plain_text", "content": f"📊 {report.get('title', '智能经营洞察报告')}"},
            },
            "elements": elements,
        },
    }


class FeishuNotifier:
    """Sends proactive alerts to Feishu Custom Bot Webhook; defaults to dry-run outbox when URL is unset."""

    channel_name = "feishu"

    def __init__(
        self,
        *,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        workbench_base_url: str = "http://127.0.0.1:8010",
        timeout_seconds: float = 10.0,
    ):
        self.webhook_url = (webhook_url if webhook_url is not None else os.getenv("FEISHU_WEBHOOK_URL", "")).strip()
        self.webhook_secret = (
            webhook_secret if webhook_secret is not None else os.getenv("FEISHU_WEBHOOK_SECRET", "")
        ).strip()
        self.workbench_base_url = workbench_base_url
        self.timeout_seconds = timeout_seconds

    def send(self, alert: AlertRecord, *, target: str = "") -> DeliveryReceipt:
        payload = build_feishu_card(
            alert,
            workbench_base_url=self.workbench_base_url,
            target_channel=target,
        )
        if self.webhook_secret:
            ts = str(int(time.time()))
            payload["timestamp"] = ts
            payload["sign"] = compute_feishu_sign(ts, self.webhook_secret)

        if not self.webhook_url:
            return DeliveryReceipt(
                id=uid("dlv"),
                alert_id=alert.id,
                channel=self.channel_name,
                target=target or "feishu_dry_run",
                mode="dry_run",
                status="dry_run_recorded",
                payload=payload,
                created=time.time(),
            )

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(self.webhook_url, json=payload)
            ok = 200 <= resp.status_code < 300
            err = None
            if ok:
                try:
                    body = resp.json()
                    if isinstance(body, dict) and body.get("code", 0) not in (0, None):
                        ok = False
                        err = f"Feishu API code={body.get('code')}: {body.get('msg', '')}"
                except Exception:
                    pass
            else:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return DeliveryReceipt(
                id=uid("dlv"),
                alert_id=alert.id,
                channel=self.channel_name,
                target=target or self.webhook_url,
                mode="live",
                status="delivered" if ok else "failed",
                http_status=resp.status_code,
                error=err,
                payload=payload,
                created=time.time(),
            )
        except Exception as exc:
            return DeliveryReceipt(
                id=uid("dlv"),
                alert_id=alert.id,
                channel=self.channel_name,
                target=target or self.webhook_url,
                mode="live",
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                payload=payload,
                created=time.time(),
            )
