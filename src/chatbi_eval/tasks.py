"""Frozen benchmark task loader (with SHA-256 seal check) and deterministic Clarification Simulator."""
from __future__ import annotations

import json
from pathlib import Path

from chatbi.engine.storage import sha256
from chatbi.guardrails.semantics import Catalog


def load_tasks(root: Path, split: str = "dev", allow_test: bool = False) -> list[dict]:
    if split == "test" and not allow_test:
        raise ValueError("保留测试集 test.jsonl 仅限代码冻结后显式传入 --final-test 运行")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    path = root / f"{split}.jsonl"
    if sha256(path) != manifest["files"][path.name]["sha256"]:
        raise ValueError(f"冻结评测集哈希校验失败: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def agent_view(task: dict, version: str = "amb") -> dict:
    """Strip gold SQL and ambiguity annotations before passing prompt to subprocess worker."""
    return {"id": task["id"], "question": task[version]}


class Simulator:
    """Conservative slot-matching user simulator; never leaks reference SQL or clear prompts."""

    def __init__(self, task: dict):
        self.points = task.get("ambiguities", [])
        self.covered: set[int] = set()
        self.misses = 0
        self.questions: list[dict] = []
        self.aliases: dict[str, str] = {}
        for entry in Catalog().data["ambiguous_terms"]:
            for name in [entry["term"], *entry.get("also", [])]:
                self.aliases[name] = entry["term"]

    def answer(self, pending: dict) -> str:
        term = pending["term"].strip()
        canonical = self.aliases.get(term, term)
        hits = [(i, p) for i, p in enumerate(self.points) if canonical == self.aliases.get(p["term"], p["term"])]
        question = pending.get("question", "")
        cues = {
            "销售额": ["口径", "金额", "运费", "实付", "销售", "GMV"],
            "最近": ["最近", "时间", "多久", "范围", "天", "月"],
            "订单数": ["订单", "有效", "取消", "多少单"],
            "地区": ["地区", "买家", "卖家", "州", "区域"],
            "变化": ["环比", "同比", "变化", "增长", "比较"],
            "前几": ["多少", "几", "名", "前", "Top"],
            "增长": ["环比", "同比", "变化", "增长", "比较"],
            "集中度": ["集中", "累计", "百分", "比例", "门槛"],
            "超时发货": ["发货", "物流", "最晚", "审核", "时间", "超时"],
            "备货时长": ["备货", "下单", "审核", "交", "时长"],
            "好评": ["评分", "分", "好评"],
            "口碑": ["评分", "分", "口碑"],
            "新客": ["首次", "首单", "历史", "新客"],
            "热销": ["销量", "件数", "金额", "GMV", "热销"],
            "复购": ["复购", "两", "2", "历史", "老客"],
            "配送时长": ["下单", "物流", "发货", "签收", "配送", "时长"],
        }
        topic_ok = bool(question) and any(cue.lower() in question.lower() for cue in cues.get(canonical, [term]))
        matched = len(hits) == 1 and topic_ok
        self.questions.append({"term": term, "question": question, "topic_ok": topic_ok, "matched": matched})
        if not matched:
            self.misses += 1
            return "没有额外口径信息；已有定义请按手册默认规则处理。"
        index, point = hits[0]
        self.covered.add(index)
        return point["answer"]

    def metrics(self) -> dict:
        default_terms = {"订单数", "地区"}
        actionable = {i for i, p in enumerate(self.points) if self.aliases.get(p["term"], p["term"]) not in default_terms}
        return {
            "n_questions": len(self.questions),
            "annotated_ambiguities": len(self.points),
            "annotated_covered": len(self.covered),
            "unresolved_ambiguities": len(actionable),
            "unresolved_covered": len(self.covered & actionable),
            "unmatched_questions": sum(not q["matched"] for q in self.questions),
            "overask_on_clear": bool(self.questions) if not self.points else None,
        }
