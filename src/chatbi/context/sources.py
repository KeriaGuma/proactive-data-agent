"""Verified cross-source Markdown rule & CSV mapping provenance and reconciliation."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field

from chatbi.contracts import Plan, Strict, Table


class CrossSourcePlan(Strict):
    rule_source: str = Field(min_length=1, max_length=80)
    rule_id: str = Field(min_length=1, max_length=80)
    start: str
    end: str = Field(description="Exclusive end date")


class SourceEntry(Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,79}$")
    path: str = Field(min_length=1, max_length=200)
    kind: Literal["rules", "mapping"]
    title: str = Field(min_length=1, max_length=200)
    version: str = Field(min_length=1, max_length=80)
    demonstration: bool
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Manifest(Strict):
    schema_version: Literal[1]
    sources: list[SourceEntry] = Field(max_length=30)


class Rule(Strict):
    id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    metric: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    mapping: str = Field(min_length=1, max_length=80)
    key_dimension: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    key_column: str = Field(default="state", pattern=r"^[a-z][a-z0-9_]{0,63}$")
    group_column: str = Field(default="region", pattern=r"^[a-z][a-z0-9_]{0,63}$")
    aggregation: Literal["sum"]
    threshold: Decimal = Field(ge=0, allow_inf_nan=False)
    unit: str = Field(min_length=1, max_length=30)
    start: date
    end: date
    unmapped: Literal["error", "bucket"] = "error"
    unmapped_label: str | None = Field(default=None, min_length=1, max_length=80)


class RuleBlock(Strict):
    rules: list[Rule] = Field(min_length=1, max_length=20)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class SourceRegistry:
    MAX_BYTES = 65_536

    def __init__(self, root: Path):
        self.root = root.resolve()

    def _read(self, relative: str) -> bytes:
        path = (self.root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("source_contract: 非法来源路径")
        raw = path.read_bytes()
        if len(raw) > self.MAX_BYTES:
            raise ValueError("source_contract: 来源文件超过 64KiB 上限")
        return raw

    def entries(self) -> dict[str, SourceEntry]:
        manifest = Manifest.model_validate_json(self._read("manifest.json"))
        entries = {s.id: s for s in manifest.sources}
        if len(entries) != len(manifest.sources):
            raise ValueError("source_contract: 来源 ID 重复")
        return entries

    def index(self) -> list[dict]:
        return [s.model_dump(exclude={"sha256"}) for s in self.entries().values()]

    def read(self, source_id: str, kind: str | None = None) -> dict:
        entry = self.entries().get(source_id)
        if entry is None or (kind and entry.kind != kind):
            raise ValueError(f"source_contract: 来源不存在或类型不符: {source_id}")
        raw = self._read(entry.path)
        if digest(raw) != entry.sha256:
            raise ValueError(f"source_contract: 来源哈希与登记不一致: {source_id}")
        text = raw.decode("utf-8")
        metadata = entry.model_dump()
        return {
            "source_id": entry.id,
            **metadata,
            "content": text,
            "metadata_hash": digest(json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode()),
            "line_count": len(text.splitlines()),
        }

    @staticmethod
    def receipt(source: dict) -> dict:
        return {k: source[k] for k in ("source_id", "path", "kind", "version", "sha256", "metadata_hash", "demonstration")}

    def validate(self, receipts: list[dict]) -> None:
        for rec in receipts:
            if self.receipt(self.read(rec["source_id"])) != rec:
                raise ValueError(f"source_contract: 来源版本已变更，须重新计算: {rec['source_id']}")

    def prepare(self, plan: CrossSourcePlan, catalog):
        source = self.read(plan.rule_source, "rules")
        blocks = list(re.finditer(r"^```yaml\s*\n(.*?)^```\s*$", source["content"], re.M | re.S))
        if len(blocks) != 1:
            raise ValueError("source_contract: 规则文档必须含唯一 yaml 契约块")
        block = blocks[0]
        parsed = RuleBlock.model_validate(yaml.safe_load(block.group(1)))
        rules = {r.id: r for r in parsed.rules}
        if plan.rule_id not in rules:
            raise ValueError(f"source_contract: 文档中不存在规则 {plan.rule_id}")
        rule = rules[plan.rule_id]
        if rule.start >= rule.end or not (rule.start <= date.fromisoformat(plan.start) < date.fromisoformat(plan.end) <= rule.end):
            raise ValueError("source_contract: 查询时间不在规则有效期内")
        if rule.metric not in catalog.additive_metrics:
            raise ValueError("source_contract: 跨源聚合仅支持可加指标")
        mapping_source = self.read(rule.mapping, "mapping")
        reader = csv.reader(io.StringIO(mapping_source["content"], newline=""), strict=True)
        if next(reader, None) != [rule.key_column, rule.group_column]:
            raise ValueError("source_contract: CSV 表头必须与规则声明一致")
        valid_keys = catalog.dimension_values(rule.key_dimension)
        mapping: dict[str, str] = {}
        for row in reader:
            if len(row) != 2:
                raise ValueError("source_contract: CSV 行列数无效")
            state_code, region = row[0].strip(), row[1].strip()
            if not state_code or (valid_keys is not None and state_code not in valid_keys) or not region:
                raise ValueError("source_contract: CSV 映射键或分组名无效")
            if state_code in mapping:
                raise ValueError(f"source_contract: CSV 映射键重复: {state_code}")
            mapping[state_code] = region
        base = Plan(metric=rule.metric, start=plan.start, end=plan.end, dimensions=[rule.key_dimension], version=catalog.version)
        catalog.compile(base)
        source["used_lines"] = [
            source["content"][: block.start()].count("\n") + 1,
            source["content"][: block.end()].count("\n") + 1,
        ]
        mapping_source["used_lines"] = [1, mapping_source["line_count"]]
        return rule, mapping, base, [source, mapping_source]


def rollup(table: Table, rule: Rule, mapping: dict[str, str]):
    if not table.complete or table.columns != [rule.key_dimension, rule.metric]:
        raise ValueError("source_contract: 需要完整未截断的分组键指标表")
    groups: dict[str, Decimal] = {}
    seen: set[str] = set()
    unmatched: list[str] = []
    total = Decimal(0)
    matched_rows = 0
    for key, raw in table.rows:
        if key in seen:
            raise ValueError("source_contract: 分组键重复")
        seen.add(key)
        value = Decimal(str(raw))
        total += value
        if key in mapping:
            region = mapping[key]
            matched_rows += 1
        else:
            unmatched.append(key)
            region = rule.unmapped_label or "unmapped"
        groups[region] = groups.get(region, Decimal(0)) + value
    if unmatched and rule.unmapped == "error":
        raise ValueError(f"source_contract: 存在未映射键值: {unmatched!r}")
    rows = [
        [
            region,
            int(val) if rule.metric == "orders" else val,
            float(val / total) if total else None,
            val >= rule.threshold,
        ]
        for region, val in groups.items()
    ]
    rows.sort(key=lambda r: (-Decimal(str(r[1])), r[0]))
    reconciled = sum((Decimal(str(r[1])) for r in rows), Decimal(0))
    if total != reconciled:
        raise ValueError("source_contract: 汇总总额未对平")
    coverage = {
        "key_dimension": rule.key_dimension,
        "group_column": rule.group_column,
        "input_key_rows": len(table.rows),
        "matched_key_rows": matched_rows,
        "matched_fraction": matched_rows / len(table.rows) if table.rows else None,
        "unmatched_keys": unmatched,
        "mapping_keys": len(mapping),
        "unused_mapping_keys": sorted(set(mapping) - seen),
        "policy": rule.unmapped,
    }
    checks = [
        {"name": "mapping_unique", "status": "passed", "detail": "CSV 映射键唯一且符合维度目录"},
        {"name": "mapping_coverage", "status": "passed", "detail": f"匹配 {matched_rows}/{len(table.rows)} 个分组键"},
        {"name": "rollup_reconciliation", "status": "passed", "detail": f"输入合计={total}；汇总合计={reconciled}"},
    ]
    return (
        Table(
            columns=[rule.group_column, rule.metric, "share", "is_priority"],
            rows=rows,
            types=["VARCHAR", "BIGINT" if rule.metric == "orders" else "DECIMAL", "DOUBLE", "BOOLEAN"],
        ),
        coverage,
        {"input": total, "output": reconciled},
        checks,
    )
