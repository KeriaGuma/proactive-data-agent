"""Architecture hygiene tests: product/eval isolation, no local path leaks, and frozen dataset seals."""
from __future__ import annotations

import ast
import json

import pytest

from chatbi.engine.storage import sha256
from chatbi.guardrails.semantics import PROJECT_ROOT
from chatbi_eval.tasks import load_tasks


def test_product_never_imports_eval_package():
    src_product = PROJECT_ROOT / "src/chatbi"
    py_files = list(src_product.rglob("*.py"))
    assert len(py_files) >= 15
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("chatbi_eval"), f"Forbidden import in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("chatbi_eval"), f"Forbidden import in {path}"


def test_no_hardcoded_owner_paths_or_archive_tarballs():
    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file() or any(p in path.parts for p in (".git", ".venv", "__pycache__", ".pytest_cache", "var")):
            continue
        assert path.suffix not in {".gz", ".zip"}, f"Binary archive should not be tracked: {path}"
        if path.suffix in {".py", ".md", ".yaml", ".json", ".toml", ".html", ".js"} and path.name != "test_architecture_isolation.py":
            text = path.read_text(encoding="utf-8")
            forbidden_prefix = "/" + "Users/"
            assert forbidden_prefix not in text, f"Hardcoded machine path leaked in {path}"


def test_frozen_benchmarks_seal_and_test_guard():
    v1_root = PROJECT_ROOT / "evaluation/frozen/v1"
    dev_tasks = load_tasks(v1_root, split="dev")
    assert len(dev_tasks) == 48

    with pytest.raises(ValueError, match="final-test"):
        load_tasks(v1_root, split="test", allow_test=False)

    manifest = json.loads((v1_root / "manifest.json").read_text(encoding="utf-8"))
    assert sha256(v1_root / "test.jsonl") == manifest["files"]["test.jsonl"]["sha256"]
