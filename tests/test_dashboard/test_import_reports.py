"""Importer helpers for dashboard/import_reports.py (offline)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("import_reports", REPO / "dashboard" / "import_reports.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_find_reports(tmp_path):
    mod = _load()
    notes = tmp_path / "research" / "notes"
    notes.mkdir(parents=True)
    (notes / "final_report_a.md").write_text("# A\n", encoding="utf-8")
    (notes / "final_report_b.md").write_text("# B\n", encoding="utf-8")
    (notes / "other.md").write_text("# C\n", encoding="utf-8")
    assert [p.name for p in mod.find_reports(tmp_path)] == ["final_report_a.md", "final_report_b.md"]
    assert mod.find_reports(tmp_path / "missing") == []


def test_build_multipart():
    mod = _load()
    body, header = mod.build_multipart("final_report_x.md", b"# Report\n", "text/markdown")
    assert header.startswith("multipart/form-data; boundary=")
    assert b'name="file"; filename="final_report_x.md"' in body
    assert b"# Report\n" in body
    assert body.rstrip().endswith(b"--")


def test_knowledge_item_shape():
    mod = _load()
    item = mod.knowledge_item({"id": "k1", "name": "fox-hyperresearch reports", "description": "d"})
    assert item == {"id": "k1", "name": "fox-hyperresearch reports", "description": "d", "type": "knowledge"}
