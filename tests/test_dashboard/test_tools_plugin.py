"""OpenWebUI tool plugin + provisioning payload tests (pure offline)."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
from pathlib import Path

from hyperresearch.dashboard import app as _app  # noqa: F401  (ensures package imports cleanly)

REPO = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO / "dashboard" / "openwebui" / "hyperresearch_tools.py"
EXPECTED_METHODS = {
    "get_run_report",
    "get_run_status",
    "list_runs",
    "research_doctor",
    "resume_research",
    "start_research",
    "verify_run",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_tool_module():
    return _load_module("hyperresearch_tools_plugin", TOOL_PATH)


class TestToolPluginShape:
    def test_methods_are_async(self):
        """OpenWebUI 0.14 rejects sync tool methods (require_async_methods)."""
        module = _load_tool_module()
        tools = module.Tools()
        for name in EXPECTED_METHODS:
            method = getattr(tools, name)
            assert inspect.iscoroutinefunction(method), f"{name} must be async def"

    def test_no_requirements_frontmatter(self):
        """`requirements: -` makes OpenWebUI pip-install fail on import."""
        head = TOOL_PATH.read_text(encoding="utf-8").split("environment variable")[0]
        assert "requirements:" not in head.split("licence")[0].split("description:")[1]

    def test_start_research_builds_body(self, monkeypatch):
        module = _load_tool_module()
        calls: list = []

        def fake_sync(method, path, body=None, timeout=30.0):
            calls.append((method, path, body))
            return {"vault_tag": "t-123", "status": "running"}

        monkeypatch.setattr(module, "_request_sync", fake_sync)
        out = asyncio.run(module.Tools().start_research("A question?", profile="local-light", max_sources=0))
        assert json.loads(out)["vault_tag"] == "t-123"
        method, path, body = calls[0]
        assert (method, path) == ("POST", "/runs")
        assert body == {"query": "A question?", "profile": "local-light"}  # max_sources=0 omitted

    def test_list_runs_truncates(self, monkeypatch):
        module = _load_tool_module()
        monkeypatch.setattr(
            module, "_request_sync", lambda *a, **kw: [{"vault_tag": f"r{i}"} for i in range(5)]
        )
        out = json.loads(asyncio.run(module.Tools().list_runs(2)))
        assert [r["vault_tag"] for r in out] == ["r0", "r1"]


class TestProvisionPayloads:
    def test_tool_and_preset_forms(self):
        provision = _load_module("dashboard_provision", REPO / "dashboard" / "provision.py")
        content = TOOL_PATH.read_text(encoding="utf-8")
        form = provision.tool_form(content)
        assert form["id"] == "fox_hyperresearch"
        assert form["name"] == "fox-hyperresearch"
        assert form["content"] == content

        preset = provision.preset_form()
        assert preset["id"] == "fox-hyperresearch"
        assert preset["base_model_id"] == "qwen4:35b-a3b-q4_K_M"
        assert preset["meta"]["toolIds"] == ["fox_hyperresearch"]
