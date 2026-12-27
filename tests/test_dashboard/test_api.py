"""Dashboard API tests: offline (fake pipeline runner, no gateway calls)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hyperresearch.core.runs import init_run
from hyperresearch.core.vault import Vault
from hyperresearch.dashboard.app import create_app

pytest.importorskip("fastapi")


def _wait_done(service, tag: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = service._state.get(tag, {})
        if state.get("status") in ("done", "failed"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"run {tag} did not finish: {service._state.get(tag)}")


@pytest.fixture
def vault(tmp_path: Path) -> Vault:
    return Vault.init(tmp_path / "vault", name="Dashboard Test")


@pytest.fixture
def seeded_run(vault: Vault) -> str:
    tag = "test-run-abc123"
    init_run(vault, tag, profile="full", query="What do the sources establish?")
    run_dir = vault.run_dir(tag)
    (run_dir / "events.jsonl").write_text(
        json.dumps({"type": "step", "step": "1", "status": "done"}) + "\n",
        encoding="utf-8",
    )
    (vault.notes_dir / f"final_report_{tag}.md").write_text(
        "# Report\n\n## 1. Evidence\n\nGrounded claims.\n", encoding="utf-8"
    )
    return tag


class TestReadEndpoints:
    def test_health_no_vault(self, tmp_path):
        client = TestClient(create_app(tmp_path / "missing"))
        body = client.get("/health").json()
        assert body["ok"] is True
        assert body["vault_exists"] is False
        assert client.get("/runs").json() == []

    def test_list_detail_report_events_verify(self, vault, seeded_run):
        client = TestClient(create_app(vault.root))
        runs = client.get("/runs").json()
        assert [r["vault_tag"] for r in runs] == [seeded_run]
        assert runs[0]["report_exists"] is True

        detail = client.get(f"/runs/{seeded_run}").json()
        assert detail["manifest"]["vault_tag"] == seeded_run
        assert detail["query"] == "What do the sources establish?"
        assert detail["report_exists"] is True

        report = client.get(f"/runs/{seeded_run}/report")
        assert report.status_code == 200
        assert report.headers["content-type"].startswith("text/markdown")
        assert "Grounded claims" in report.text

        events = client.get(f"/runs/{seeded_run}/events?tail=5").json()
        assert events == [{"type": "step", "step": "1", "status": "done"}]

        verify = client.get(f"/runs/{seeded_run}/verify").json()
        assert verify["vault_tag"] == seeded_run
        assert isinstance(verify["passed"], bool)
        assert isinstance(verify["checks"], list)

    def test_unknown_and_invalid(self, vault, seeded_run):
        client = TestClient(create_app(vault.root))
        assert client.get("/runs/nope-run-123").status_code == 404
        assert client.get("/runs/bad_tag!").status_code == 400
        assert client.get("/runs/nope-run-123/report").status_code == 404


class TestDashboardUI:
    def test_root_serves_pipeline_dashboard(self, tmp_path):
        client = TestClient(create_app(tmp_path / "vault"))
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        html = resp.text
        # Stage labels are CSS-uppercased ("Ask" renders as ASK), so match source casing.
        for marker in ("hyperresearch", "Ask", "Plan", "Gather", "Verify", "Report", "/hyperresearch", 'id="workflow"', 'id="resumeButton"'):
            assert marker in html

    def test_info_json(self, tmp_path):
        client = TestClient(create_app(tmp_path / "vault"))
        body = client.get("/info").json()
        assert body["service"] == "fox-hyperresearch dashboard API"
        assert "GET /runs/{tag}/report" in body["endpoints"]


class TestStartRun:
    def _fake(self, calls: list, **overrides):
        def runner(**kwargs):
            calls.append(kwargs)
            kwargs["progress"]("step 1 done")
            return {"vault_tag": kwargs["vault_tag"], "gate_passed": True}

        return runner

    def test_start_runs_in_background(self, vault):
        calls: list = []
        app = create_app(vault.root, runner=self._fake(calls))
        client = TestClient(app)
        resp = client.post(
            "/runs",
            json={"query": "How do KV caches compare?", "profile": "local-light", "max_sources": 5},
        )
        assert resp.status_code == 202
        tag = resp.json()["vault_tag"]
        state = _wait_done(app.state.service, tag)
        assert state["status"] == "done"
        assert state["result"]["gate_passed"] is True
        assert calls[0]["query"] == "How do KV caches compare?"
        assert calls[0]["profile"] == "local-light"
        assert calls[0]["max_sources"] == 5
        assert calls[0]["resume"] is False

    def test_start_validation(self, vault):
        client = TestClient(create_app(vault.root, runner=self._fake([])))
        assert client.post("/runs", json={"query": ""}).status_code == 422
        assert client.post("/runs", json={"query": "q?", "profile": "full"}).status_code == 400
        assert client.post("/runs", json={"query": "q?", "tier": "huge"}).status_code == 400

    def test_second_start_conflicts_while_active(self, vault):
        release = threading.Event()

        def blocking_runner(**kwargs):
            release.wait(timeout=30)
            return {"vault_tag": kwargs["vault_tag"]}

        app = create_app(vault.root, runner=blocking_runner)
        client = TestClient(app)
        first = client.post("/runs", json={"query": "First question?"})
        assert first.status_code == 202
        second = client.post("/runs", json={"query": "Second question?"})
        assert second.status_code == 409
        release.set()
        _wait_done(app.state.service, first.json()["vault_tag"])

    def test_failed_runner_recorded(self, vault):
        def boom(**kwargs):
            raise RuntimeError("gateway exploded")

        app = create_app(vault.root, runner=boom)
        client = TestClient(app)
        tag = client.post("/runs", json={"query": "Will it fail?" }).json()["vault_tag"]
        state = _wait_done(app.state.service, tag)
        assert state["status"] == "failed"
        assert "gateway exploded" in state["error"]

    def test_resume_uses_stored_query(self, vault, seeded_run):
        calls: list = []
        app = create_app(vault.root, runner=self._fake(calls))
        client = TestClient(app)
        resp = client.post(f"/runs/{seeded_run}/resume")
        assert resp.status_code == 202
        _wait_done(app.state.service, seeded_run)
        assert calls[0]["resume"] is True
        assert calls[0]["vault_tag"] == seeded_run
        assert calls[0]["query"] == "What do the sources establish?"
