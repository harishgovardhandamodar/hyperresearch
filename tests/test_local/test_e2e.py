"""Offline end-to-end test of the local pipeline + upstream ship gate."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from hyperresearch.core.note import indexed_note_ids, write_note
from hyperresearch.core.sync import compute_sync_plan, execute_sync
from hyperresearch.local.client import LocalLLMClient
from hyperresearch.local.config import ResolvedLocalConfig
from hyperresearch.local.runner import LocalPipeline
from hyperresearch.local.search import Candidate

HEADINGS = ["## 1. Background", "## 2. Evidence", "## 3. Assessment"]


def _report(note_ids: list[str]) -> str:
    """A ~500-word, citation-rich report that satisfies the ship gate."""
    cite = " ".join(f"[[{nid}]]" for nid in note_ids)
    paras = []
    for h in HEADINGS:
        body = (
            f"The available evidence on this question has been assembled from "
            f"multiple independent records. Each record was fetched, gated for "
            f"content quality, and stored in the vault so that every claim below "
            f"resolves to a specific source. The first line of inquiry concerns "
            f"what the primary literature actually measures, and where its "
            f"measurement boundaries lie. Across the corpus, authors differ in "
            f"how they define the baseline and the comparison conditions, so "
            f"numbers are interpreted only within their stated setup. "
            f"Where a source reports a directional finding without a full "
            f"evaluation table, that finding is treated as provisional rather "
            f"than as a settled quantitative result. Taken together, the "
            f"records support a cautious synthesis: the effect is real within "
            f"the tested regimes, but its magnitude depends on workload and "
            f"measurement methodology. {cite} Further work would need "
            f"standardized baselines before any cross-study ranking is "
            f"defensible, and the strongest conclusion available here is the "
            f"directional one that the cited records jointly support."
        )
        paras.append(f"{h}\n\n{body}")
    return "# Local Pipeline Smoke Report\n\n" + "\n\n".join(paras) + "\n"


def _decomposition() -> dict:
    return {
        "sub_questions": ["What do the sources establish?", "How strong is the evidence?"],
        "entities": [],
        "required_formats": [],
        "required_sections": [],
        "required_section_headings": HEADINGS,
        "time_horizons": [],
        "time_periods": [],
        "scope_conditions": [],
        "pipeline_tier": "light",
        "response_format": "short",
        "citation_style": "wikilink",
        "levers": {
            "register": "analyze",
            "register_confidence": "low",
            "inference_depth": "standard",
            "domain_notes": "Ground every claim in cited notes.",
        },
    }


class TestOfflineEndToEnd:
    def test_light_pipeline_ships_with_real_gate(self, tmp_path: Path, monkeypatch):
        note_ids: list[str] = []

        def fake_fetch_candidates(self, candidates, *, tags=None):
            for i, cand in enumerate(candidates[:3]):
                path = write_note(
                    self.vault.notes_dir,
                    title=f"Source {i}: {cand.title or 'Record'}",
                    body=f"# Source {i}\n\nPrimary evidence text about the research question. {cand.url}\n",
                    tags=tags or [self.vault_tag, "source"],
                    status="evergreen",
                    note_type="note",
                    summary="Primary source evidence",
                    taken_ids=indexed_note_ids(self.vault.db),
                )
                note_ids.append(path.stem)
            plan = compute_sync_plan(self.vault)
            if plan.to_add or plan.to_update:
                execute_sync(self.vault, plan)
            return note_ids

        monkeypatch.setattr(LocalPipeline, "_fetch_candidates", fake_fetch_candidates)
        monkeypatch.setattr(
            "hyperresearch.local.runner.discover",
            lambda conn, query, limit=10, **kw: [
                Candidate(url=f"https://example.org/source{i}", title=f"Source {i}", source="openalex")
                for i in range(3)
            ],
        )

        report = {"text": ""}

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            user = payload["messages"][-1]["content"]
            is_json = "single valid JSON value" in payload["messages"][0]["content"]
            if is_json:
                if "Decompose the canonical research query" in user:
                    content = json.dumps(_decomposition())
                elif "multi-perspective search plan" in user:
                    content = json.dumps({"queries": [{"query": "test query"}]})
                else:
                    content = json.dumps({"patches": []})
            else:
                if "Write a" in user and "research report" in user:
                    report["text"] = _report(note_ids)
                content = report["text"] or "Draft text with citations [[source-1]]."
            return httpx.Response(200, json={
                "model": "qwen4:35b-a3b-q4_K_M",
                "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            })

        cfg = ResolvedLocalConfig.from_env()
        client = LocalLLMClient(cfg, transport=httpx.MockTransport(handler))
        with LocalPipeline(
            "What do the sources establish about the topic?",
            vault_root=tmp_path,
            profile="local-light",
            client=client,
        ) as pipeline:
            result = pipeline.run()

        assert result["gate"]["verify"]["passed"] is True, result["gate"]["verify"]["checks"]
        manifest = json.loads((tmp_path / "research" / "runs" / result["vault_tag"] / "run.json").read_text())
        assert manifest["status"] == "done"
        final = tmp_path / "research" / "notes" / f"final_report_{result['vault_tag']}.md"
        assert final.exists()
        assert all(h in final.read_text() for h in HEADINGS)
