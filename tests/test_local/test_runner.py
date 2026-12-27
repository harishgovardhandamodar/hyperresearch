"""Local engine config, profiles, search, artifacts and CLI tests."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from hyperresearch.cli import app
from hyperresearch.core.config import VaultConfig
from hyperresearch.core.profiles import resolve_profile
from hyperresearch.local.artifacts import apply_patches, missing_headings
from hyperresearch.local.config import ResolvedLocalConfig
from hyperresearch.local.guard import LocalOnlyError
from hyperresearch.local.profiles import (
    LOCAL_PROFILES,
    ensure_local_profiles_in_config,
    register_local_profiles,
)
from hyperresearch.local.search import Candidate, discover, normalize_url


class TestConfigResolution:
    def test_defaults(self):
        cfg = ResolvedLocalConfig.from_env()
        assert cfg.local_only is True
        assert cfg.base_urls == ("http://axiom-dgx:8210/v1", "http://axiom-01-dgx:8210/v1")
        assert cfg.model_for("draft") == "qwen4:35b-a3b-q4_K_M"
        assert cfg.embedding_model == "nomic-embed-text:latest"
        assert not cfg.policy_errors

    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("HYPERRESEARCH_LOCAL_BASE_URLS", "http://localhost:11434/v1")
        monkeypatch.setenv("HYPERRESEARCH_LOCAL_MODEL", "qwen3.8:27b")
        cfg = ResolvedLocalConfig.from_env()
        assert cfg.base_urls == ("http://localhost:11434/v1",)
        assert cfg.model_for("decompose") == "qwen3.8:27b"

    def test_vault_config_overlays(self, tmp_path):
        path = tmp_path / "config.toml"
        VaultConfig().save(path)
        cfg = ResolvedLocalConfig.load(path, model="qwen3.8:27b", base_urls=["http://axiom-01-dgx:8210/v1"])
        assert cfg.settings.default_model == "qwen3.8:27b"
        assert cfg.base_urls == ("http://axiom-01-dgx:8210/v1",)

    def test_cloud_url_rejected(self):
        with pytest.raises(LocalOnlyError):
            ResolvedLocalConfig.from_env(base_urls=["https://api.openai.com/v1"])


class TestProfiles:
    def test_register_and_resolve(self, tmp_path):
        register_local_profiles()
        for name in LOCAL_PROFILES:
            p = resolve_profile(name, tmp_path / "nope.toml")
            assert p.name == name
            assert p.source_min > 0
            assert p.word_targets["argumentative"][1] > p.word_targets["argumentative"][0]

    def test_config_overlay_roundtrip(self, tmp_path):
        path = tmp_path / ".hyperresearch" / "config.toml"
        assert ensure_local_profiles_in_config(path) is True
        assert ensure_local_profiles_in_config(path) is False
        p = resolve_profile("local", path)
        assert p.name == "local"
        assert p.source_target == (20, 35)


class TestSearch:
    def test_normalize_url(self):
        assert normalize_url("https://Example.org/a/?utm_source=x#frag") == "https://example.org/a"
        assert normalize_url("https://arxiv.org/abs/2311.12351") == "https://arxiv.org/abs/2311.12351"
        assert normalize_url("not a url") == ""

    def test_discover_merges_and_dedups(self, monkeypatch):
        from hyperresearch.local import search

        monkeypatch.setattr(search, "scholar_candidates", lambda *a, **kw: [
            Candidate(url="https://example.org/paper", title="Paper"),
        ])
        monkeypatch.setattr(search, "wikipedia_candidates", lambda *a, **kw: [
            Candidate(url="https://en.wikipedia.org/wiki/Paper", title="Wiki", source="wikipedia"),
        ])
        monkeypatch.setattr(search, "duckduckgo_candidates", lambda *a, **kw: [
            Candidate(url="https://example.org/paper?utm_source=ddg", title="Paper dup"),
        ])
        out = discover(None, "paper", limit=10)
        assert len(out) == 2
        assert {c.source for c in out} == {"", "wikipedia"}
        assert len({normalize_url(c.url) for c in out}) == 2


class TestArtifacts:
    def test_apply_patches(self):
        text = "## Intro\nHello world.\n\n## Body\nOld claim here.\n"
        patched, applied, errors = apply_patches(text, [
            {"find": "Old claim here.", "replace": "New claim."},
            {"heading": "## Body", "append": "Extra detail."},
        ])
        assert applied == 2
        assert errors == []
        assert "New claim." in patched
        assert "Extra detail." in patched

    def test_missing_anchor_reports_error(self):
        _, applied, errors = apply_patches("hello", [{"find": "absent", "replace": "x"}])
        assert applied == 0
        assert errors

    def test_missing_headings(self):
        assert missing_headings("## A\ntext\n", ["## A", "## B"]) == ["## B"]


class TestSourceBudget:
    def test_no_ceiling_uses_profile_target(self):
        from hyperresearch.local.runner import _source_budget

        assert _source_budget(already=50, ceiling=None, profile_target=18) == 18

    def test_ceiling_stays_strictly_below(self):
        from hyperresearch.local.runner import _source_budget

        assert _source_budget(already=0, ceiling=10, profile_target=18) == 9
        assert _source_budget(already=5, ceiling=16, profile_target=18) == 10
        assert _source_budget(already=9, ceiling=10, profile_target=18) == 0
        assert _source_budget(already=13, ceiling=10, profile_target=18) == 0
        assert _source_budget(already=0, ceiling=1, profile_target=18) == 0

    def test_profile_target_can_be_the_tighter_bound(self):
        from hyperresearch.local.runner import _source_budget

        assert _source_budget(already=0, ceiling=100, profile_target=12) == 12


class TestSortByScores:
    def test_reorders_by_index_scores(self):
        from hyperresearch.local.runner import _sort_by_scores
        from hyperresearch.local.search import Candidate

        pool = [
            Candidate(url=f"https://x/{i}", title=f"t{i}", extra={"doi": f"d{i}"}) for i in range(5)
        ]
        _sort_by_scores(pool, {0: 1.0, 2: 18.0, 4: 9.0})
        assert [c.url for c in pool] == ["https://x/2", "https://x/4", "https://x/1", "https://x/3", "https://x/0"]


class TestParseLengthDetail:
    def test_words_and_chars(self):
        from hyperresearch.local.runner import _parse_length_detail

        assert _parse_length_detail("7463 words vs target 2500-6000 (argumentative; ±20% tolerance)") == (7463, 2500, 6000)
        assert _parse_length_detail("35121 chars vs target 10000-20000 (char-based)") == (35121, 10000, 20000)
        assert _parse_length_detail("no numbers here") is None


class TestResumeSkip:
    def _pipe(self, tmp_path, *, resume=True, status="running"):
        from hyperresearch.local.runner import LocalPipeline

        pipe = object.__new__(LocalPipeline)
        pipe.resume = resume
        pipe.run_dir = tmp_path
        pipe.marked = []
        pipe._mark = lambda step, status="done": pipe.marked.append((step, status))
        (tmp_path / "run.json").write_text(
            json.dumps({"steps": {"10": {"status": status}}}), encoding="utf-8"
        )
        return pipe

    def test_complete_artifact_skips_even_if_manifest_running(self, tmp_path):
        pipe = self._pipe(tmp_path)
        artifact = tmp_path / "drafts.json"
        artifact.write_text("[]", encoding="utf-8")
        assert pipe._should_skip("10", artifact) is True
        assert pipe.marked == [("10", "done")]

    def test_missing_artifact_does_not_skip(self, tmp_path):
        pipe = self._pipe(tmp_path, status="done")
        assert pipe._should_skip("10", tmp_path / "missing.json") is False

    def test_no_resume_never_skips(self, tmp_path):
        pipe = self._pipe(tmp_path, resume=False, status="done")
        artifact = tmp_path / "x.json"
        artifact.write_text("{}", encoding="utf-8")
        assert pipe._should_skip("10", artifact) is False


class TestGapFetch:
    def _pipeline(self, monkeypatch):
        from types import SimpleNamespace

        from hyperresearch.local.runner import LocalPipeline

        pipe = object.__new__(LocalPipeline)
        pipe.profile = SimpleNamespace(gap_fetch_cap=10)
        pipe.vault_tag = "test-tag"
        seen = {}

        def fake_fetch(candidates, *, tags=None):
            seen["urls"] = [c.url for c in candidates]
            seen["tags"] = tags
            return ["note-1"]

        monkeypatch.setattr(pipe, "_fetch_candidates", fake_fetch)
        return pipe, seen

    def test_gap_fetch_without_note_kwarg(self, monkeypatch):
        pipe, seen = self._pipeline(monkeypatch)
        assert pipe._gap_fetch(["https://example.org/a"]) == ["note-1"]
        assert seen["urls"] == ["https://example.org/a"]
        assert seen["tags"] == ["test-tag", "source", "gap-fill"]

    def test_gap_fetch_with_note_kwarg(self, monkeypatch):
        pipe, seen = self._pipeline(monkeypatch)
        assert pipe._gap_fetch(["https://example.org/b"], note="post-critic") == ["note-1"]
        assert seen["urls"] == ["https://example.org/b"]


class TestQuoteRepair:
    def test_drops_only_flagged_quotation_marks(self):
        from hyperresearch.local.runner import LocalPipeline

        report = (
            "The paper claims \"the KV cache is binding at long context\" and "
            "notes \"memory scales linearly with sequence length and batch size\"."
        )
        errors = [{
            "severity": "error",
            "message": (
                'Quoted span not found verbatim in any vault note: '
                '"the KV cache is binding at long context"... '
                'Either the quote is hallucinated/mangled or its source was never fetched. '
                'Fix the quote or drop the quotation marks.'
            ),
        }]
        repaired, count = LocalPipeline._repair_quotes(None, report, errors)
        assert count == 1
        assert "the KV cache is binding at long context" in repaired
        assert '"the KV cache is binding at long context"' not in repaired
        assert '"memory scales linearly with sequence length and batch size"' in repaired

    def test_no_flagged_errors_is_noop(self):
        from hyperresearch.local.runner import LocalPipeline

        report = 'A quote "kept intact because it is verbatim in sources".'
        assert LocalPipeline._repair_quotes(None, report, []) == (report, 0)


class TestCLI:
    def test_local_config_json(self):
        result = CliRunner().invoke(app, ["local", "config", "--json"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["ok"] is True
        assert payload["data"]["local_only"] is True

    def test_local_config_flags_cloud_url(self):
        result = CliRunner().invoke(app, ["local", "config", "--json", "--base-url", "https://api.openai.com/v1"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert any("non-local" in e for e in payload["data"]["policy_errors"])

    def test_local_init_and_profiles(self, tmp_path):
        vault = tmp_path / "vault"
        runner = CliRunner()
        res = runner.invoke(app, ["local", "init", str(vault), "--json"])
        assert res.exit_code == 0, res.output
        cfg = VaultConfig.load(vault / ".hyperresearch" / "config.toml")
        assert cfg.embeddings.provider == "local"
        assert cfg.web_provider == "builtin"
        assert resolve_profile("local", vault / ".hyperresearch" / "config.toml").name == "local"

        res = runner.invoke(app, ["local", "profiles", "--json"])
        assert res.exit_code == 0
        assert "local-premier" in json.loads(res.stdout)["data"]

    def test_local_embed_provider(self, seeded_vault, monkeypatch):
        from hyperresearch.core import embed
        from hyperresearch.core.vault import Vault
        from hyperresearch.local.client import LocalLLMClient

        seeded_vault.config_path.write_text(
            '[embeddings]\nprovider = "local"\nmodel = "nomic-embed-text:latest"\n',
            encoding="utf-8",
        )
        vault = Vault(seeded_vault.root)
        calls = []

        def fake_embed(self, texts, **kw):
            calls.append((kw.get("model"), len(texts)))
            return [[0.1, 0.2, 0.3] for _ in texts]

        monkeypatch.setattr(LocalLLMClient, "embed", fake_embed)
        result = embed.embed_sync(vault)
        assert result["provider"] == "local"
        assert result["model"] == "nomic-embed-text:latest"
        assert result["embedded"] > 0
        assert all(m == "nomic-embed-text:latest" for m, _ in calls)

    @pytest.mark.parametrize("provider", ["voyage", "openai"])
    def test_local_only_blocks_hosted_embeddings(self, provider, monkeypatch):
        from hyperresearch.core.embed import EmbeddingError, _http_embed

        monkeypatch.setenv("HYPERRESEARCH_LOCAL_ONLY", "1")
        with pytest.raises(EmbeddingError, match="local-only mode"):
            _http_embed(provider, "some-model", ["hello"])
