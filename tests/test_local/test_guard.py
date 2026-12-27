"""Policy guard tests — no cloud AI endpoint, model, or provider slips through."""

from __future__ import annotations

import pytest

from hyperresearch.core.config import LocalAISettings, VaultConfig
from hyperresearch.local.guard import (
    LocalOnlyError,
    assert_local_model,
    assert_local_url,
    assert_local_web_provider,
    check_config,
    is_cloud_model,
    is_local_url,
    local_only_enabled,
)
from hyperresearch.web.base import get_provider


class TestLocalOnlyGuard:
    def test_default_config_is_local_only(self, tmp_path):
        cfg = VaultConfig.load(tmp_path / "missing.toml")
        assert cfg.local_ai.local_only is True
        assert "http://axiom-dgx:8210/v1" in cfg.local_ai.base_urls
        assert "http://axiom-01-dgx:8210/v1" in cfg.local_ai.base_urls
        assert not check_config(cfg.local_ai)

    def test_local_urls_accepted(self):
        assert is_local_url("http://axiom-dgx:8210/v1")
        assert is_local_url("http://axiom-01-dgx:8210/v1")
        assert is_local_url("http://127.0.0.1:11434/v1")
        assert assert_local_url("http://localhost:8000/v1") == "http://localhost:8000/v1"

    @pytest.mark.parametrize(
        "url",
        [
            "https://api.openai.com/v1",
            "https://api.anthropic.com/v1",
            "http://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
            "http://axiom-dgx.evil.example/v1",
        ],
    )
    def test_cloud_urls_refused(self, url):
        assert not is_local_url(url)
        with pytest.raises(LocalOnlyError):
            assert_local_url(url)

    @pytest.mark.parametrize(
        "model",
        [
            "claude-sonnet-4-5",
            "gpt-4o",
            "openai/gpt-oss:cloud",
            "minimax-m3.1-flash:cloud",
            "voyage-3-lite",
            "text-embedding-3-small",
        ],
    )
    def test_cloud_models_refused(self, model):
        assert is_cloud_model(model)
        with pytest.raises(LocalOnlyError):
            assert_local_model(model)

    @pytest.mark.parametrize(
        "model",
        ["qwen4:35b-a3b-q4_K_M", "qwen3.8:27b", "llama3.2:3b", "nomic-embed-text:latest"],
    )
    def test_local_models_accepted(self, model):
        assert not is_cloud_model(model)
        assert assert_local_model(model) == model

    def test_web_providers(self):
        assert assert_local_web_provider("builtin") == "builtin"
        assert assert_local_web_provider("crawl4ai") == "crawl4ai"
        for name in ("exa", "tavily", "firecrawl", "parallel"):
            with pytest.raises(LocalOnlyError):
                assert_local_web_provider(name)

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("HYPERRESEARCH_LOCAL_ONLY", "1")
        assert local_only_enabled(LocalAISettings(local_only=False)) is True
        monkeypatch.setenv("HYPERRESEARCH_LOCAL_ONLY", "0")
        assert local_only_enabled(LocalAISettings(local_only=True)) is False

    def test_check_config_flags_cloud_overrides(self):
        cfg = LocalAISettings(default_model="claude-sonnet-4-5")
        assert any("default_model" in e for e in check_config(cfg))
        cfg = LocalAISettings(base_urls=("https://api.openai.com/v1",))
        assert any("non-local inference URL" in e for e in check_config(cfg))


class TestProviderEnforcement:
    def test_get_provider_blocks_hosted_search_in_local_only(self, monkeypatch):
        monkeypatch.setenv("HYPERRESEARCH_LOCAL_ONLY", "1")
        with pytest.raises(LocalOnlyError):
            get_provider("exa")
        assert get_provider("builtin").name == "builtin"
