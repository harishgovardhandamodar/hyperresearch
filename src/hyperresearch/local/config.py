"""Resolve local inference configuration from vault config + environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from hyperresearch.core.config import LocalAISettings, VaultConfig
from hyperresearch.local.guard import check_config, local_only_enabled

# Roles used by the local pipeline runner. Every role resolves to a concrete
# local model ID; overrides live in [local_ai.models] or HYPERRESEARCH_LOCAL_MODEL.
ROLES: tuple[str, ...] = (
    "decompose", "search_plan", "score", "analyze", "loci", "investigate",
    "reconcile", "critic", "extract", "draft", "synthesize", "patch",
    "cite_check", "polish", "readability", "general",
)

# Default role specialisation on the observed fox-services model catalogue.
# All roles default to a single capable local model so the gateway keeps one
# model hot in memory (critical on CPU-bound DGX nodes where cold loads cost
# minutes). Override any role in [local_ai.models] to split fast/strong roles.
DEFAULT_ROLE_MODELS: dict[str, str] = {
    role: "qwen4:35b-a3b-q4_K_M" for role in ROLES
}


@dataclass(frozen=True)
class ResolvedLocalConfig:
    """Effective settings for one local run."""

    settings: LocalAISettings
    base_urls: tuple[str, ...]
    models: dict[str, str]
    embedding_model: str
    api_key: str | None
    local_only: bool
    policy_errors: tuple[str, ...] = ()

    def model_for(self, role: str) -> str:
        return self.models.get(role, self.settings.default_model)

    @classmethod
    def load(
        cls,
        config_path: Path | None = None,
        *,
        base_urls: list[str] | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        enforce: bool = True,
    ) -> ResolvedLocalConfig:
        vault_cfg = VaultConfig.load(config_path) if config_path and config_path.exists() else VaultConfig()
        settings = vault_cfg.local_ai

        urls = tuple(base_urls) if base_urls else settings.base_urls
        env_urls = os.environ.get("HYPERRESEARCH_LOCAL_BASE_URLS", "").strip()
        if env_urls and not base_urls:
            urls = tuple(u.strip() for u in env_urls.split(",") if u.strip())
        urls = tuple(u.rstrip("/") for u in urls if u.strip())
        if not urls:
            urls = LocalAISettings().base_urls

        default_model = model or os.environ.get("HYPERRESEARCH_LOCAL_MODEL") or settings.default_model
        embed_model = (
            embedding_model
            or os.environ.get("HYPERRESEARCH_LOCAL_EMBED_MODEL")
            or (vault_cfg.embeddings.model if vault_cfg.embeddings.provider == "local" else "")
            or settings.embedding_model
        )

        models = {**DEFAULT_ROLE_MODELS, **settings.models}
        if model or os.environ.get("HYPERRESEARCH_LOCAL_MODEL"):
            models = {role: default_model for role in ROLES}

        key = os.environ.get(settings.api_key_env, "").strip() or None
        local_only = local_only_enabled(settings)
        effective = replace(
            settings,
            base_urls=urls,
            default_model=default_model,
            embedding_model=embed_model,
            local_only=local_only,
        )
        errors = tuple(check_config(effective))
        if enforce and errors:
            from hyperresearch.local.guard import LocalOnlyError

            raise LocalOnlyError("local-only policy violation: " + "; ".join(errors))
        return cls(
            settings=effective,
            base_urls=urls,
            models=models,
            embedding_model=embed_model,
            api_key=key,
            local_only=local_only,
            policy_errors=errors,
        )

    @classmethod
    def from_env(cls, **kwargs) -> ResolvedLocalConfig:
        return cls.load(None, **kwargs)
