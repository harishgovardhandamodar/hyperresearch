"""Local-only enforcement — keep every inference call on local nodes.

This is a policy layer, not a hint. With `local_only = true` (the default in
`[local_ai]`), it refuses:

  * base URLs whose hostname is not in the local allowlist (axiom-dgx,
    axiom-01-dgx, localhost, 127.0.0.1, or user-added private hosts),
  * hosted model IDs (claude-*, gpt-*, gemini-*, *:cloud, voyage-*, ...),
  * hosted AI web/search providers (Exa, Tavily, Firecrawl, ...).

Public, non-AI research APIs (OpenAlex, Crossref, SEC EDGAR, ClinicalTrials,
FRED, direct HTML/PDF fetching) remain available so the pipeline can still
gather evidence. No LLM or embedding request ever leaves the local nodes.
"""

from __future__ import annotations

import os
import re
from urllib.parse import urlparse

from hyperresearch.core.config import LocalAISettings

LOCAL_ONLY_ENV = "HYPERRESEARCH_LOCAL_ONLY"

DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = (
    "axiom-dgx", "axiom-dgx.home",
    "axiom-01-dgx", "axiom-01-dgx.home",
    "fox-services",
    "localhost", "127.0.0.1", "::1",
)

# Hosted AI web providers. These call a third-party API that performs its own
# hosted AI ranking/extraction — blocked in local-only mode.
CLOUD_WEB_PROVIDERS: frozenset[str] = frozenset({
    "exa", "tavily", "firecrawl", "parallel", "webrouter",
    "serply", "keenable", "specstream", "sofya", "outcrawl",
})

# Local, non-AI web providers allowed in local-only mode.
LOCAL_WEB_PROVIDERS: frozenset[str] = frozenset({"builtin", "crawl4ai"})

# Hosted model identifiers that must never be sent to (or requested from) a
# local endpoint. Matching is case-insensitive on the bare model name.
_CLOUD_MODEL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^claude",
        r"^anthropic[/-]",
        r"^gpt[-_]",
        r"^openai[/-]",
        r"^o[134](?:[-_.]|$)",
        r"^gemini",
        r"^grok",
        r"^mistral-(?:large|medium|small)",
        r"^voyage[-_]",
        r"^text-embedding-3",
        r"^text-embedding-ada",
        r":cloud$",
        r"(?:^|[-_/])cloud$",
    )
)


class LocalOnlyError(ValueError):
    """Raised when a cloud AI endpoint, model or provider is requested."""


def local_only_enabled(settings: LocalAISettings | None = None) -> bool:
    """`[local_ai] local_only`, with an env override for ad-hoc CLI runs."""
    env = os.environ.get(LOCAL_ONLY_ENV, "").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    return True if settings is None else settings.local_only


def local_only_active() -> bool:
    """Is local-only mode active for plain upstream commands in this process?

    `hpr local ...` sets `HYPERRESEARCH_LOCAL_ONLY=1` for every subcommand it
    runs; users can also export it for plain `hpr fetch` / `hpr embed sync`.
    Env override `0` disables enforcement explicitly.
    """
    env = os.environ.get(LOCAL_ONLY_ENV, "").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    return False


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def is_local_url(url: str, allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS) -> bool:
    """True when `url` targets an explicitly allowed local host over plain HTTP(S)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    allowed = {h.lower() for h in (*DEFAULT_ALLOWED_HOSTS, *allowed_hosts)}
    return host in allowed


def assert_local_url(url: str, settings: LocalAISettings | None = None) -> str:
    if not local_only_enabled(settings):
        return url
    allowed = DEFAULT_ALLOWED_HOSTS if settings is None else settings.allowed_hosts
    if not is_local_url(url, allowed):
        raise LocalOnlyError(
            f"local-only mode: refused non-local inference URL {url!r}. "
            f"Allowed hosts: {', '.join(sorted(set((*DEFAULT_ALLOWED_HOSTS, *allowed))))}. "
            "Set [local_ai] local_only = false to override."
        )
    return url


def is_cloud_model(model: str) -> bool:
    name = model.strip().split("/")[-1]
    return any(p.search(name) for p in _CLOUD_MODEL_PATTERNS)


def assert_local_model(model: str, settings: LocalAISettings | None = None) -> str:
    if not local_only_enabled(settings):
        return model
    if is_cloud_model(model):
        raise LocalOnlyError(
            f"local-only mode: refused cloud model ID {model!r}. "
            "Use a model hosted on axiom-dgx / axiom-01-dgx, or set "
            "[local_ai] local_only = false."
        )
    return model


def assert_local_web_provider(name: str, settings: LocalAISettings | None = None) -> str:
    if name in LOCAL_WEB_PROVIDERS:
        return name
    if local_only_enabled(settings) and (settings is None or not settings.allow_cloud_providers):
        raise LocalOnlyError(
            f"local-only mode: web provider {name!r} uses a hosted AI service. "
            f"Allowed web providers: {', '.join(sorted(LOCAL_WEB_PROVIDERS))}. "
            "Public scholarly APIs (hpr scholar) and direct fetch remain available."
        )
    return name


def check_config(settings: LocalAISettings) -> list[str]:
    """Validate a [local_ai] configuration; return a list of policy errors."""
    errors: list[str] = []
    if not settings.base_urls:
        errors.append("[local_ai] base_urls is empty")
    for url in settings.base_urls:
        try:
            assert_local_url(url, settings)
        except LocalOnlyError as exc:
            errors.append(str(exc))
    if settings.local_only:
        if is_cloud_model(settings.default_model):
            errors.append(f"default_model {settings.default_model!r} looks like a hosted model")
        if is_cloud_model(settings.embedding_model):
            errors.append(f"embedding_model {settings.embedding_model!r} looks like a hosted model")
        for role, model in settings.models.items():
            if is_cloud_model(model):
                errors.append(f"models.{role} = {model!r} looks like a hosted model")
    return errors
