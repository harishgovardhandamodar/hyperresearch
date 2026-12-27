"""Local-AI pipeline profiles (register on demand, never alter upstream defaults).

The upstream built-in profiles assume hosted frontier models and 55-130
sources. These gears keep the identical 16-step V8 architecture and ship gate
but size the envelopes for local fox-services / vLLM inference on axiom-dgx
and axiom-01-dgx.

Defined separately from `core.profiles.BUILTIN_PROFILES` so upstream's profile
list and gear tests stay intact. `register_local_profiles()` merges them into
the runtime registry when a `local` command runs, and `local install` writes
them as `[profile.*]` overlays into `.hyperresearch/config.toml` so plain
`hpr run finish` resolves them in any later process too.
"""

from __future__ import annotations

from pathlib import Path

from hyperresearch.core import profiles as core_profiles

_LOCAL_MODEL_MAP: dict[str, str] = {
    role: "qwen4:35b-a3b-q4_K_M"
    for role in (
        "fetcher", "source_analyst", "loci_analyst", "depth_investigator",
        "corpus_critic", "cite_checker", "browser_fetcher", "draft_orchestrator",
        "synthesizer", "critics", "patcher", "polish_auditor",
        "readability_recommender",
    )
}

_LOCAL: dict = {
    **core_profiles.BUILTIN_PROFILES["full"],
    "name": "local",
    "description": (
        "Full 16-step pipeline sized for local fox-services / vLLM inference "
        "— ~20-35 sources, triple draft, full critic suite."
    ),
    "source_min": 18,
    "source_target": (20, 35),
    "planned_searches": (8, 16),
    "candidate_urls": (25, 45),
    "deduped_urls": (20, 35),
    "batch_size": (5, 8),
    "batch_count": (3, 5),
    "waves": (1, 2),
    "wave1_fetchers": (6, 10),
    "wave2_fetchers": (2, 4),
    "wave3_fetchers": (1, 3),
    "adversarial_searches_min": 2,
    "source_analyst_cap": 3,
    "fetcher_chase": (2, 4),
    "fetcher_chase_cap": 4,
    "loci_analysts": 2,
    "loci_max": 4,
    "depth_budget_total": 16,
    "depth_budget_brackets": ((20, 6), (10, 4), (0, 2)),
    "investigator_max": 4,
    "depth_default_budget": 4,
    "comparisons_tensions": (2, 3),
    "source_tensions": (2, 4),
    "tension_survey": (8, 12),
    "tension_full_reads": (4, 6),
    "corpus_critic_gaps": (2, 4),
    "corpus_critic_fetchers": (1, 2),
    "claims_cap": (30, 50),
    "claims_min": 12,
    "draft_count": 3,
    "single_draft_reads": (5, 9),
    "must_read": {"argumentative": (12, 20), "structured": (10, 16), "short": (6, 10)},
    "word_targets": {
        "short": (400, 1800),
        "structured": (1200, 3500),
        "argumentative": (2500, 6000),
    },
    "char_targets_no_word_boundary": {
        "short": (1200, 5400),
        "structured": (3600, 10500),
        "argumentative": (7500, 18000),
    },
    "citation_density_min": 6.0,
    "citation_totals": {
        "argumentative": (25, 65),
        "structured": (14, 35),
        "short": (6, 18),
    },
    "critic_finding_caps": {"dialectic": 6, "depth": 6, "width": 6, "instruction": 8},
    "gap_fetch_cap": 3,
    "gap_fetch_fetchers": (1, 2),
    "readability_rec_cap": 20,
    "time_estimate": "~20-45 min on local DGX hardware",
    "models": _LOCAL_MODEL_MAP,
    "codex_models": _LOCAL_MODEL_MAP,
}

LOCAL_LIGHT: dict = {
    **_LOCAL,
    "name": "local-light",
    "description": "Fast local-only bounded answers — 5 steps, single draft, 8-18 sources, no critics.",
    "steps": (1, 2, 10, 15, 16),
    "source_min": 6,
    "source_target": (8, 18),
    "planned_searches": (4, 8),
    "candidate_urls": (10, 24),
    "deduped_urls": (8, 18),
    "batch_count": (2, 3),
    "waves": (1, 1),
    "wave1_fetchers": (4, 6),
    "utility_scoring": False,
    "draft_count": 1,
    "time_estimate": "~5-15 min on local DGX hardware",
}

LOCAL_PREMIER: dict = {
    **_LOCAL,
    "name": "local-premier",
    "description": "Deeper local-only run — 35-60 sources, wider depth and critic budgets.",
    "source_min": 30,
    "source_target": (35, 60),
    "planned_searches": (12, 24),
    "candidate_urls": (45, 80),
    "deduped_urls": (35, 60),
    "batch_count": (5, 8),
    "wave1_fetchers": (10, 14),
    "loci_max": 6,
    "depth_budget_total": 30,
    "investigator_max": 6,
    "must_read": {"argumentative": (18, 28), "structured": (14, 22), "short": (8, 12)},
    "word_targets": {
        "short": (500, 2200),
        "structured": (1800, 5000),
        "argumentative": (3500, 8000),
    },
    "char_targets_no_word_boundary": {
        "short": (1500, 6600),
        "structured": (5400, 15000),
        "argumentative": (10500, 24000),
    },
    "citation_totals": {"argumentative": (35, 90), "structured": (20, 50), "short": (8, 20)},
    "time_estimate": "~45-90 min on local DGX hardware",
}

LOCAL_PROFILES: dict[str, dict] = {
    "local-light": LOCAL_LIGHT,
    "local": _LOCAL,
    "local-premier": LOCAL_PREMIER,
}


def register_local_profiles() -> None:
    """Make local gears visible to `resolve_profile` in this process."""
    core_profiles.BUILTIN_PROFILES.update(LOCAL_PROFILES)


def ensure_local_profiles_in_config(config_path: Path) -> bool:
    """Persist `[profile.local*]` overlays into a vault config.toml.

    Returns True if the file was modified. This lets plain `hpr run finish`
    resolve local profiles in a fresh process without importing the local
    package. Existing user overlays for the same names are never overwritten.
    """
    import tomllib

    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        with open(config_path, "rb") as f:
            existing = tomllib.load(f)
    else:
        existing = {}
    overlays = existing.get("profile", {})
    missing = [name for name in LOCAL_PROFILES if name not in overlays]
    if not missing:
        return False

    from hyperresearch.core.config import VaultConfig

    cfg = VaultConfig.load(config_path)
    for name in missing:
        cfg.profile_overlays[name] = dict(LOCAL_PROFILES[name])
    cfg.save(config_path)
    return True
