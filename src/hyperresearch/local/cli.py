"""CLI for the local-AI-only engine (`hyperresearch local ...` / `hpr local ...`)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from hyperresearch.cli._output import console, output
from hyperresearch.models.output import error, success

app = typer.Typer(name="local", help="Local-AI-only research on fox-services / vLLM gateways.")


@app.callback()
def _local_policy() -> None:
    """Enforce local-only policy for every `hpr local` subcommand."""
    import os

    from hyperresearch.local.guard import LOCAL_ONLY_ENV

    if os.environ.get(LOCAL_ONLY_ENV, "").strip().lower() not in ("0", "false", "no"):
        os.environ[LOCAL_ONLY_ENV] = "1"


def _emit(data: dict, json_output: bool, vault: str | None = None) -> None:
    if json_output:
        output(success(data, vault=vault) if vault else success(data), json_mode=True)
    else:
        console.print_json(json.dumps(data, indent=2, default=str))


def _fail(msg: str, json_output: bool, code: str = "LOCAL_ERROR") -> None:
    if json_output:
        output(error(msg, code), json_mode=True)
    else:
        console.print(f"[red]Error:[/] {msg}")
    raise typer.Exit(1)


@app.command("init")
def local_init(
    path: Path = typer.Argument(Path("."), help="Directory to initialize as a local-only vault"),
    name: str = typer.Option("Local Research Base", "--name", help="Vault name"),
    profile: str = typer.Option("local", "--profile", help="Default local pipeline profile"),
    json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
) -> None:
    """Initialize a vault preconfigured for local-only inference and public sources."""
    from dataclasses import replace

    from hyperresearch.core.vault import Vault, VaultError
    from hyperresearch.local.config import ResolvedLocalConfig
    from hyperresearch.local.profiles import ensure_local_profiles_in_config

    root = path.resolve()
    try:
        vault = Vault.init(root, name=name, platforms=())
    except VaultError as exc:
        _fail(str(exc), json_output, "VAULT_ERROR")

    cfg = replace(
        vault.config,
        web_provider="builtin",
        pipeline_profile=profile,
        embeddings=replace(vault.config.embeddings, provider="local", model="nomic-embed-text:latest"),
    )
    cfg.save(vault.config_path)
    ensure_local_profiles_in_config(vault.config_path)
    resolved = ResolvedLocalConfig.load(vault.config_path)
    _emit(
        {
            "vault": str(root),
            "config": str(vault.config_path),
            "profile": profile,
            "base_urls": list(resolved.base_urls),
            "default_model": resolved.settings.default_model,
            "embedding_model": resolved.embedding_model,
            "local_only": resolved.local_only,
        },
        json_output,
        vault=str(root),
    )


@app.command("config")
def local_config(
    config: Path | None = typer.Option(None, "--config", help="Vault config.toml"),
    base_url: list[str] | None = typer.Option(None, "--base-url", help="Override gateway URL (repeatable)"),
    model: str | None = typer.Option(None, "--model", help="Override default local model"),
    json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
) -> None:
    """Show effective local-inference settings and any policy violations."""
    from hyperresearch.local.config import ResolvedLocalConfig
    from hyperresearch.local.guard import LocalOnlyError

    try:
        resolved = ResolvedLocalConfig.load(config, base_urls=base_url, model=model, enforce=False)
    except LocalOnlyError as exc:
        _fail(str(exc), json_output, "POLICY_ERROR")
    _emit(
        {
            "enabled": resolved.settings.enabled,
            "local_only": resolved.local_only,
            "base_urls": list(resolved.base_urls),
            "default_model": resolved.settings.default_model,
            "embedding_model": resolved.embedding_model,
            "models": resolved.models,
            "timeout_s": resolved.settings.timeout_s,
            "max_retries": resolved.settings.max_retries,
            "concurrency": resolved.settings.concurrency,
            "temperature": resolved.settings.temperature,
            "max_tokens": resolved.settings.max_tokens,
            "policy_errors": list(resolved.policy_errors),
        },
        json_output,
    )
    if resolved.policy_errors and not json_output:
        console.print("[red]Policy violations:[/] " + "; ".join(resolved.policy_errors))


@app.command("doctor")
def local_doctor(
    config: Path | None = typer.Option(None, "--config", help="Vault config.toml"),
    base_url: list[str] | None = typer.Option(None, "--base-url", help="Override gateway URL (repeatable)"),
    model: str | None = typer.Option(None, "--model", help="Override default local model"),
    json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
) -> None:
    """Probe local gateways, models, chat/embeddings and public source access."""
    from hyperresearch.local.client import LocalLLMClient
    from hyperresearch.local.config import ResolvedLocalConfig
    from hyperresearch.local.guard import LocalOnlyError

    try:
        resolved = ResolvedLocalConfig.load(config, base_urls=base_url, model=model, enforce=True)
    except LocalOnlyError as exc:
        _fail(str(exc), json_output, "POLICY_ERROR")

    report: dict = {
        "local_only": resolved.local_only,
        "base_urls": list(resolved.base_urls),
        "endpoints": {},
        "chat": {},
        "embeddings": {},
        "public_sources": {},
    }
    with LocalLLMClient(resolved) as client:
        models = client.models()
        for url, ids in models.items():
            report["endpoints"][url] = {
                "reachable": bool(ids),
                "model_count": len(ids),
                "model_available": resolved.settings.default_model in ids,
            }
        try:
            res = client.chat(
                [{"role": "user", "content": "Reply with the single word: ok"}],
                role="general", max_tokens=128,
            )
            report["chat"] = {
                "ok": bool(res.content),
                "model": res.model,
                "base_url": res.base_url,
                "preview": res.content[:80],
            }
        except Exception as exc:
            report["chat"] = {"ok": False, "error": str(exc)[:300]}
        try:
            vecs = client.embed(["local inference check"])
            report["embeddings"] = {
                "ok": bool(vecs and vecs[0]),
                "model": resolved.embedding_model,
                "dimensions": len(vecs[0]) if vecs else 0,
            }
        except Exception as exc:
            report["embeddings"] = {"ok": False, "error": str(exc)[:300]}

    import httpx

    for label, url in (
        ("openalex", "https://api.openalex.org/works?search=test&per-page=1"),
        ("wikipedia", "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=test&format=json"),
    ):
        try:
            r = httpx.get(url, timeout=10, follow_redirects=True)
            report["public_sources"][label] = {"ok": r.status_code == 200, "status": r.status_code}
        except Exception as exc:
            report["public_sources"][label] = {"ok": False, "error": str(exc)[:120]}

    report["ok"] = (
        bool(report["chat"].get("ok"))
        and bool(report["embeddings"].get("ok"))
        and any(e["reachable"] for e in report["endpoints"].values())
    )
    _emit(report, json_output)
    if not report["ok"] and not json_output:
        raise typer.Exit(1)


@app.command("run")
def local_run(
    query: str = typer.Argument(..., help="Canonical research question (never paraphrased downstream)"),
    vault: Path | None = typer.Option(None, "--vault", help="Vault root directory (default: discover from cwd)"),
    tag: str | None = typer.Option(None, "--tag", help="Collision-safe vault_tag (minted automatically if omitted)"),
    profile: str = typer.Option("local", "--profile", help="Local pipeline profile: local-light | local | local-premier"),
    tier: str | None = typer.Option(None, "--tier", help="Force pipeline tier: light | full (default: classified at step 1)"),
    max_sources: int | None = typer.Option(None, "--max-sources", help="Ceiling on fetched source URLs"),
    base_url: list[str] | None = typer.Option(None, "--base-url", help="Override gateway URL (repeatable)"),
    model: str | None = typer.Option(None, "--model", help="Override default local model"),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Override local embedding model"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Bootstrap + plan queries only; no LLM steps or fetches"),
    resume: bool = typer.Option(False, "--resume", help="Skip steps already marked done in the manifest"),
    json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress progress messages"),
) -> None:
    """Run the full local-only research pipeline and finish at the ship gate."""
    from hyperresearch.local.config import ResolvedLocalConfig
    from hyperresearch.local.guard import LocalOnlyError
    from hyperresearch.local.runner import LocalPipeline, LocalPipelineError

    root = (vault or Path(".")).resolve()
    try:
        cfg = ResolvedLocalConfig.load(
            root / ".hyperresearch" / "config.toml",
            base_urls=base_url, model=model, embedding_model=embedding_model,
        )
    except LocalOnlyError as exc:
        _fail(str(exc), json_output, "POLICY_ERROR")

    progress = (lambda _msg: None) if quiet or json_output else (lambda msg: console.print(msg))

    try:
        with LocalPipeline(
            query,
            vault_root=root,
            vault_tag=tag,
            profile=profile,
            tier=tier,
            max_sources=max_sources,
            config=cfg,
            dry_run=dry_run,
            resume=resume,
            progress=progress,
        ) as pipeline:
            result = pipeline.run()
    except LocalPipelineError as exc:
        _fail(str(exc), json_output, "PIPELINE_ERROR")

    _emit(result, json_output, vault=result.get("vault"))
    if not result.get("gate", {}).get("verify", {}).get("passed", True):
        if not json_output:
            console.print("[yellow]Ship gate did not pass; inspect failed checks above.[/]")
        raise typer.Exit(2)


@app.command("status")
def local_status(
    vault_tag: str = typer.Argument(..., help="Run tag"),
    vault: Path | None = typer.Option(None, "--vault", help="Vault root directory"),
    verify: bool = typer.Option(False, "--verify", help="Run the ship-gate verification battery"),
    json_output: bool = typer.Option(False, "--json", "-j", help="JSON output"),
) -> None:
    """Show a local run's manifest and optionally its ship-gate checks."""
    from hyperresearch.core.runs import load_manifest, verify_run
    from hyperresearch.core.vault import Vault, VaultError

    try:
        v = Vault.discover() if vault is None else Vault(vault)
    except VaultError as exc:
        _fail(str(exc), json_output, "VAULT_ERROR")
    try:
        manifest = load_manifest(v, vault_tag)
    except Exception as exc:
        _fail(str(exc), json_output, "RUN_ERROR")
    data = {"vault_tag": vault_tag, "manifest": manifest}
    if verify:
        data["verify"] = verify_run(v, vault_tag)
    _emit(data, json_output, vault=str(v.root))


@app.command("profiles")
def local_profiles(json_output: bool = typer.Option(False, "--json", "-j", help="JSON output")) -> None:
    """List the local-AI pipeline profiles."""
    from hyperresearch.local.profiles import LOCAL_PROFILES

    data = {
        name: {
            "description": p["description"],
            "source_target": list(p["source_target"]),
            "steps": list(p["steps"]) if "steps" in p else list(range(1, 17)),
            "draft_count": p["draft_count"],
            "time_estimate": p["time_estimate"],
        }
        for name, p in LOCAL_PROFILES.items()
    }
    _emit(data, json_output)
