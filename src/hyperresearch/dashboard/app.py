"""HTTP API service backing the OpenWebUI dashboard.

Run with the `[dashboard]` extra installed:

    uvicorn hyperresearch.dashboard.app:app --host 0.0.0.0 --port 8000

Endpoints (JSON unless noted):

- ``GET  /``                    service info
- ``GET  /health``              liveness + vault + active runs
- ``GET  /doctor``              gateway/model/embedding probes (local-only)
- ``POST /runs``                start a run in the background (202)
- ``GET  /runs``                list runs from the vault manifest dir
- ``GET  /runs/{tag}``          one run: manifest + in-memory state
- ``GET  /runs/{tag}/events``   tail of ``events.jsonl``
- ``GET  /runs/{tag}/report``   finished report (Markdown, text/plain)
- ``POST /runs/{tag}/resume``   resume an interrupted/failed run (202)
- ``GET  /runs/{tag}/verify``   upstream ship-gate verdict (`verify_run`)

Only one pipeline run executes at a time (the local gateway serialises
inference anyway); concurrent starts get HTTP 409. All inference stays
local-only: runs go through `LocalPipeline`/`LocalLLMClient`, which enforce
the `[local_ai]` guard before any request is sent.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,80}$")
_LOCAL_PROFILES = ("local-light", "local", "local-premier")

# A pipeline runner: (query, vault_root, vault_tag, profile, tier,
# max_sources, resume, progress) -> small JSON-serialisable result dict.
PipelineRunner = Callable[..., dict[str, Any]]


class ActiveRunError(RuntimeError):
    """Another pipeline run is already executing in this process."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _default_runner(
    *,
    query: str,
    vault_root: Path,
    vault_tag: str | None,
    profile: str,
    tier: str | None,
    max_sources: int | None,
    resume: bool,
    progress: Callable[[str], None],
) -> dict[str, Any]:
    from hyperresearch.local.runner import LocalPipeline

    with LocalPipeline(
        query,
        vault_root=vault_root,
        vault_tag=vault_tag,
        profile=profile,
        tier=tier,
        max_sources=max_sources,
        resume=resume,
        progress=progress,
    ) as pipeline:
        result = pipeline.run()
    gate = result.get("gate") or {}
    verify = gate.get("verify") or {}
    return {
        "vault_tag": result.get("vault_tag"),
        "tier": result.get("tier"),
        "source_count": result.get("source_count"),
        "report_path": result.get("report_path"),
        "gate_passed": verify.get("passed", gate.get("passed")),
    }


def _query_from_run_dir(run_dir: Path) -> str:
    """Recover the canonical query from a run's `query.md` (frontmatter stripped)."""
    path = run_dir / "query.md"
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2].strip()
    return text


class DashboardService:
    """Vault-bound service: run lifecycle + read models over the run manifests."""

    def __init__(self, vault_root: str | Path, *, runner: PipelineRunner | None = None) -> None:
        self.vault_root = Path(vault_root).expanduser().resolve()
        self.runner: PipelineRunner = runner or _default_runner
        self._lock = threading.Lock()
        self._active: dict[str, dict[str, Any]] = {}
        self._state: dict[str, dict[str, Any]] = {}

    # -- vault helpers -----------------------------------------------------

    def _existing_vault(self):
        from hyperresearch.core.vault import HYPERRESEARCH_DIR, Vault

        if (self.vault_root / HYPERRESEARCH_DIR).is_dir():
            return Vault(self.vault_root)
        return None

    def _require_vault(self):
        vault = self._existing_vault()
        if vault is None:
            raise HTTPException(404, f"no hyperresearch vault at {self.vault_root} (start a run first)")
        return vault

    @staticmethod
    def _check_tag(vault_tag: str) -> str:
        if not _TAG_RE.match(vault_tag or ""):
            raise HTTPException(400, f"invalid vault_tag: {vault_tag!r}")
        return vault_tag

    def _resolved_config(self):
        from hyperresearch.local.config import ResolvedLocalConfig

        vault = self._existing_vault()
        config_path = vault.config_path if vault is not None else None
        return ResolvedLocalConfig.load(config_path, enforce=False)

    # -- run lifecycle ------------------------------------------------------

    def _mint_tag(self, query: str) -> str:
        from hyperresearch.models.note import slugify

        slug = slugify(query)[:45].strip("-") or "local-research"
        runs_dir = self.vault_root / "research" / "runs"
        taken = {p.name for p in runs_dir.iterdir()} if runs_dir.is_dir() else set()
        for _ in range(100):
            candidate = f"{slug}-{secrets.token_hex(3)}"
            if candidate not in taken:
                return candidate
        return f"{slug}-{secrets.token_hex(6)}"

    def active_tags(self) -> list[str]:
        with self._lock:
            return list(self._active)

    def start(
        self,
        *,
        query: str,
        profile: str = "local",
        tier: str | None = None,
        max_sources: int | None = None,
        vault_tag: str | None = None,
        resume: bool = False,
        resume_tag: str | None = None,
    ) -> str:
        with self._lock:
            if self._active:
                active = next(iter(self._active))
                raise ActiveRunError(f"run {active} is already in progress")
            tag = resume_tag or vault_tag or self._mint_tag(query)
            self._check_tag(tag)
            info = {
                "vault_tag": tag,
                "query": query,
                "profile": profile,
                "tier": tier,
                "max_sources": max_sources,
                "resume": resume,
                "status": "running",
                "started_at": _now(),
                "error": None,
                "result": None,
                "log": [],
            }
            self._active[tag] = info
            self._state[tag] = info

        def progress(msg: str) -> None:
            with self._lock:
                log = info["log"]
                log.append(msg)
                del log[:-200]

        thread = threading.Thread(
            target=self._execute,
            args=(tag, query, profile, tier, max_sources, resume, progress),
            name=f"hyperresearch-{tag}",
            daemon=True,
        )
        thread.start()
        return tag

    def _execute(self, tag, query, profile, tier, max_sources, resume, progress) -> None:
        try:
            result = self.runner(
                query=query,
                vault_root=self.vault_root,
                vault_tag=tag,
                profile=profile,
                tier=tier,
                max_sources=max_sources,
                resume=resume,
                progress=progress,
            )
            with self._lock:
                info = self._state.get(tag, {})
                info["status"] = "done"
                info["result"] = result
                info["finished_at"] = _now()
        except Exception as exc:  # surfaced via GET /runs/{tag}; manifest records "failed" too
            with self._lock:
                info = self._state.get(tag, {})
                info["status"] = "failed"
                info["error"] = str(exc)[:1000]
                info["finished_at"] = _now()
        finally:
            with self._lock:
                self._active.pop(tag, None)

    def resume_run(self, vault_tag: str) -> str:
        vault = self._require_vault()
        self._check_tag(vault_tag)
        run_dir = vault.run_dir(vault_tag)
        if not run_dir.is_dir():
            raise HTTPException(404, f"unknown run: {vault_tag}")
        query = _query_from_run_dir(run_dir)
        if not query:
            raise HTTPException(404, f"run {vault_tag} has no recoverable query (missing query.md)")
        from hyperresearch.core.runs import load_manifest

        manifest = load_manifest(vault, vault_tag)
        profile = manifest.get("profile")
        if profile not in _LOCAL_PROFILES:
            profile = "local"
        return self.start(query=query, profile=profile, vault_tag=vault_tag, resume=True)

    # -- read models --------------------------------------------------------

    def list_runs(self) -> list[dict[str, Any]]:
        vault = self._existing_vault()
        if vault is None:
            return []
        from hyperresearch.core.runs import list_runs as _list_runs

        runs = _list_runs(vault)
        with self._lock:
            state = {tag: dict(info) for tag, info in self._state.items()}
        out: list[dict[str, Any]] = []
        for manifest in runs:
            tag = manifest.get("vault_tag", "")
            entry = dict(manifest)
            entry["report_exists"] = (vault.notes_dir / f"final_report_{tag}.md").exists()
            live = state.get(tag)
            if live:
                entry["live_status"] = live["status"]
                entry["live_error"] = live.get("error")
            out.append(entry)
        return out

    def get_run(self, vault_tag: str) -> dict[str, Any]:
        vault = self._require_vault()
        self._check_tag(vault_tag)
        from hyperresearch.core.runs import load_manifest

        try:
            manifest = load_manifest(vault, vault_tag)
        except Exception as exc:
            raise HTTPException(404, f"unknown run: {vault_tag}") from exc
        with self._lock:
            live = dict(self._state.get(vault_tag, {}))
        live.pop("log", None)
        return {
            "vault_tag": vault_tag,
            "manifest": manifest,
            "query": _query_from_run_dir(vault.run_dir(vault_tag)),
            "live": live or None,
            "report_exists": (vault.notes_dir / f"final_report_{vault_tag}.md").exists(),
            "run_dir": str(vault.run_dir(vault_tag)),
        }

    def events(self, vault_tag: str, tail: int) -> list[dict[str, Any]]:
        vault = self._require_vault()
        self._check_tag(vault_tag)
        path = vault.run_dir(vault_tag) / "events.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[-max(1, min(tail, 500)):]
        out: list[dict[str, Any]] = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"raw": line})
        return out

    def report_text(self, vault_tag: str) -> str:
        vault = self._require_vault()
        self._check_tag(vault_tag)
        path = vault.notes_dir / f"final_report_{vault_tag}.md"
        if not path.exists():
            raise HTTPException(404, f"no finished report for run {vault_tag}")
        return path.read_text(encoding="utf-8")

    def verify(self, vault_tag: str) -> dict[str, Any]:
        vault = self._require_vault()
        self._check_tag(vault_tag)
        from hyperresearch.core.runs import verify_run

        return {"vault_tag": vault_tag, **verify_run(vault, vault_tag)}

    def doctor(self) -> dict[str, Any]:
        from hyperresearch.local.client import LocalLLMClient
        from hyperresearch.local.guard import LocalOnlyError

        try:
            resolved = self._resolved_config()
            import hyperresearch.local.guard as guard

            guard.assert_local_url(resolved.base_urls[0], resolved.settings)
        except LocalOnlyError as exc:
            return {"ok": False, "error": str(exc)}
        report: dict[str, Any] = {
            "local_only": resolved.local_only,
            "base_urls": list(resolved.base_urls),
            "default_model": resolved.settings.default_model,
            "embedding_model": resolved.embedding_model,
            "endpoints": {},
            "chat": {},
            "embeddings": {},
        }
        with LocalLLMClient(resolved) as client:
            for url, ids in client.models().items():
                report["endpoints"][url] = {
                    "reachable": bool(ids),
                    "model_count": len(ids),
                    "model_available": resolved.settings.default_model in ids,
                }
            try:
                res = client.chat(
                    [{"role": "user", "content": "Reply with the single word: ok"}],
                    role="general",
                    max_tokens=128,
                )
                report["chat"] = {"ok": bool(res.content), "model": res.model, "base_url": res.base_url}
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
        report["ok"] = bool(
            report["chat"].get("ok")
            and report["embeddings"].get("ok")
            and any(e["reachable"] for e in report["endpoints"].values())
        )
        return report


class StartRunRequest(BaseModel):
    query: str = Field(min_length=1, description="Canonical research question (never paraphrased)")
    profile: str = Field(default="local", description="local-light | local | local-premier")
    tier: str | None = Field(default=None, description="'light' or 'full' to force the tier")
    max_sources: int | None = Field(default=None, ge=1, le=500)
    vault_tag: str | None = Field(default=None, description="Explicit run tag (minted automatically if omitted)")


def create_app(
    vault_root: str | Path | None = None,
    *,
    runner: PipelineRunner | None = None,
) -> FastAPI:
    root = vault_root or os.environ.get("HYPERRESEARCH_VAULT", "/vault")
    service = DashboardService(root, runner=runner)
    application = FastAPI(title="fox-hyperresearch dashboard API", version="0.1.0")
    application.state.service = service

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Branded pipeline dashboard (ASK/PLAN/GATHER/VERIFY/REPORT + terminal)."""
        if not _STATIC_INDEX.exists():
            raise HTTPException(500, f"dashboard UI missing at {_STATIC_INDEX}")
        return FileResponse(_STATIC_INDEX, media_type="text/html")

    @application.get("/info")
    def info() -> dict[str, Any]:
        return {
            "service": "fox-hyperresearch dashboard API",
            "vault": str(service.vault_root),
            "endpoints": [
                "GET /", "GET /health", "GET /doctor", "POST /runs", "GET /runs",
                "GET /runs/{tag}", "GET /runs/{tag}/events", "GET /runs/{tag}/report",
                "POST /runs/{tag}/resume", "GET /runs/{tag}/verify",
            ],
        }

    @application.get("/health")
    def health() -> dict[str, Any]:
        resolved = service._resolved_config()
        return {
            "ok": True,
            "service": "hyperresearch-dashboard",
            "vault": str(service.vault_root),
            "vault_exists": service._existing_vault() is not None,
            "active_runs": service.active_tags(),
            "local_only": resolved.local_only,
            "base_urls": list(resolved.base_urls),
            "default_model": resolved.settings.default_model,
        }

    @application.get("/doctor")
    def doctor() -> dict[str, Any]:
        return service.doctor()

    @application.post("/runs", status_code=202)
    def start_run(request: StartRunRequest) -> dict[str, Any]:
        if request.profile not in _LOCAL_PROFILES:
            raise HTTPException(400, f"unknown local profile: {request.profile!r} (use {_LOCAL_PROFILES})")
        if request.tier not in (None, "light", "full"):
            raise HTTPException(400, f"tier must be 'light' or 'full', got {request.tier!r}")
        try:
            tag = service.start(
                query=request.query.strip(),
                profile=request.profile,
                tier=request.tier,
                max_sources=request.max_sources,
                vault_tag=request.vault_tag,
            )
        except ActiveRunError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"vault_tag": tag, "status": "running", "started_at": _now()}

    @application.get("/runs")
    def list_runs() -> list[dict[str, Any]]:
        return service.list_runs()

    @application.get("/runs/{vault_tag}")
    def get_run(vault_tag: str) -> dict[str, Any]:
        return service.get_run(vault_tag)

    @application.get("/runs/{vault_tag}/events")
    def get_events(vault_tag: str, tail: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return service.events(vault_tag, tail)

    @application.get("/runs/{vault_tag}/report")
    def get_report(vault_tag: str) -> PlainTextResponse:
        return PlainTextResponse(service.report_text(vault_tag), media_type="text/markdown")

    @application.post("/runs/{vault_tag}/resume", status_code=202)
    def resume_run(vault_tag: str) -> dict[str, Any]:
        try:
            tag = service.resume_run(vault_tag)
        except ActiveRunError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"vault_tag": tag, "status": "running", "resumed": True, "started_at": _now()}

    @application.get("/runs/{vault_tag}/verify")
    def verify_run_endpoint(vault_tag: str) -> dict[str, Any]:
        return service.verify(vault_tag)

    return application


app = create_app()
