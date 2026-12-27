"""
title: fox-hyperresearch
author: fox
author_url: https://github.com/harishgovardhandamodar/hyperresearch
version: 0.2.0
description: Start and inspect local-AI hyperresearch runs from OpenWebUI chat.
licence: MIT
"""

# OpenWebUI custom Tool. Provisioned automatically by dashboard/provision.py
# (see docker-compose.yml); manual import is Workspace -> Tools -> Create
# Tool -> paste this file. Enable it in chat with the "+" tools toggle, or
# via the "fox-hyperresearch" workspace model preset.
#
# It calls the hyperresearch-api service (see dashboard/docker-compose.yml),
# which executes the local-only `hpr local` pipeline against the configured
# fox-services/vLLM gateways. No cloud AI is involved on either hop.
# The API base URL comes from the HYPERRESEARCH_API_URL environment variable
# of the OpenWebUI container (compose sets http://hyperresearch-api:8000).
#
# OpenWebUI requires tool methods to be `async def` (utils.plugin
# require_async_methods); the blocking stdlib HTTP calls run in a thread.

import asyncio
import json
import os
import urllib.error
import urllib.request

_API_URL = os.environ.get("HYPERRESEARCH_API_URL", "http://hyperresearch-api:8000").rstrip("/")
_REPORT_CHAR_LIMIT = 30_000


def _request_sync(method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> dict | list:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{_API_URL}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        return {"error": f"HTTP {exc.code} from hyperresearch-api", "detail": detail}
    except Exception as exc:  # network down etc. — surface it to the model, don't crash chat
        return {"error": f"hyperresearch-api unreachable at {_API_URL}: {exc}"}


def _report_text_sync(vault_tag: str) -> str:
    req = urllib.request.Request(f"{_API_URL}/runs/{vault_tag}/report", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            text = resp.read().decode()
    except urllib.error.HTTPError as exc:
        return json.dumps({"error": f"HTTP {exc.code}: no report for {vault_tag} (run not finished?)"})
    except Exception as exc:
        return json.dumps({"error": f"hyperresearch-api unreachable: {exc}"})
    if len(text) > _REPORT_CHAR_LIMIT:
        text = text[:_REPORT_CHAR_LIMIT] + "\n\n[truncated — fetch the full report from the vault file]"
    return text


async def _request(method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> dict | list:
    return await asyncio.to_thread(_request_sync, method, path, body, timeout)


class Tools:
    def __init__(self):
        self.citations = True

    async def start_research(
        self,
        query: str,
        profile: str = "local",
        max_sources: int = 0,
        tier: str = "",
    ) -> str:
        """
        Start a hyperresearch deep-research run on the local LLM gateway.
        Runs take 5-45 minutes in the background; poll get_run_status, then
        fetch get_run_report when status is "done".

        :param query: The exact research question (used verbatim, do not paraphrase).
        :param profile: Pipeline size: "local-light" (fast, single draft),
            "local" (full 16-step pipeline, default), or "local-premier" (largest).
        :param max_sources: Optional ceiling on fetched sources (0 = profile default).
        :param tier: Optional forced tier: "light" or "full" (empty = auto-classified).
        :return: JSON with the run's vault_tag.
        """
        body: dict = {"query": query, "profile": profile or "local"}
        if max_sources and int(max_sources) > 0:
            body["max_sources"] = int(max_sources)
        if tier in ("light", "full"):
            body["tier"] = tier
        return json.dumps(await _request("POST", "/runs", body))

    async def get_run_status(self, vault_tag: str) -> str:
        """
        Get the status of a hyperresearch run: manifest step progress,
        live in-memory state, and whether the final report exists.

        :param vault_tag: The run tag returned by start_research.
        :return: JSON run status.
        """
        return json.dumps(await _request("GET", f"/runs/{vault_tag}"))

    async def list_runs(self, limit: int = 10) -> str:
        """
        List recent hyperresearch runs in the vault (newest first).

        :param limit: Maximum number of runs to return.
        :return: JSON list of runs with status and report availability.
        """
        runs = await _request("GET", "/runs")
        if isinstance(runs, list):
            runs = runs[: max(1, int(limit or 10))]
        return json.dumps(runs)

    async def get_run_report(self, vault_tag: str) -> str:
        """
        Fetch the finished Markdown report for a completed run.

        :param vault_tag: The run tag returned by start_research.
        :return: The report Markdown (truncated if very long).
        """
        return await asyncio.to_thread(_report_text_sync, vault_tag)

    async def resume_research(self, vault_tag: str) -> str:
        """
        Resume a failed or interrupted hyperresearch run from its last
        completed step (finished steps are skipped via their artifacts).

        :param vault_tag: The run tag to resume.
        :return: JSON acknowledgement with status "running".
        """
        return json.dumps(await _request("POST", f"/runs/{vault_tag}/resume", {}))

    async def verify_run(self, vault_tag: str) -> str:
        """
        Run the upstream ship gate (`verify_run`) on a finished run:
        headings, length, citation density, quote integrity, artifacts,
        cite-check resolution.

        :param vault_tag: The run tag to verify.
        :return: JSON with passed=true/false and per-check details.
        """
        return json.dumps(await _request("GET", f"/runs/{vault_tag}/verify"))

    async def research_doctor(self) -> str:
        """
        Probe the local inference gateways: reachability, chat model,
        embeddings, and the local-only policy state. Takes up to a minute.

        :return: JSON doctor report.
        """
        return json.dumps(await _request("GET", "/doctor", timeout=300.0))
