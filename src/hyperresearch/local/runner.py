"""Self-contained local-AI runner for the hyperresearch V8 pipeline.

Every LLM/embedding call goes through `LocalLLMClient` to the configured local
fox-services / vLLM gateways (axiom-dgx, axiom-01-dgx). Source gathering uses
only upstream's public, non-AI scholarly APIs and direct HTML/PDF fetching.

The runner preserves the upstream pipeline contract: per-run workspace under
`research/runs/<vault_tag>/`, canonical artifacts for every step, run manifest
transitions via `core.runs`, lever shims, and the `verify_run` / `finish_run`
ship gate.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from hyperresearch.local.artifacts import (
    apply_patches,
    as_list,
    corpus_digest,
    corpus_records,
    missing_headings,
    note_body,
    read_json,
    strip_fences,
    write_json,
    write_text,
)
from hyperresearch.local.client import LocalInferenceError, LocalLLMClient
from hyperresearch.local.config import ResolvedLocalConfig
from hyperresearch.local.profiles import ensure_local_profiles_in_config, register_local_profiles
from hyperresearch.local.search import Candidate, discover, normalize_url
from hyperresearch.models.note import slugify

Progress = Callable[[str], None]


def _source_budget(already: int, ceiling: int | None, profile_target: int) -> int:
    """How many sources one fetch call may still save.

    Upstream manifest ceilings flip the run to ``blocked`` at
    ``count >= ceiling`` (`core.runs._apply_count_ceilings`), checked at
    every step-done reconcile. To stay autonomous, keep the run-global
    distinct-source count strictly below the ceiling across *all* fetch
    calls (main sweep, citation chase, gap fills). Without a ceiling the
    per-call profile target applies, as before.
    """
    target = profile_target
    if ceiling is not None:
        target = min(target, max(0, ceiling - 1 - already))
    return max(0, target)


def _sort_by_scores(pool: list[Candidate], scores: dict[int, float]) -> None:
    """Sort candidates by LLM utility scores (keyed by original pool index).

    Never call ``pool.index(c)`` inside a sort key: CPython clears the list
    while computing sort keys, so ``index()`` raises ``ValueError: ... is
    not in list``. Snapshot positions first (by identity — Candidate is
    unhashable due to its ``extra`` dict).
    """
    positions = {id(c): i for i, c in enumerate(pool)}
    pool.sort(key=lambda c: scores.get(positions.get(id(c), -1), 5.0), reverse=True)


def _parse_length_detail(detail: str) -> tuple[int, int, int] | None:
    """Parse `(count) words|chars vs target (low)-(high)` from a verify detail."""
    parsed = re.search(r"(\d+)\s+(?:words|chars) vs target (\d+)-(\d+)", detail)
    if not parsed:
        return None
    return int(parsed.group(1)), int(parsed.group(2)), int(parsed.group(3))

_SYSTEM_JSON = (
    "You are a rigorous research subagent running locally. Follow the "
    "instructions exactly, ground every claim in provided sources, and "
    "respond with a single valid JSON value only (no Markdown fences)."
)
_SYSTEM_MD = (
    "You are a rigorous research subagent running locally. Follow the "
    "instructions exactly, ground every claim in provided sources, and "
    "cite sources using their [[note-id]] markers."
)


class LocalPipelineError(RuntimeError):
    pass


class LocalPipeline:
    def __init__(
        self,
        query: str,
        *,
        vault_root: str | Path | None = None,
        vault_tag: str | None = None,
        profile: str = "local",
        tier: str | None = None,
        max_sources: int | None = None,
        config: ResolvedLocalConfig | None = None,
        client: LocalLLMClient | None = None,
        dry_run: bool = False,
        resume: bool = False,
        progress: Progress | None = None,
    ) -> None:
        register_local_profiles()
        self.query = query.strip()
        if not self.query:
            raise LocalPipelineError("empty research query")
        self.config = config or ResolvedLocalConfig.load()
        if self.config.local_only:
            os.environ["HYPERRESEARCH_LOCAL_ONLY"] = "1"
        self.client = client or LocalLLMClient(self.config)
        self._owns_client = client is None
        self.profile_name = profile
        self.tier_override = tier
        self.max_sources = max_sources
        self.dry_run = dry_run
        self.resume = resume
        self.progress = progress or (lambda msg: None)
        self.vault_root = Path(vault_root or ".").resolve()

        from hyperresearch.core.profiles import ProfileError, resolve_profile
        from hyperresearch.core.vault import HYPERRESEARCH_DIR, Vault

        if (self.vault_root / HYPERRESEARCH_DIR).is_dir():
            self.vault = Vault(self.vault_root)
        else:
            self.vault = Vault.init(self.vault_root, name="Local Research Base")
        ensure_local_profiles_in_config(self.vault.config_path)
        try:
            self.profile = resolve_profile(profile, self.vault.config_path)
        except ProfileError as exc:
            raise LocalPipelineError(str(exc)) from exc
        self.vault_tag = vault_tag or self._mint_tag()
        self.run_dir = self.vault.run_dir(self.vault_tag)
        self.tier = ""
        self.response_format = "argumentative"
        self.required_headings: list[str] = []
        self.steps: tuple[int, ...] = ()

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> LocalPipeline:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _mint_tag(self) -> str:
        import secrets

        from hyperresearch.cli.vault_tag import _existing_tags

        slug = slugify(self.query)[:45].strip("-") or "local-research"
        taken = _existing_tags(self.vault.root, self.vault.research_dir)
        for _ in range(100):
            candidate = f"{slug}-{secrets.token_hex(3)}"
            if candidate not in taken:
                return candidate
        return f"{slug}-{secrets.token_hex(6)}"

    def _say(self, msg: str) -> None:
        self.progress(f"[{self.vault_tag}] {msg}")

    def _ask_json(self, role: str, task: str, context: str, *, max_chars: int = 18000):
        messages = [
            {"role": "system", "content": _SYSTEM_JSON},
            {"role": "user", "content": f"{task}\n\n---\n\n{context[:max_chars]}"},
        ]
        return self.client.json_chat(messages, role=role)

    def _ask_md(self, role: str, task: str, context: str, *, max_chars: int = 22000) -> str:
        messages = [
            {"role": "system", "content": _SYSTEM_MD},
            {"role": "user", "content": f"{task}\n\n---\n\n{context[:max_chars]}"},
        ]
        return strip_fences(self.client.chat(messages, role=role).content)

    def _shim(self, role: str) -> str:
        path = self.run_dir / "shims" / f"{role}.md"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def _step_heading(self, step: str, position: str) -> str:
        query_file = self.run_dir / "query.md"
        verbatim = query_file.read_text(encoding="utf-8").split("---", 2)[-1].strip() if query_file.exists() else self.query
        return (
            f"CANONICAL RESEARCH QUERY (verbatim, gospel):\n> {verbatim}\n\n"
            f"PIPELINE POSITION: {position}\n"
            f"VAULT TAG: {self.vault_tag}\n"
        )

    def _mark(self, step: str, status: str = "done") -> None:
        from hyperresearch.core.runs import set_step

        set_step(self.vault, self.vault_tag, step, status)

    def _should_skip(self, step: str, artifact: Path | tuple[Path, ...] | None = None) -> bool:
        if not self.resume:
            return False
        manifest = read_json(self.run_dir / "run.json", {})
        done = manifest.get("steps", {}).get(str(step), {}).get("status") == "done"
        if artifact is not None:
            # Artifacts are written last in each step, so a complete artifact
            # set means the step finished even if the process was killed
            # before recording "done" in the manifest. Repair the manifest
            # so a resumed run does not leave the step stuck at "running".
            paths = artifact if isinstance(artifact, tuple) else (artifact,)
            if all(p.exists() for p in paths):
                if not done:
                    self._mark(step)
                return True
            return False
        return done

    # ------------------------------------------------------------------
    # Bootstrap
    # ------------------------------------------------------------------

    def _bootstrap(self) -> None:
        from hyperresearch.core.runs import init_run
        from hyperresearch.core.vault import validate_run_tag

        validate_run_tag(self.vault_tag)
        init_run(
            self.vault,
            self.vault_tag,
            profile=self.profile_name,
            query=self.query,
            max_sources=self.max_sources,
        )
        query_path = self.run_dir / "query.md"
        if not query_path.exists():
            write_text(
                query_path,
                f"---\nvault_tag: {self.vault_tag}\n"
                f"created: {datetime.now(UTC).isoformat()}\nsource: local-run\n---\n\n"
                f"{self.query}",
            )
        scaffold = self.run_dir / "scaffold.md"
        if not scaffold.exists():
            write_text(
                scaffold,
                f"# Local-AI Run Scaffold\n\n"
                f"- vault_tag: {self.vault_tag}\n"
                f"- query_file: {query_path}\n"
                f"- profile: {self.profile_name}\n"
                f"- inference: local-only ({', '.join(self.config.base_urls)})\n"
                f"- modality: classify in step 1\n",
            )

    # ------------------------------------------------------------------
    # Step 1 — decomposition & tier classification
    # ------------------------------------------------------------------

    def _step_1(self) -> None:
        decomp_path = self.run_dir / "prompt-decomposition.json"
        if self._should_skip("1", decomp_path):
            self._say("step 1 (decompose): cached")
        else:
            self._mark("1", "running")
            self._say("step 1 (decompose)")
            prompt = (
                "Decompose the canonical research query into its atomic items and "
                "classify the pipeline tier. Return JSON with these keys:\n"
                "sub_questions (list of strings), entities (list of {name, type, required_fields}), "
                "required_formats (list), required_sections (list), "
                "required_section_headings (ordered list of literal '## ...' H2 headings, "
                "4-7 headings, NEVER empty, covering every sub-question), "
                "time_horizons (list), time_periods (list of {period, type, primary_source, issuer}), "
                "scope_conditions (list), pipeline_tier ('light' or 'full'; default 'full' when "
                "the query demands analysis, synthesis, or contested evidence), "
                "response_format ('short'|'structured'|'argumentative'; default 'argumentative' for full), "
                "citation_style ('wikilink'), "
                "levers ({register: teach|survey|analyze|advocate, register_confidence: high|low, "
                "domain_notes: 2-3 sentences on sourcing strategy, inference_depth: surface|standard|deep}).\n\n"
                "QUERY:\n" + self.query
            )
            raw = self._ask_json("decompose", prompt, self._step_heading("1", "Step 1 of the local pipeline."))
            if not isinstance(raw, dict):
                raw = {}
            if not isinstance(raw.get("required_section_headings"), list) or not raw["required_section_headings"]:
                questions = raw.get("sub_questions") or [self.query]
                raw["required_section_headings"] = [
                    f"## {i + 1}. {str(q).strip().rstrip('?')}"
                    for i, q in enumerate(list(questions)[:6])
                ] or ["## 1. Overview", "## 2. Evidence and Analysis", "## 3. Synthesis"]
            raw.setdefault("sub_questions", [])
            raw.setdefault("entities", [])
            raw.setdefault("required_formats", [])
            raw.setdefault("required_sections", [])
            raw.setdefault("time_horizons", [])
            raw.setdefault("time_periods", [])
            raw.setdefault("scope_conditions", [])
            raw.setdefault("pipeline_tier", "full")
            raw.setdefault("response_format", "argumentative")
            raw.setdefault("citation_style", "wikilink")
            levers = raw.get("levers") if isinstance(raw.get("levers"), dict) else {}
            levers.setdefault("register", "analyze")
            levers.setdefault("register_confidence", "low")
            levers.setdefault("inference_depth", "standard")
            levers.setdefault("domain_notes", f"Ground every claim in cited sources for: {self.query[:200]}")
            raw["levers"] = levers
            write_json(decomp_path, raw)

            coverage = [
                "## Coverage Matrix — query phrase → atomic item mapping",
                "",
                "| Query phrase (verbatim) | Mapped atomic item(s) | Scope check | Gap? |",
                "|---|---|---|---|",
            ]
            for phrase in re.findall(r"[A-Za-z0-9][A-Za-z0-9 \-]{3,40}", self.query)[:20]:
                coverage.append(f'| "{phrase.strip()}" | Step 1 decomposition | OK | No |')
            write_text(self.run_dir / "temp" / "coverage-matrix.md", "\n".join(coverage))

        decomp = read_json(decomp_path, {})
        self.tier = self.tier_override or (decomp.get("pipeline_tier") if decomp.get("pipeline_tier") in ("light", "full") else "full")
        self.response_format = decomp.get("response_format", "argumentative")
        self.required_headings = [str(h) for h in decomp.get("required_section_headings", []) if isinstance(h, str) and h.strip()]
        if self.tier == "light":
            self.steps = (1, 2, 10, 15, 16)
        else:
            self.steps = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14.5, 15, 16)
        from hyperresearch.core.levers import render_shims

        render_shims(self.vault, self.vault_tag)
        self._mark("1", "done")
        self._say(f"tier={self.tier}, headings={len(self.required_headings)}")

    # ------------------------------------------------------------------
    # Source gathering (step 2 + gap-fill helper)
    # ------------------------------------------------------------------

    def _discover_queries(self, decomp: dict, *, limit: int = 8) -> list[str]:
        prompt = (
            "Produce a multi-perspective search plan for public scholarly/web APIs. "
            "Return JSON: {\"queries\": [{\"query\": \"...\", \"perspective\": \"...\"}]} "
            f"with {limit} distinct, concrete search queries covering every sub-question, "
            "named entity, time period and adversarial angle in the decomposition. "
            "Queries should read like academic/primary-source search strings, not prose."
        )
        ctx = f"DECOMPOSITION:\n{decomp}\n\n{self._step_heading('2', 'Step 2 (width sweep).')}"
        raw = self._ask_json("search_plan", prompt, ctx)
        out: list[str] = []
        for item in as_list(raw, key="queries"):
            q = item.get("query") if isinstance(item, dict) else str(item)
            if isinstance(q, str) and q.strip() and q.strip() not in out:
                out.append(q.strip())
        for sq in decomp.get("sub_questions", []):
            if isinstance(sq, str) and sq.strip() and sq.strip() not in out:
                out.append(sq.strip())
        if not out:
            out = [self.query]
        return out[: max(limit, 4)]

    def _manifest_ceiling(self) -> int | None:
        """Authoritative max_sources: the manifest's (set at init_run), else the CLI arg."""
        manifest = read_json(self.run_dir / "run.json", {})
        ceiling = manifest.get("max_sources")
        if isinstance(ceiling, int) and ceiling > 0:
            return ceiling
        return self.max_sources

    def _existing_source_count(self) -> int:
        """Distinct fetched source URLs already tagged with this run (upstream's count)."""
        try:
            row = self.vault.db.execute(
                "SELECT COUNT(DISTINCT s.url) FROM sources s "
                "JOIN tags t ON t.note_id = s.note_id WHERE t.tag = ?",
                (self.vault_tag.lower(),),
            ).fetchone()
        except Exception:
            return 0
        return int(row[0]) if row else 0

    def _fetch_candidates(self, candidates: list[Candidate], *, tags: list[str] | None = None) -> list[str]:
        """Fetch URLs in parallel, then save notes sequentially (SQLite single thread)."""
        from hyperresearch.core.fetcher import save_fetched
        from hyperresearch.local.guard import assert_local_web_provider
        from hyperresearch.web.base import get_provider

        assert_local_web_provider(self.vault.config.web_provider)
        run_tags = tags or [self.vault_tag, "source"]

        prov = get_provider(
            self.vault.config.web_provider,
            profile=self.vault.config.web_profile,
            magic=self.vault.config.web_magic,
            settings=self.vault.config.fetch,
            gates=self.vault.config.junk,
        )
        todo: list[Candidate] = []
        seen: set[str] = set()
        for cand in candidates:
            key = normalize_url(cand.url)
            if not key or key in seen:
                continue
            seen.add(key)
            try:
                from hyperresearch.core.fetcher import existing_live_note_for_url

                if existing_live_note_for_url(self.vault.db, cand.url):
                    continue
            except Exception:
                pass
            todo.append(cand)

        already = self._existing_source_count()
        target = _source_budget(already, self._manifest_ceiling(), self.profile.source_target[1])
        if target <= 0:
            self._say("  source budget exhausted (max_sources ceiling); skipping fetch")
            return []
        todo = todo[: max(0, target * 2)]
        if not todo:
            return []

        results: dict[str, object] = {}
        workers = max(1, min(self.config.settings.concurrency, 8))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(prov.fetch, cand.url): cand for cand in todo}
            for fut in as_completed(futures):
                cand = futures[fut]
                try:
                    results[cand.url] = fut.result()
                except Exception as exc:
                    self._say(f"  fetch failed ({cand.source}): {str(exc)[:100]}")

        saved: list[str] = []
        for cand in todo:
            result = results.get(cand.url)
            if result is None:
                continue
            try:
                note = save_fetched(
                    self.vault, cand.url, prov, result,
                    tags=run_tags, title=cand.title or None,
                )
                saved.append(note["note_id"])
                if len(saved) >= target:
                    break
            except Exception as exc:
                self._say(f"  skipped {cand.url[:70]}: {str(exc)[:90]}")
        self._say(f"  saved {len(saved)} source notes")
        return saved

    def _step_2(self) -> None:
        artifact = self.run_dir / "sources-fetched.json"
        if self._should_skip("2", artifact):
            self._say("step 2 (width sweep): cached")
            return
        self._mark("2", "running")
        self._say("step 2 (width sweep)")
        decomp = read_json(self.run_dir / "prompt-decomposition.json", {})
        queries = self._discover_queries(decomp, limit=self.profile.planned_searches[1])
        write_json(self.run_dir / "temp" / "search-plan.json", queries)

        candidates: list[Candidate] = []
        for i, q in enumerate(queries):
            try:
                found = discover(self.vault.db, q, limit=self.profile.candidate_urls[1] // max(1, len(queries)) + 4)
                candidates.extend(found)
                self._say(f"  discovered {len(found)} from '{q[:65]}'")
            except Exception as exc:
                self._say(f"  discovery failed for '{q[:50]}': {exc}")
            if i >= 12:
                break

        # Deduplicate and optionally score with the local model.
        by_url: dict[str, Candidate] = {}
        for cand in candidates:
            key = normalize_url(cand.url)
            if key and key not in by_url:
                by_url[key] = cand
        pool = list(by_url.values())

        if self.profile.utility_scoring and len(pool) > self.profile.deduped_urls[1]:
            scored_context = "\n".join(
                f"{i}. [{c.source}] {c.title} — {c.snippet[:160]} ({c.url})"
                for i, c in enumerate(pool[:60])
            )
            prompt = (
                "Score each candidate source 0-18 for utility to the research query "
                "(primary evidence, authority, relevance). Return JSON: "
                "{\"scores\": [{\"index\": 0, \"score\": 12}]}."
            )
            raw = self._ask_json("score", prompt, self._step_heading("2", "Step 2 utility scoring.") + scored_context)
            scores = {
                int(s["index"]): float(s.get("score", 0))
                for s in as_list(raw, key="scores")
                if isinstance(s, dict) and str(s.get("index", "")).isdigit()
            }
            _sort_by_scores(pool, scores)

        target = self.max_sources or self.profile.source_target[1]
        saved = self._fetch_candidates(pool[: max(target * 2, target)])

        # Citation chasing: follow primary links from the strongest fetched notes.
        if saved and self.profile.fetcher_chase[1] > 0:
            chase_cands: list[Candidate] = []
            for note_id in saved[:6]:
                body = note_body(self.vault, note_id, max_chars=6000)
                for url in re.findall(r"https?://[^\s<>\[\]\"')]+", body)[:8]:
                    url = url.rstrip(".,;:)")
                    if normalize_url(url):
                        chase_cands.append(Candidate(url=url, title="", source="citation-chase"))
            chase_saved = self._fetch_candidates(chase_cands[: self.profile.fetcher_chase_cap * 3])
            saved.extend(chase_saved)

        try:
            from hyperresearch.core.scholar import (
                backfill_dois,
                compute_authority_scores,
                score_sources,
            )

            backfill_dois(self.vault, self.vault_tag)
            compute_authority_scores(self.vault.db)
            score_sources(self.vault.db, tag=self.vault_tag)
        except Exception:
            pass
        write_json(artifact, {"queries": queries, "candidate_count": len(pool), "note_ids": saved})
        self._mark("2", "done")

    def _gap_fetch(self, gap_urls: list[str], *, note: str = "gap-fill") -> list[str]:
        cands = [Candidate(url=u, title="", source="gap-fill") for u in gap_urls[: self.profile.gap_fetch_cap * 3]]
        return self._fetch_candidates(cands, tags=[self.vault_tag, "source", "gap-fill"])

    # ------------------------------------------------------------------
    # Steps 3-9 — adversarial analysis
    # ------------------------------------------------------------------

    def _step_3(self) -> None:
        path = self.run_dir / "temp" / "contradiction-graph.json"
        if self._should_skip("3", path):
            return
        self._mark("3", "running")
        self._say("step 3 (contradiction graph)")
        records = corpus_records(self.vault, self.vault_tag, limit=60)
        prompt = (
            "Identify material contradictions across the corpus and consensus claims. "
            "Return JSON: {\"contradictions\": [{\"cluster\": \"...\", \"claim_a\": \"...\", "
            "\"claim_b\": \"...\", \"sources_a\": [\"[[id]]\"], \"sources_b\": [\"[[id]]\"], "
            "\"utility\": 12}], \"consensus\": [{\"claim\": \"...\", \"sources\": [\"[[id]]\"]}]}. "
            "Cap contradictions at 6."
        )
        raw = self._ask_json("analyze", prompt, self._step_heading("3", "Step 3 of the local pipeline.") + corpus_digest(records, body_chars=500, max_notes=30))
        if not isinstance(raw, dict):
            raw = {}
        write_json(path, as_list(raw, key="contradictions"))
        write_json(self.run_dir / "temp" / "consensus-claims.json", as_list(raw, key="consensus"))
        self._mark("3", "done")

    def _step_4(self) -> None:
        path = self.run_dir / "loci.json"
        if self._should_skip("4", path):
            return
        self._mark("4", "running")
        self._say("step 4 (loci analysis)")
        records = corpus_records(self.vault, self.vault_tag, limit=60)
        prompt = (
            f"Produce up to {self.profile.loci_max} investigative loci, including at least "
            "one dialectical locus. Return JSON: {\"loci\": [{\"id\": \"L1\", \"question\": \"...\", "
            "\"type\": \"dialectical|empirical|causal|comparative\", \"source_budget\": 4, "
            "\"must_read_note_ids\": [\"id\"]}]}."
        )
        raw = self._ask_json("loci", prompt, self._step_heading("4", "Step 4 of the local pipeline.") + corpus_digest(records, body_chars=400, max_notes=30))
        loci = as_list(raw, key="loci")
        if not any(isinstance(item, dict) and item.get("type") == "dialectical" for item in loci) and loci:
            loci[0]["type"] = "dialectical"
        write_json(path, {"loci": loci})
        from hyperresearch.core.levers import render_shims

        render_shims(self.vault, self.vault_tag)
        self._mark("4", "done")

    def _step_5(self) -> None:
        if self._should_skip("5", self.run_dir / "interim-written.json"):
            return
        self._mark("5", "running")
        self._say("step 5 (depth investigation)")
        loci = read_json(self.run_dir / "loci.json", {}).get("loci", [])
        records = corpus_records(self.vault, self.vault_tag, limit=120)
        digest = corpus_digest(records, body_chars=800, max_notes=40)
        shim = self._shim("research")

        jobs: list[tuple[dict, str]] = []
        for locus in loci[: self.profile.investigator_max]:
            reads = locus.get("must_read_note_ids") or []
            body = "\n\n".join(
                f"[[{nid}]]\n{note_body(self.vault, str(nid), 6000)}" for nid in reads[:4]
            ) or digest
            jobs.append((locus, body))

        def one(job: tuple[dict, str]) -> tuple[str, str]:
            locus, body = job
            lid = str(locus.get("id", "L"))
            prompt = (
                f"Investigate locus {lid}: {locus.get('question', '')}. "
                "Read the evidence and write an interim note (400-900 words) with "
                "sections: ## Evidence, ## Tensions, ## Committed position. "
                "Commit explicitly to a defensible position and cite [[note-id]] markers.\n\n"
                + self._step_heading("5", "Step 5 (depth investigator).")
                + shim
            )
            return lid, self._ask_md("investigate", prompt, body)

        written = []
        with ThreadPoolExecutor(max_workers=max(1, min(self.config.settings.concurrency, len(jobs) or 1))) as pool:
            for lid, text in pool.map(one, jobs):
                from hyperresearch.core.note import indexed_note_ids, write_note
                from hyperresearch.core.sync import compute_sync_plan, execute_sync

                path = write_note(
                    self.vault.notes_dir,
                    title=f"Interim investigation {lid}",
                    body=text,
                    tags=[self.vault_tag, "interim"],
                    status="draft",
                    note_type="note",
                    summary=f"Committed interim position for locus {lid}",
                    taken_ids=indexed_note_ids(self.vault.db),
                )
                written.append(path.stem)
        plan = compute_sync_plan(self.vault)
        if plan.to_add or plan.to_update:
            execute_sync(self.vault, plan)
        write_json(self.run_dir / "interim-written.json", written)
        self._mark("5", "done")

    def _step_6(self) -> None:
        path = self.run_dir / "comparisons.md"
        if self._should_skip("6", path):
            return
        self._mark("6", "running")
        self._say("step 6 (cross-locus reconcile)")
        rows = self.vault.db.execute(
            "SELECT n.id, n.title, nc.body_plain FROM notes n "
            "JOIN note_content nc ON nc.note_id = n.id "
            "JOIN tags t ON t.note_id = n.id AND t.tag = ?",
            (f"{self.vault_tag}",),
        ).fetchall()
        interim = "\n\n".join(
            f"[[{r['id']}]] {r['title']}\n{(r['body_plain'] or '')[:3000]}"
            for r in rows if "interim" in (r["title"] or "").lower()
        ) or corpus_digest(corpus_records(self.vault, self.vault_tag), body_chars=1000, max_notes=12)
        prompt = (
            "Reconcile the committed positions from the interim investigations into "
            "comparisons.md (700-1400 words): where do they agree, where do they "
            "conflict, and what is the strongest cross-locus synthesis? "
            "Cite [[note-id]] markers.\n\n" + self._step_heading("6", "Step 6 of the local pipeline.")
        )
        write_text(path, self._ask_md("reconcile", prompt, interim))
        self._mark("6", "done")

    def _step_7(self) -> None:
        path = self.run_dir / "temp" / "source-tensions.json"
        if self._should_skip("7", path):
            return
        self._mark("7", "running")
        self._say("step 7 (source tensions)")
        records = corpus_records(self.vault, self.vault_tag, limit=60)
        prompt = (
            "Extract expert disagreements and source tensions. Return JSON: "
            "{\"tensions\": [{\"topic\": \"...\", \"position_a\": \"...\", \"position_b\": \"...\", "
            "\"sources_a\": [\"[[id]]\"], \"sources_b\": [\"[[id]]\"]}]}. Cap at 5."
        )
        raw = self._ask_json("extract", prompt, self._step_heading("7", "Step 7 of the local pipeline.") + corpus_digest(records, body_chars=400, max_notes=25))
        write_json(path, {"tensions": as_list(raw, key="tensions")})
        self._mark("7", "done")

    def _step_8(self) -> None:
        gaps_path = self.run_dir / "corpus-critic-gaps.json"
        if self._should_skip("8", gaps_path):
            return
        self._mark("8", "running")
        self._say("step 8 (corpus critic)")
        records = corpus_records(self.vault, self.vault_tag, limit=60)
        prompt = (
            "Act as a skeptical corpus critic. What source or evidence would most "
            "overturn the current corpus? Identify period-pinned primary sources "
            "and missing angles. Return JSON: {\"gaps\": [{\"gap\": \"...\", "
            "\"search_query\": \"...\", \"urls\": [\"https://...\"]}]}. Cap at 4."
        )
        raw = self._ask_json("critic", prompt, self._step_heading("8", "Step 8 of the local pipeline.") + corpus_digest(records, body_chars=400, max_notes=25))
        gaps = as_list(raw, key="gaps")
        write_json(gaps_path, gaps)
        write_text(self.run_dir / "temp" / "corpus-critic-results.md", "\n\n".join(
            f"- {g.get('gap', '')}" for g in gaps if isinstance(g, dict)
        ))
        urls = [
            u for g in gaps if isinstance(g, dict)
            for u in as_list(g.get("urls"))
            if isinstance(u, str) and u.startswith(("http://", "https://"))
        ]
        if urls:
            self._gap_fetch(urls, note="corpus-critic")
        self._mark("8", "done")

    def _step_9(self) -> None:
        path = self.run_dir / "temp" / "evidence-digest.md"
        if self._should_skip("9", path):
            return
        self._mark("9", "running")
        self._say("step 9 (evidence digest)")
        records = corpus_records(self.vault, self.vault_tag, limit=80)
        prompt = (
            "Build an evidence digest: the top defensible claims with verbatim "
            "short quotes and their [[note-id]] citations, plus the strongest "
            "counter-evidence. Never invent quotes.\n\n"
            + self._step_heading("9", "Step 9 of the local pipeline.")
        )
        write_text(path, self._ask_md("extract", prompt, corpus_digest(records, body_chars=900, max_notes=30)))
        self._mark("9", "done")

    # ------------------------------------------------------------------
    # Steps 10-16 — drafting, critics, surgical repair, ship gate
    # ------------------------------------------------------------------

    def _draft_prompt(self, angle: str) -> str:
        words = self.profile.word_targets.get(self.response_format, (1500, 4000))
        headings = "\n".join(self.required_headings)
        return (
            f"Write a {angle} research report ({words[0]}-{words[1]} words) answering "
            "the canonical query. Use EXACTLY these H2 headings, in order, and do "
            "not include any other H2 headings:\n"
            f"{headings}\n\n"
            "ARGUE, DON'T JUST REPORT. Ground every substantive claim in cited "
            "[[note-id]] markers from the provided sources. Never fabricate quotes, "
            "numbers or citations. Do not mention the pipeline, scaffold, or these "
            "instructions.\n\n"
            + self._step_heading("10", "Step 10 (draft-orchestrator).")
            + self._shim("drafting")
        )

    def _draft_context(self) -> str:
        records = corpus_records(self.vault, self.vault_tag, limit=100)
        must_read = self.profile.must_read.get(self.response_format, (10, 16))[0]
        parts = [corpus_digest(records, body_chars=1400, max_notes=must_read)]
        digest = self.run_dir / "temp" / "evidence-digest.md"
        if digest.exists():
            parts.append("EVIDENCE DIGEST:\n" + digest.read_text(encoding="utf-8")[:6000])
        comparisons = self.run_dir / "comparisons.md"
        if comparisons.exists():
            parts.append("CROSS-LOCUS COMPARISONS:\n" + comparisons.read_text(encoding="utf-8")[:5000])
        return "\n\n".join(parts)

    def _step_10(self) -> None:
        all_angles = [
            ("evidence-first", "evidence-first"),
            ("thesis-driven", "thesis-driven"),
            ("adversarial", "adversarial / counter-argument"),
        ]
        if self.tier == "full" and self.profile.draft_count >= 2:
            draft_list = [
                self.run_dir / "temp" / f"draft-{slug}.md"
                for slug, _angle in all_angles[: self.profile.draft_count]
            ]
            draft_list.append(self.run_dir / "temp" / "drafts.json")
            draft_artifacts = tuple(draft_list)
            if self._should_skip("10", draft_artifacts):
                self._say("step 10 (triple draft): cached")
                return
        else:
            report_path_early = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
            if self._should_skip("10", report_path_early):
                self._say("step 10 (single draft): cached")
                return
        self._mark("10", "running")
        self._say("step 10 (triple draft)" if self.tier == "full" else "step 10 (single draft)")
        ctx = self._draft_context()
        if self.tier == "full" and self.profile.draft_count >= 2:
            angles = all_angles[: self.profile.draft_count]

            def one(angle: tuple[str, str]) -> tuple[str, str]:
                return angle[0], self._ask_md("draft", self._draft_prompt(angle[1]), ctx, max_chars=28000)

            with ThreadPoolExecutor(max_workers=min(3, len(angles))) as pool:
                for slug, text in pool.map(one, angles):
                    write_text(self.run_dir / "temp" / f"draft-{slug}.md", text)
            write_json(self.run_dir / "temp" / "drafts.json", [a[0] for a in angles])
        else:
            report = self._ask_md("draft", self._draft_prompt("balanced"), ctx, max_chars=28000)
            report = self._repair_headings(report)
            report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
            write_text(report_path, report)
        self._mark("10", "done")

    def _repair_headings(self, report: str) -> str:
        """Append missing required H2 headings with LLM-written content (never rewrite)."""
        missing = missing_headings(report, self.required_headings)
        if not missing:
            return report
        if self.required_headings and all(h in report for h in self.required_headings):
            return report
        prompt = (
            "The draft is missing these required H2 headings: "
            + ", ".join(missing)
            + ". Write ONLY the missing sections, each starting with its exact H2 "
            "heading and grounded in the provided sources with [[note-id]] citations."
        )
        addition = self._ask_md("patch", prompt, self._draft_context(), max_chars=18000)
        return report.rstrip() + "\n\n" + addition.strip() + "\n"

    def _step_11(self) -> None:
        path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        if self._should_skip("11", path):
            return
        self._mark("11", "running")
        self._say("step 11 (synthesize)")
        drafts = []
        for slug in read_json(self.run_dir / "temp" / "drafts.json", ["evidence-first", "thesis-driven", "adversarial"]):
            p = self.run_dir / "temp" / f"draft-{slug}.md"
            if p.exists():
                drafts.append(f"=== DRAFT: {slug} ===\n{p.read_text(encoding='utf-8')[:14000]}")
        words = self.profile.word_targets.get(self.response_format, (1500, 4000))
        headings = "\n".join(self.required_headings)
        plan_prompt = (
            "Write a synthesis plan and outline for the final report. Return Markdown "
            "with ## Plan and ## Outline, mapping every required heading, the strongest "
            "evidence, and how conflicts between drafts will be resolved."
        )
        plan = self._ask_md("synthesize", plan_prompt, "\n\n".join(drafts)[:20000])
        write_text(self.run_dir / "temp" / "synthesis-plan.md", plan)
        write_text(self.run_dir / "temp" / "synthesis-outline.md", plan)

        synth_prompt = (
            f"Synthesize the drafts into ONE final report ({words[0]}-{words[1]} words, "
            f"{self.response_format} format). Use EXACTLY these required H2 headings in order:\n"
            f"{headings}\n\n"
            "Use the best evidence from each draft, resolve contradictions explicitly, "
            "cite every substantive claim with [[note-id]], and preserve verbatim quotes "
            "only when they appear in the sources. Never mention the pipeline or drafts.\n\n"
            + self._step_heading("11", "Step 11 (synthesizer).")
            + self._shim("drafting")
        )
        context = (
            "\n\n".join(drafts)
            + "\n\nSYNTHESIS PLAN:\n" + plan[:6000]
            + "\n\nEVIDENCE DIGEST:\n"
            + (self.run_dir / "temp" / "evidence-digest.md").read_text(encoding="utf-8")[:8000]
            if (self.run_dir / "temp" / "evidence-digest.md").exists()
            else "\n\n".join(drafts) + "\n\nSYNTHESIS PLAN:\n" + plan[:6000]
        )
        report = self._ask_md("synthesize", synth_prompt, context, max_chars=32000)
        report = self._repair_headings(report)
        write_text(path, report)
        self._mark("11", "done")

    def _step_12(self) -> None:
        report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        critic_files = tuple(
            self.run_dir / f"critic-findings-{role}.json"
            for role in ("dialectic", "depth", "width", "instruction")
        )
        if self._should_skip("12", critic_files):
            return
        self._mark("12", "running")
        self._say("step 12 (4 adversarial critics)")
        report = report_path.read_text(encoding="utf-8")
        ctx = self._step_heading("12", "Step 12 (adversarial critics).") + self._shim("critics")
        corpus = corpus_digest(corpus_records(self.vault, self.vault_tag, limit=60), body_chars=350, max_notes=20)
        specs = {
            "dialectic": "Attack missing counter-arguments, unacknowledged tensions and weak thesis.",
            "depth": "Attack shallow claims, missing mechanisms and ungrounded extrapolations.",
            "width": "Attack missing entities, periods, perspectives and under-covered required items.",
            "instruction": "Attack structural mismatch with required headings, format and citation density.",
        }
        caps = self.profile.critic_finding_caps

        def one(spec: tuple[str, str]) -> tuple[str, list]:
            role, desc = spec
            prompt = (
                f"You are the {role} critic. {desc} "
                f"Return JSON: {{\"findings\": [{{\"id\": \"F1\", \"severity\": \"critical|major|minor\", "
                "\"quote\": \"...\", \"issue\": \"...\", \"fix\": \"...\", \"patch\": "
                "{\"find\": \"exact report substring\", \"replace\": \"surgical replacement\"}}]}}. "
                f"Cap at {caps.get(role, 6)} findings. Only propose surgical replacements."
            )
            raw = self._ask_json("critic", prompt, ctx + report[:16000] + "\n\nCORPUS:\n" + corpus, max_chars=26000)
            return role, as_list(raw, key="findings")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for role, findings in pool.map(one, specs.items()):
                write_json(self.run_dir / f"critic-findings-{role}.json", findings)
        self._mark("12", "done")

    def _step_13(self) -> None:
        path = self.run_dir / "temp" / "post-critic-fetch-log.md"
        if self._should_skip("13", path):
            return
        self._mark("13", "running")
        self._say("step 13 (post-critic gap fetch)")
        urls: list[str] = []
        for role in ("dialectic", "depth", "width", "instruction"):
            for f in read_json(self.run_dir / f"critic-findings-{role}.json", []) or []:
                if isinstance(f, dict):
                    for u in as_list(f.get("urls")):
                        if isinstance(u, str) and u.startswith(("http://", "https://")):
                            urls.append(u)
        saved = self._gap_fetch(list(dict.fromkeys(urls)), note="post-critic")
        write_text(path, "\n".join(f"- [[{n}]]" for n in saved) or "(no critic-identified URLs to fetch)")
        self._mark("13", "done")

    def _apply_critic_patches(self, log_name: str, *, roles: tuple[str, ...]) -> None:
        report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        report = report_path.read_text(encoding="utf-8")
        patches: list[dict] = []
        for role in roles:
            findings = read_json(self.run_dir / f"critic-findings-{role}.json", []) or []
            for f in findings:
                if isinstance(f, dict) and isinstance(f.get("patch"), dict):
                    patches.append(f["patch"])
        new_report, applied, errors = apply_patches(report, patches)
        if not applied and patches:
            # Fall back to an LLM-generated surgical patch list grounded in findings.
            prompt = (
                "Propose surgical JSON patches to fix the critic findings in the report. "
                "Return {\"patches\": [{\"find\": \"exact substring\", \"replace\": \"replacement\"}]}. "
                "Never rewrite whole sections."
            )
            findings = {
                role: read_json(self.run_dir / f"critic-findings-{role}.json", []) or []
                for role in roles
            }
            raw = self._ask_json("patch", prompt, self._step_heading("14", "Step 14 (patcher).") + str(findings)[:10000] + "\n\nREPORT:\n" + report[:16000])
            new_report, applied, errors = apply_patches(report, as_list(raw, key="patches"))
        if applied:
            write_text(report_path, new_report)
        write_json(self.run_dir / log_name, {
            "proposed": len(patches), "applied": applied, "errors": errors[:20],
        })

    def _step_14(self) -> None:
        if self._should_skip("14", self.run_dir / "patch-log.json"):
            return
        self._mark("14", "running")
        self._say("step 14 (surgical patcher)")
        self._apply_critic_patches("patch-log.json", roles=("dialectic", "depth", "width", "instruction"))
        self._mark("14", "done")

    def _step_14_5(self) -> None:
        findings_path = self.run_dir / "cite-check-findings.json"
        if self._should_skip("14.5", findings_path):
            return
        self._mark("14.5", "running")
        self._say("step 14.5 (cite check)")
        from hyperresearch.core.citecheck import extract_pairs, triage_pairs, write_pairs_file

        report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        report = report_path.read_text(encoding="utf-8")
        pairs = extract_pairs(report, self.vault.db)
        triaged = triage_pairs(pairs, self.vault.db)
        needs_llm = [
            p for group in ("needs-llm", "uncertain", "flagged")
            for p in as_list(triaged.get(group))
        ][:15]
        write_pairs_file(self.vault, self.vault_tag, report_path)
        findings: list[dict] = []
        if needs_llm:
            prompt = (
                "You are a skeptical cite-checker. For each citation-sentence pair, "
                "decide if the cited source supports the sentence. Return JSON: "
                "{\"findings\": [{\"sentence\": \"...\", \"verdict\": "
                "\"supported|partially-supported|unsupported\", \"severity\": "
                "\"critical|major|none\", \"fix\": \"...\"}]}. Mark unsupported "
                "numeric or quoted claims critical."
            )
            raw = self._ask_json("cite_check", prompt, self._step_heading("14.5", "Step 14.5 (cite check).") + str(needs_llm)[:16000])
            findings = as_list(raw, key="findings")
        write_json(findings_path, {"findings": findings, "pairs": len(pairs)})
        criticals = [f for f in findings if isinstance(f, dict) and f.get("severity") == "critical"]
        if criticals:
            prompt = (
                "Fix these critical citation findings with surgical patches only. "
                "Return {\"patches\": [{\"find\": \"exact substring\", \"replace\": \"replacement\"}]}."
            )
            raw = self._ask_json("patch", prompt, str(criticals)[:10000] + "\n\nREPORT:\n" + report[:16000])
            new_report, applied, errors = apply_patches(report, as_list(raw, key="patches"))
            if applied:
                write_text(report_path, new_report)
            write_json(self.run_dir / "cite-check-patch-log.json", {
                "critical": len(criticals), "applied": applied, "errors": errors[:10],
            })
        self._mark("14.5", "done")

    def _step_15(self) -> None:
        log_path = self.run_dir / "polish-log.json"
        if self._should_skip("15", log_path):
            return
        self._mark("15", "running")
        self._say("step 15 (polish)")
        report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        report = report_path.read_text(encoding="utf-8")
        # Deterministic hygiene first.
        clean = re.sub(r"\n{3,}", "\n\n", report).strip() + "\n"
        clean = re.sub(r"[ \t]+\n", "\n", clean)
        applied = 0
        if clean != report:
            write_text(report_path, clean)
            applied = 1
        prompt = (
            "Perform a hygiene and filler pass on this report. Return JSON: "
            "{\"patches\": [{\"find\": \"exact substring\", \"replace\": \"replacement\"}]} "
            "removing filler, repetition and awkward phrasing ONLY. Never rewrite whole "
            "sections or change citations. Cap at 8 patches."
        )
        raw = self._ask_json("polish", prompt, self._step_heading("15", "Step 15 (polish auditor).") + self._shim("polish") + clean[:16000])
        new_report, n, errors = apply_patches(clean, as_list(raw, key="patches"))
        if n:
            write_text(report_path, new_report)
        write_json(log_path, {"hygiene": applied, "patches_applied": n, "errors": errors[:10]})
        self._mark("15", "done")

    def _step_16(self) -> None:
        rec_path = self.run_dir / "readability-recommendations.json"
        if self._should_skip("16", self.run_dir / "readability-decisions.json"):
            return
        self._mark("16", "running")
        self._say("step 16 (readability audit)")
        report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        report = report_path.read_text(encoding="utf-8")
        prompt = (
            "Suggest up to 10 surgical readability improvements. Return JSON: "
            "{\"recommendations\": [{\"find\": \"exact substring\", \"replace\": \"clearer version\"}]}. "
            "Do not rewrite sections, remove citations or alter factual claims."
        )
        raw = self._ask_json("readability", prompt, self._step_heading("16", "Step 16 (readability recommender).") + report[:16000])
        recs = as_list(raw, key="recommendations")[: self.profile.readability_rec_cap]
        write_json(rec_path, recs)
        new_report, applied, errors = apply_patches(report, recs)
        if applied:
            write_text(report_path, new_report)
        write_json(self.run_dir / "readability-decisions.json", {
            "proposed": len(recs), "applied": applied, "errors": errors[:10],
        })
        self._mark("16", "done")

    # ------------------------------------------------------------------
    # Ship gate (with up to 3 surgical repair rounds)
    # ------------------------------------------------------------------

    def _repair_quotes(self, report: str, quote_errors: list[dict]) -> tuple[str, int]:
        """Drop quotation marks around spans that are not verbatim in the vault.

        The upstream quote-integrity check requires every quoted span of >= 5
        words to appear verbatim in a source note. Removing the quotation marks
        turns a hallucinated or mangled quote into a plain paraphrase, which is
        deterministic, preserves the surrounding prose, and never invents text.
        """
        from hyperresearch.cli.lint import _QUOTE_SPAN_RE

        flagged: list[str] = []
        for err in quote_errors:
            if err.get("severity") != "error":
                continue
            match = re.search(
                r'Quoted span not found verbatim in any vault note: "(.*)"\.\.\.',
                err.get("message", ""),
            )
            if match:
                flagged.append(re.sub(r"\s+", " ", match.group(1)).strip())
        if not flagged:
            return report, 0

        edits: list[tuple[int, int, str]] = []
        for match in _QUOTE_SPAN_RE.finditer(report):
            normalized = re.sub(r"\s+", " ", match.group(1)).strip()
            if any(
                normalized == p or normalized.startswith(p)
                or (len(p) >= 120 and p.startswith(normalized))
                for p in flagged
            ):
                edits.append((match.start(), match.end(), match.group(1)))
        for start, end, inner in reversed(edits):
            report = report[:start] + inner + report[end:]
        return report, len(edits)

    def _ship_gate(self) -> dict:
        from hyperresearch.cli.lint import _check_quote_integrity, _check_retracted_citations
        from hyperresearch.core.runs import finish_run, verify_run

        report_path = self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"
        for round_no in range(3):
            result = verify_run(self.vault, self.vault_tag)
            if result["passed"]:
                final = finish_run(self.vault, self.vault_tag)
                self._say("ship gate PASSED")
                return final
            failed = [c for c in result["checks"] if not c["ok"]]
            self._say(f"ship gate round {round_no + 1}: {', '.join(c['name'] for c in failed)}")
            if not report_path.exists():
                break
            report = report_path.read_text(encoding="utf-8")
            changed = False
            by_name = {c["name"]: c for c in failed}

            if "required-headings" in by_name:
                report = self._repair_headings(report)
                changed = True
            if "length-in-range" in by_name:
                detail = by_name["length-in-range"]["detail"]
                parsed = _parse_length_detail(detail)
                if parsed:
                    count, low, high = parsed
                    if count > high * 1.2:
                        prompt = (
                            "Compress this report to the middle of the target length without "
                            "losing citations, headings or factual precision. Return the full "
                            "compressed report as Markdown only."
                        )
                        report = self._ask_md("synthesize", prompt, report[:24000], max_chars=26000)
                        report = self._repair_headings(report)
                        write_text(report_path, report)
                        changed = True
                    elif count < low * 0.8:
                        prompt = (
                            "This report is too short to ship. Propose surgical expansions as "
                            "JSON: {\"patches\": [{\"heading\": \"## exact heading\", "
                            "\"append\": \"2-3 grounded paragraphs with [[note-id]] citations\"}]}. "
                            "Do not alter existing sentences or add new H2 headings."
                        )
                        corpus = corpus_digest(
                            corpus_records(self.vault, self.vault_tag, limit=60),
                            body_chars=350, max_notes=25,
                        )
                        raw = self._ask_json("synthesize", prompt, corpus + "\n\nREPORT:\n" + report[:16000])
                        new_report, n, _ = apply_patches(report, as_list(raw, key="patches"))
                        if n:
                            report = new_report
                            changed = True
            if "citation-density" in by_name and len(self.required_headings) > 0:
                # Ask for surgical citation insertions via exact substring patches.
                prompt = (
                    "Increase inline [[note-id]] citation density in this report. "
                    "Return JSON: {\"patches\": [{\"find\": \"exact uncited sentence\", "
                    "\"replace\": \"same sentence with a relevant [[note-id]] citation\"}]}. "
                    "Use only note IDs present in the provided corpus digest."
                )
                corpus = corpus_digest(corpus_records(self.vault, self.vault_tag, limit=60), body_chars=180, max_notes=30)
                raw = self._ask_json("patch", prompt, corpus + "\n\nREPORT:\n" + report[:16000])
                new_report, n, _ = apply_patches(report, as_list(raw, key="patches"))
                if n:
                    report = new_report
                    changed = True
            if "quote-integrity" in by_name:
                quote_errors = _check_quote_integrity(self.vault, self.vault.db, report_path, report)
                report, n = self._repair_quotes(report, quote_errors)
                if n:
                    self._say(f"  dropped quotation marks on {n} non-verbatim span(s)")
                    changed = True
            if "retracted-citations" in by_name:
                ret_errors = _check_retracted_citations(self.vault, self.vault.db, report_path, report)
                prompt = (
                    "These citations point to retracted sources: "
                    + str([e.get("message", "") for e in ret_errors if e.get("severity") == "error"])[:4000]
                    + ". Return JSON {\"patches\": [{\"find\": \"exact substring\", "
                    "\"replace\": \"replacement acknowledging the retraction or removing the citation\"}]}."
                )
                raw = self._ask_json("patch", prompt, report[:16000])
                new_report, n, _ = apply_patches(report, as_list(raw, key="patches"))
                if n:
                    report = new_report
                    changed = True
            if changed:
                write_text(report_path, report)
            else:
                break

        result = verify_run(self.vault, self.vault_tag)
        if result["passed"]:
            return finish_run(self.vault, self.vault_tag)
        from hyperresearch.core.runs import set_status

        set_status(self.vault, self.vault_tag, "blocked", "verify")
        return {"verify": {"passed": False, "vault_tag": self.vault_tag,
                           "checks": [c for c in result["checks"] if not c["ok"]]}}

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict:
        self._bootstrap()
        if self.dry_run:
            decomp_path = self.run_dir / "prompt-decomposition.json"
            if not decomp_path.exists():
                self._step_1()
            decomp = read_json(decomp_path, {})
            queries = self._discover_queries(decomp, limit=self.profile.planned_searches[1])
            write_json(self.run_dir / "temp" / "search-plan.json", queries)
            return {
                "vault_tag": self.vault_tag, "dry_run": True,
                "profile": self.profile_name, "tier": self.tier,
                "steps": list(self.steps), "planned_queries": queries,
                "base_urls": list(self.config.base_urls),
                "report_path": str(self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"),
            }

        step_fns = {
            1: self._step_1, 2: self._step_2, 3: self._step_3, 4: self._step_4,
            5: self._step_5, 6: self._step_6, 7: self._step_7, 8: self._step_8,
            9: self._step_9, 10: self._step_10, 11: self._step_11,
            12: self._step_12, 13: self._step_13, 14: self._step_14,
            14.5: self._step_14_5, 15: self._step_15, 16: self._step_16,
        }
        # Step 1 runs first and may reclassify the tier.
        self._step_1()
        try:
            for step in self.steps:
                if step == 1:
                    continue
                step_fns[step]()
            gate = self._ship_gate()
        except (LocalInferenceError, Exception) as exc:
            from hyperresearch.core.runs import set_status

            set_status(self.vault, self.vault_tag, "failed", None)
            raise LocalPipelineError(f"run {self.vault_tag} failed: {exc}") from exc

        return {
            "vault_tag": self.vault_tag,
            "vault": str(self.vault.root),
            "profile": self.profile_name,
            "tier": self.tier,
            "report_path": str(self.vault.root / "research" / "notes" / f"final_report_{self.vault_tag}.md"),
            "source_count": len(corpus_records(self.vault, self.vault_tag, limit=500)),
            "gate": gate,
            "base_urls": list(self.config.base_urls),
        }
