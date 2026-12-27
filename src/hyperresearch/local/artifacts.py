"""Disk and patch helpers shared by local pipeline steps."""

from __future__ import annotations

import json
import re
from pathlib import Path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path


def write_json(path: Path, data: object) -> Path:
    return write_text(path, json.dumps(data, indent=2, ensure_ascii=False))


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return default


def strip_fences(text: str) -> str:
    m = re.search(r"```(?:markdown|md|text)?\s*\n(.*?)```", text.strip(), re.S | re.I)
    return (m.group(1) if m else text).strip()


def corpus_records(vault, vault_tag: str | None = None, *, limit: int = 200) -> list[dict]:
    """Source notes for this run from the SQLite vault, newest first."""
    conn = vault.db
    if vault_tag:
        rows = conn.execute(
            """SELECT n.id, n.title, n.summary, n.source, nc.body_plain
               FROM notes n
               JOIN note_content nc ON nc.note_id = n.id
               JOIN tags t ON t.note_id = n.id AND t.tag = ?
               WHERE n.type = 'note'
               ORDER BY n.created DESC LIMIT ?""",
            (vault_tag, limit),
        ).fetchall()
        if rows:
            return [dict(r) for r in rows]
    rows = conn.execute(
        """SELECT n.id, n.title, n.summary, n.source, nc.body_plain
           FROM notes n
           JOIN note_content nc ON nc.note_id = n.id
           WHERE n.type = 'note'
           ORDER BY n.created DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def note_body(vault, note_id: str, max_chars: int = 12000) -> str:
    row = vault.db.execute(
        "SELECT body_plain FROM note_content WHERE note_id = ?", (note_id,)
    ).fetchone()
    return (row["body_plain"] if row else "")[:max_chars]


def corpus_digest(records: list[dict], *, body_chars: int = 700, max_notes: int = 40) -> str:
    """Compact, citation-ready digest of the corpus for LLM prompts."""
    blocks = []
    for rec in records[:max_notes]:
        body = (rec.get("body_plain") or "")[:body_chars].replace("\n", " ").strip()
        blocks.append(
            f"[[{rec['id']}]] {rec.get('title', '')}\n"
            f"URL: {rec.get('source') or 'n/a'}\n"
            f"SUMMARY: {(rec.get('summary') or '')[:400]}\n"
            f"TEXT: {body}"
        )
    return "\n\n".join(blocks) or "(no sources gathered yet)"


def apply_patches(text: str, patches: list[dict]) -> tuple[str, int, list[str]]:
    """Apply surgical replacement hunks without ever regenerating the report.

    Supported hunk shapes:
      {"find": "...", "replace": "..."}   (also "old"/"new")
      {"heading": "## ...", "append": "..."}  (insert before next H2 / EOF)
      {"append": "..."}                    (append to end of report)

    Returns (new_text, applied_count, errors). A missing `find` is reported as
    an error rather than silently skipped so the orchestrator can retry.
    """
    result = text
    applied = 0
    errors: list[str] = []
    for i, patch in enumerate(patches):
        if not isinstance(patch, dict):
            errors.append(f"patch {i}: not an object")
            continue
        find = patch.get("find", patch.get("old", patch.get("search")))
        replace = patch.get("replace", patch.get("new", patch.get("replacement")))
        heading = patch.get("heading")
        append = patch.get("append")
        if isinstance(find, str) and find and isinstance(replace, str):
            if find not in result:
                errors.append(f"patch {i}: anchor not found: {find[:80]!r}")
                continue
            result = result.replace(find, replace, 1)
            applied += 1
        elif isinstance(heading, str) and heading and isinstance(append, str):
            idx = result.find(heading)
            if idx == -1:
                errors.append(f"patch {i}: heading not found: {heading[:80]!r}")
                continue
            nxt = result.find("\n## ", idx + len(heading))
            insert_at = nxt if nxt != -1 else len(result)
            result = result[:insert_at].rstrip() + "\n\n" + append.strip() + "\n" + result[insert_at:]
            applied += 1
        elif append is not None and not heading:
            result = result.rstrip() + "\n\n" + str(append).strip() + "\n"
            applied += 1
        else:
            errors.append(f"patch {i}: unrecognised patch shape")
    return result, applied, errors


def missing_headings(report: str, required: list[str]) -> list[str]:
    return [h for h in required if isinstance(h, str) and h and h not in report]


def as_list(value, *, key: str | None = None) -> list:
    """Coerce a model JSON field into a list of dicts/strings."""
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for candidate in ([key] if key else []) + ["findings", "items", "results", "data", "recommendations", "loci", "queries", "contradictions"]:
            if candidate in value and isinstance(value[candidate], list):
                return value[candidate]
        return [value]
    return []
