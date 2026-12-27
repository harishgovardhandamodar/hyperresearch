"""Public, non-AI source discovery for the local runner.

Uses only open scholarly/encyclopedic APIs (the upstream `scholar` registry:
OpenAlex, Crossref, CORE, DOAB, RePEc, ClinicalTrials.gov, SEC EDGAR, FRED)
plus Wikipedia and an optional DuckDuckGo HTML fallback. No hosted AI search
provider is ever called.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import quote, unquote, urlparse

import httpx

from hyperresearch.local.guard import assert_local_web_provider

_UA = "hyperresearch-local (local-only deep research; contact: local-operator)"


@dataclass(frozen=True)
class Candidate:
    url: str
    title: str
    snippet: str = ""
    source: str = ""
    year: int | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "url": self.url, "title": self.title, "snippet": self.snippet,
            "source": self.source, "year": self.year, "extra": dict(self.extra),
        }


def normalize_url(url: str) -> str:
    """Canonical key for dedup: drop fragment, tracking params and trailing slash."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    query = "&".join(
        p for p in parsed.query.split("&")
        if p and not p.lower().startswith(("utm_", "fbclid=", "gclid=", "ref="))
    )
    return f"{parsed.scheme}://{parsed.netloc.lower()}{parsed.path.rstrip('/')}" + (
        f"?{query}" if query else ""
    )


def scholar_candidates(
    conn, query: str, limit: int = 10, *, sources: list[str] | None = None,
) -> list[Candidate]:
    """Query the public scholarly/specialist registry and dedup with upstream merge."""
    from hyperresearch.scholar import registry
    from hyperresearch.scholar.dedup import merge_papers

    providers = registry.get_providers(list(sources) if sources else None)
    collected = []
    for prov in providers:
        try:
            collected.extend(prov.search(conn, query, limit))
        except Exception:
            continue
    if not collected:
        return []
    precedence = [p.slug for p in providers]
    merged = merge_papers(collected, precedence)
    out: list[Candidate] = []
    for paper in merged:
        url = paper.url or (f"https://doi.org/{paper.doi}" if paper.doi else "")
        if not normalize_url(url):
            continue
        out.append(Candidate(
            url=url,
            title=paper.title,
            snippet=(paper.abstract or "")[:600],
            source=paper.source,
            year=paper.year,
            extra={"doi": paper.doi, "venue": paper.venue, "work_type": paper.work_type},
        ))
    return out


def wikipedia_candidates(query: str, limit: int = 5) -> list[Candidate]:
    """Wikipedia full-text search — broad background coverage, no API key."""
    params = {
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": min(limit, 20), "format": "json", "utf8": "1",
    }
    try:
        resp = httpx.get(
            "https://en.wikipedia.org/w/api.php", params=params,
            headers={"User-Agent": _UA}, timeout=12, follow_redirects=True,
        )
        resp.raise_for_status()
        rows = resp.json().get("query", {}).get("search", [])
    except Exception:
        return []
    import re

    out = []
    for row in rows:
        title = row.get("title", "")
        if not title:
            continue
        snippet = re.sub(r"<[^>]+>", "", row.get("snippet", ""))
        out.append(Candidate(
            url=f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
            title=title,
            snippet=snippet[:600],
            source="wikipedia",
        ))
    return out


def duckduckgo_candidates(query: str, limit: int = 10) -> list[Candidate]:
    """Best-effort public HTML search. Returns [] on botchallenges (HTTP 202)."""
    try:
        resp = httpx.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": _UA},
            timeout=12,
            follow_redirects=True,
        )
        if resp.status_code != 200:
            return []
    except Exception:
        return []
    import re
    from html import unescape

    out: list[Candidate] = []
    pattern = re.compile(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S
    )
    for href, title in pattern.findall(resp.text)[:limit]:
        href = unescape(href)
        if "uddg=" in href:
            parsed = urlparse(href)
            from urllib.parse import parse_qs

            targets = parse_qs(parsed.query).get("uddg", [])
            if targets:
                href = unquote(targets[0])
        title = re.sub(r"<[^>]+>", "", unescape(title)).strip()
        if normalize_url(href):
            out.append(Candidate(url=href, title=title, source="duckduckgo"))
    return out


def discover(
    conn,
    query: str,
    limit: int = 10,
    *,
    sources: list[str] | None = None,
    include_web: bool = True,
) -> list[Candidate]:
    """Merge all public discovery channels, deduped by normalized URL."""
    assert_local_web_provider("builtin")
    results: list[Candidate] = []
    results.extend(scholar_candidates(conn, query, limit=limit, sources=sources))
    results.extend(wikipedia_candidates(query, limit=min(5, limit)))
    if include_web:
        results.extend(duckduckgo_candidates(query, limit=min(limit, 10)))

    seen: set[str] = set()
    unique: list[Candidate] = []
    for cand in results:
        key = normalize_url(cand.url)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(cand)
    return unique[:limit]
