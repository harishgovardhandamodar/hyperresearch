# Local-AI-only mode

This fork adds a self-contained Python runner that executes the full
hyperresearch pipeline using **only local LLM and embedding inference** on
`axiom-dgx` / `axiom-01-dgx` (through the `fox-services` OpenAI-compatible
gateway on port 8210, or a local vLLM/Ollama `/v1` endpoint). Claude Code,
Codex, API keys and cloud AI providers are not required.

The upstream Claude Code / Codex install targets remain untouched and usable.

## Quickstart

```bash
# Python 3.11–3.13 (uv recommended; system Python 3.14 is unsupported upstream)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Initialize a local-only vault (public web + local inference configured)
.venv/bin/hpr local init ./my-research

# Verify the local gateways, models, embeddings and public source APIs
.venv/bin/hpr local doctor

# Run the pipeline
.venv/bin/hpr local run "How do KV-cache compression methods affect long-context inference?" \
  --vault ./my-research --profile local
```

Results land in the canonical upstream locations:
`my-research/research/notes/final_report_<vault_tag>.md` and
`my-research/research/runs/<vault_tag>/` (manifest, step artifacts, and
`events.jsonl`). `hpr local status <vault_tag> --verify` or
`hpr run finish <vault_tag> --json` runs the upstream ship gate.

## Endpoints and failover

Default `[local_ai] base_urls`, tried in priority order on every request:

1. `http://axiom-dgx:8210/v1` (primary — `fox-services` gateway)
2. `http://axiom-01-dgx:8210/v1` (failover)

Default model: `qwen4:35b-a3b-q4_K_M`. Default embedding model:
`nomic-embed-text:latest` (768 dims). Set `[embeddings] provider = "local"` to
enable local semantic search (`hpr embed sync`, `hpr search --semantic`).

Any OpenAI-compatible local endpoint works. Override via env vars or flags:

```bash
export HYPERRESEARCH_LOCAL_BASE_URLS="http://localhost:8000/v1,http://axiom-01-dgx:8210/v1"
export HYPERRESEARCH_LOCAL_MODEL="qwen3.8:27b"
export HYPERRESEARCH_LOCAL_EMBED_MODEL="nomic-embed-text:latest"
# or per invocation:
hpr local run "..." --base-url http://axiom-dgx:11434/v1 --model qwen3.8:27b
```

[local_ai] configuration (written into `.hyperresearch/config.toml`):

```toml
[local_ai]
enabled = true
local_only = true
base_urls = ["http://axiom-dgx:8210/v1", "http://axiom-01-dgx:8210/v1"]
default_model = "qwen4:35b-a3b-q4_K_M"
embedding_model = "nomic-embed-text:latest"
allowed_hosts = ["axiom-dgx", "axiom-01-dgx", "localhost", "127.0.0.1", "::1"]
timeout_s = 900.0
connect_timeout_s = 10.0
max_retries = 2
concurrency = 4
temperature = 0.3
max_tokens = 8192

[local_ai.models]
# Per-role overrides; unset roles inherit default_model.
draft = "qwen4:35b-a3b-q4_K_M"
critic = "qwen4:35b-a3b-q4_K_M"
```

The client handles reasoning-model responses (Ollama `reasoning` /
`reasoning_content`), automatically doubles `max_tokens` once when a reasoning
model exhausts its budget without producing content, retries transient failures,
and fails over to the next configured node. JSON replies are parsed from fences
or prose, with one repair round on malformed output.

## Local-only policy guard

`local_only = true` (default) is enforced before any request is sent:

- **Inference URLs** must resolve to an allowed local host (`axiom-dgx`,
  `axiom-01-dgx`, `localhost`, `127.0.0.1`, `::1`, or entries added to
  `allowed_hosts`).
- **Model IDs** matching hosted patterns (`claude-*`, `gpt-*`, `gemini-*`,
  `*:cloud`, `voyage-*`, `text-embedding-3-*`, …) are refused. This blocks the
  `minimax-m3.1-flash:cloud` route advertised by the gateway.
- **Web providers** using hosted AI search (`exa`, `tavily`, `firecrawl`,
  `parallel`, `webrouter`, …) are refused in `web/base.py` when
  `HYPERRESEARCH_LOCAL_ONLY=1` (set automatically for every `hpr local`
  subcommand).

Public, non-AI research sources remain available: the upstream `scholar`
registry (OpenAlex, Crossref, CORE, DOAB, RePEc, ClinicalTrials.gov, SEC
EDGAR, FRED), Wikipedia search, DuckDuckGo HTML (best-effort), and direct
HTML/PDF fetching via `builtin` / `crawl4ai`. Hosted embedding providers
(`voyage`, `openai`) are blocked when `HYPERRESEARCH_LOCAL_ONLY=1`; use
`[embeddings] provider = "local"`.

Export `HYPERRESEARCH_LOCAL_ONLY=1` to apply the same guard to plain upstream
commands (`hpr fetch`, `hpr embed sync`, …). Set `local_only = false` in
`[local_ai]` or `HYPERRESEARCH_LOCAL_ONLY=0` only if you deliberately want to
allow remote inference.

## Local pipeline profiles

Defined in `hyperresearch.local.profiles` and registered into a vault's
`[profile.*]` overlays on first local run (so plain `hpr run finish` resolves
them too). Upstream's built-in profile list is unchanged.

| Profile | Steps | Sources | Drafts | Est. time |
|---|---|---|---|---|
| `local-light` | 1, 2, 10, 15, 16 | 8–18 | 1 | ~5–15 min |
| `local` | all 16 + 14.5 | 20–35 | 3 + 4 critics | ~20–45 min |
| `local-premier` | all 16 + 14.5 | 35–60 | 3 + 4 critics | ~45–90 min |

These size the upstream envelopes for local hardware while keeping every
artifact and ship-gate check. For long questions, step 1 may reclassify the
run as `light` (5 steps) or `full`; use `--tier full` to force the full path.

## CLI reference

```bash
hpr local init [PATH]             # initialize a local-only vault
hpr local config [--json]         # show effective settings + policy errors
hpr local doctor [--json]         # probe endpoints, chat, embeddings, public APIs
hpr local profiles [--json]       # list local profiles
hpr local run "<question>"        # run the full pipeline + ship gate
    [--vault PATH] [--tag TAG] [--profile local|local-light|local-premier]
    [--tier light|full] [--max-sources N] [--base-url URL] [--model ID]
    [--dry-run] [--resume] [--json] [--quiet]
hpr local status <vault_tag> [--verify] [--json]
```

`--dry-run` bootstraps the run, decomposes the query and prints the planned
discovery queries without fetching sources or drafting. `--resume` skips steps
already marked `done` in the manifest with their artifacts present.

## Dashboard (OpenWebUI)

`dashboard/` ships a Docker Compose deployment pairing OpenWebUI chat
(against the same local gateway) with a small FastAPI service that runs
`hpr local` pipelines in the background and exposes run status, ship-gate
verification and reports. An OpenWebUI Tool lets chat start runs, poll
progress, resume failures and fetch finished reports:

```bash
cd dashboard && cp .env.example .env && docker compose up -d --build
# -> http://<this-host>:3000 (see dashboard/README.md)
```

## Tests

```bash
.venv/bin/pytest -q tests/test_local tests/test_dashboard
.venv/bin/pytest -q   # full upstream suite + local suite
```

Local tests use `httpx.MockTransport` and monkeypatched embeddings; they never
call a real LLM or hosted API.
