# fox-hyperresearch dashboard (OpenWebUI)

A LAN-facing [OpenWebUI](https://github.com/open-webui/open-webui) chat front
end for this fork, wired to the **local-only** hyperresearch pipeline:

- **Chat** talks to the fox-services gateway on `axiom-dgx:8210/v1`
  (fallback `axiom-01-dgx:8210/v1`) — same local models as `hpr local run`.
- A small FastAPI service (`hyperresearch-api`, `src/hyperresearch/dashboard/`)
  executes `hpr local` runs in the background and exposes run status,
  events, ship-gate verification and finished reports over HTTP.
- An OpenWebUI **Tool** (`openwebui/hyperresearch_tools.py`) lets the chat
  model start runs, poll status, fetch reports and resume failures.
  Runs/reports land in the vault (`research/runs/<tag>/`,
  `research/notes/final_report_<tag>.md`) exactly as with the CLI.

No cloud AI anywhere: the pipeline enforces the `[local_ai]` local-only
guard (see `../docs/local-ai.md`).

Two front ends share the API service:

- **OpenWebUI chat** on `:3000` with the `fox-hyperresearch` tool + preset.
- **Pipeline dashboard** on `:3001` (branded ASK → PLAN → GATHER → VERIFY →
  REPORT header with gradient progress bar, live terminal streaming run
  events, run list and rendered reports). It is unauthenticated like the
  `:8210` gateway — LAN use only.

## Quickstart

```bash
cd dashboard
cp .env.example .env     # set OPENWEBUI_ADMIN_PASSWORD; adjust vault/IPs as needed
docker compose up -d --build
```

On first up, the one-shot `provisioner` service automatically:

1. creates the admin account from `OPENWEBUI_ADMIN_EMAIL/PASSWORD` in
   `.env` (first signup becomes admin; OpenWebUI then disables further
   signups),
2. imports the **fox-hyperresearch** Tool (Workspace → Tools), and
3. creates the **fox-hyperresearch** workspace model preset
   (`qwen4:35b-a3b-q4_K_M` base, tool attached) in the model picker.

Then open `http://<this-host>:3000`, sign in with that admin, select the
**fox-hyperresearch** preset (or any model with the tool toggled on via
“+”), and ask, for example:

> Research how KV-cache compression methods affect long-context
> transformer inference, using local-light.

The model calls `start_research`, then `get_run_status` /
`get_run_report` when you ask for progress or results. Runs take
~5–45 minutes depending on profile; status is also on disk at any time
(`hpr local status <tag> --vault <vault> --verify`).

Already created an admin by hand? Set `OPENWEBUI_ADMIN_*` in `.env` to that
account and re-run `docker compose run --rm provisioner` to (re)import the
tool, or paste `openwebui/hyperresearch_tools.py` into
Workspace → Tools → Create Tool yourself. Check `docker compose logs
provisioner` if the tool/preset don’t appear.

## Configuration

All knobs live in `dashboard/.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `OPENWEBUI_PORT` | `3000` | Host port for the web UI |
| `ENABLE_SIGNUP` | `true` | Needed only for the provisioner's first signup (auto-disabled after) |
| `OPENWEBUI_ADMIN_EMAIL/PASSWORD` | — | Admin the provisioner creates/uses; set a real password before first up |
| `HYPERRESEARCH_BASE_MODEL` | `qwen4:35b-a3b-q4_K_M` | Base model for the workspace preset |
| `HYPERRESEARCH_VAULT` | `./vault` | Vault dir on the host, mounted at `/vault` (created on first run) |
| `HYPERRESEARCH_LOCAL_BASE_URLS` | axiom-dgx, axiom-01-dgx | Inference gateways (local-only enforced) |
| `AXIOM_DGX_IP` / `AXIOM_01_DGX_IP` | `192.168.1.63` / `.219` | LAN IPs mapped via `extra_hosts` |

Point the vault at an existing vault (e.g. an absolute path) to browse its
past runs/reports from chat. The default `./vault` is a fresh vault managed
by the dashboard.

## API reference (compose-internal)

Base URL inside the compose network: `http://hyperresearch-api:8000`;
from the host/LAN: `http://<this-host>:3001` (the branded dashboard at `/`
uses the same endpoints).

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness, vault, active runs |
| `GET /doctor` | Gateway/chat/embedding probes |
| `POST /runs` | Start a run (202; 409 if one is already active) |
| `GET /runs` | List runs with status + report availability |
| `GET /runs/{tag}` | Manifest + live state for one run |
| `GET /runs/{tag}/events` | `events.jsonl` tail |
| `GET /runs/{tag}/report` | Finished report (Markdown) |
| `POST /runs/{tag}/resume` | Resume from last completed step |
| `GET /runs/{tag}/verify` | Upstream ship-gate verdict |

Request body for `POST /runs`:
`{"query": "...", "profile": "local|local-light|local-premier", "tier": "light|full|null", "max_sources": 10|null, "vault_tag": null}`

## Operations

```bash
docker compose logs -f            # follow logs
docker compose restart open-webui # after changing .env
docker compose down               # stop (data volumes kept)
docker compose down -v            # stop and wipe OpenWebUI data
```

## Troubleshooting

- **No models in the picker:** `OPENAI_API_BASE_URLS` must be
  **semicolon**-separated (OpenWebUI splits on `;`, unlike
  `HYPERRESEARCH_LOCAL_BASE_URLS` which is comma-separated) — a
  comma-joined value is stored as one invalid URL and yields zero models.
  Also check the gateway IPs in `.env`
  (`AXIOM_DGX_IP`) — containers resolve `axiom-dgx` via `extra_hosts`, not
  LAN DNS. Verify with
  `docker compose exec open-webui python -c "import urllib.request; print(urllib.request.urlopen('http://axiom-dgx:8210/v1/models').status)"`.
- **No “fox-hyperresearch” in Workspace → Tools / model picker:** check
  `docker compose logs provisioner`. On an existing volume it needs the
  real admin credentials in `.env` (`OPENWEBUI_ADMIN_*`) or a manual import
  (Workspace → Tools → Create Tool → paste `openwebui/hyperresearch_tools.py`).
  Tool methods must be `async def` (OpenWebUI rejects sync tools) and
  `ENABLE_TOOL_SANDBOX=false` (compose default) so the tool can call the API.
- **Tool calls fail / model hallucinates tags:** enable the
  `fox-hyperresearch` tool for the chat (Workspace → Tools, toggle on), and
  use a tool-capable model served by the gateway. Ask for `research_doctor`
  output if unsure.
- **Run seems stuck:** pipelines are slow on local hardware (one run at a
  time). Check `GET /runs/{tag}/events` and the vault's
  `research/runs/<tag>/events.jsonl`; resume with `POST /runs/{tag}/resume`
  after a failure — completed steps are skipped.
- **Different models per role / endpoint:** set them in the vault's
  `[local_ai]` config (`<vault>/.hyperresearch/config.toml`) or via
  `HYPERRESEARCH_LOCAL_MODEL` in the API service environment.
