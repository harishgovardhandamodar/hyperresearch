"""Provision fox-hyperresearch into OpenWebUI over its HTTP API (idempotent).

Runs as the compose `provisioner` service on `docker compose up`:

1. Waits for OpenWebUI, then signs in as the admin from the environment
   (`OPENWEBUI_ADMIN_EMAIL` / `OPENWEBUI_ADMIN_PASSWORD`). If no account
   exists yet, the first signup creates the admin (OpenWebUI then disables
   further signups automatically).
2. Creates (or updates) the `fox_hyperresearch` custom Tool from
   `openwebui/hyperresearch_tools.py`.
3. Creates the `fox-hyperresearch` workspace model preset based on the
   configured local model, with the tool attached (`meta.toolIds`), so the
   integration is visible in the model picker and ready to use in chat.

Requires outbound access only to the OpenWebUI container itself. If an
admin already exists with different credentials, set the env vars to that
account (the tool update is then applied) or import the tool manually via
Workspace -> Tools. Stdlib only; safe to re-run.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

OPENWEBUI_URL = os.environ.get("OPENWEBUI_URL", "http://open-webui:8080").rstrip("/")
TOOL_FILE = os.environ.get("TOOL_FILE", "/tools/hyperresearch_tools.py")
TOOL_ID = "fox_hyperresearch"
TOOL_NAME = "fox-hyperresearch"
PRESET_ID = "fox-hyperresearch"
BASE_MODEL = os.environ.get("HYPERRESEARCH_BASE_MODEL", "qwen4:35b-a3b-q4_K_M")
ADMIN_EMAIL = os.environ.get("OPENWEBUI_ADMIN_EMAIL", "").strip()
ADMIN_PASSWORD = os.environ.get("OPENWEBUI_ADMIN_PASSWORD", "")
ADMIN_NAME = os.environ.get("OPENWEBUI_ADMIN_NAME", "Fox")
TIMEOUT_S = float(os.environ.get("PROVISION_TIMEOUT_S", "300"))


def _request(method: str, path: str, body: dict | None = None, token: str | None = None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{OPENWEBUI_URL}{path}", data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            payload = {"detail": raw[:300]}
        return exc.code, payload


def wait_for_openwebui() -> None:
    deadline = time.time() + TIMEOUT_S
    while time.time() < deadline:
        try:
            status, _ = _request("GET", "/api/config", timeout=5)
            if status == 200:
                print("open-webui is up", flush=True)
                return
        except Exception:
            pass
        time.sleep(3)
    raise SystemExit(f"timed out waiting for OpenWebUI at {OPENWEBUI_URL}")


def authenticate() -> str:
    if not ADMIN_EMAIL or not ADMIN_PASSWORD or ADMIN_PASSWORD == "change-me-now":
        raise SystemExit(
            "OPENWEBUI_ADMIN_EMAIL / OPENWEBUI_ADMIN_PASSWORD are not set in dashboard/.env. "
            "Set them before first `docker compose up` (the first signup becomes the admin), "
            "or import openwebui/hyperresearch_tools.py manually via Workspace -> Tools."
        )
    status, payload = _request(
        "POST", "/api/v1/auths/signin", {"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}
    )
    if status == 200 and payload.get("token"):
        print("signed in as existing admin", flush=True)
        return str(payload["token"])

    status, payload = _request(
        "POST",
        "/api/v1/auths/signup",
        {"name": ADMIN_NAME, "email": ADMIN_EMAIL, "password": ADMIN_PASSWORD, "profile_image_url": ""},
    )
    if status in (200, 201) and payload.get("token"):
        print("created admin account (first signup); further signups are now disabled", flush=True)
        return str(payload["token"])
    raise SystemExit(
        f"could not sign in ({status}: {str(payload)[:200]}) or sign up. "
        "If an admin already exists, set OPENWEBUI_ADMIN_EMAIL/PASSWORD in dashboard/.env "
        "to that account and re-run, or import the tool manually (Workspace -> Tools)."
    )


def tool_form(content: str) -> dict:
    return {
        "id": TOOL_ID,
        "name": TOOL_NAME,
        "content": content,
        "meta": {"description": "Start and inspect local-AI hyperresearch runs from chat."},
    }


def preset_form() -> dict:
    return {
        "id": PRESET_ID,
        "base_model_id": BASE_MODEL,
        "name": PRESET_ID,
        "meta": {
            "description": "Local-AI hyperresearch deep-research pipeline (axiom-dgx) with run tools attached.",
            "toolIds": [TOOL_ID],
        },
        "params": {},
    }


def provision_tool(token: str, content: str) -> None:
    status, tools = _request("GET", "/api/v1/tools/list", token=token)
    ids = {t.get("id") for t in tools} if isinstance(tools, list) else set()
    if TOOL_ID in ids:
        status, payload = _request("POST", f"/api/v1/tools/id/{TOOL_ID}/update", tool_form(content), token=token)
        print(f"tool updated: HTTP {status}", flush=True)
    else:
        status, payload = _request("POST", "/api/v1/tools/create", tool_form(content), token=token)
        print(f"tool created: HTTP {status}", flush=True)
    if status >= 400:
        raise SystemExit(f"tool provisioning failed: {str(payload)[:400]}")


def provision_preset(token: str) -> None:
    status, models = _request("GET", "/api/v1/models/all", token=token)
    ids = {m.get("id") for m in models} if isinstance(models, list) else set()
    if PRESET_ID in ids:
        print("workspace preset already exists, skipping", flush=True)
        return
    status, payload = _request("POST", "/api/v1/models/create", preset_form(), token=token)
    print(f"workspace preset created: HTTP {status}", flush=True)
    if status >= 400:
        # Non-fatal: the tool still works when toggled manually in chat.
        print(f"WARNING: preset creation failed ({str(payload)[:300]}); tool is still usable via the + tools toggle", flush=True)


def main() -> int:
    wait_for_openwebui()
    token = authenticate()
    with open(TOOL_FILE, encoding="utf-8") as fh:
        content = fh.read()
    provision_tool(token, content)
    provision_preset(token)
    print("fox-hyperresearch provisioning complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
