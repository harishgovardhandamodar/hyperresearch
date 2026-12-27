"""Import finished hyperresearch reports into OpenWebUI Knowledge.

    python3 dashboard/import_reports.py [--attach-preset]

Creates (or finds) the "fox-hyperresearch reports" knowledge base, uploads
every `research/notes/final_report_*.md` from the vault that is not already
there, waits for embedding/processing, and optionally attaches the knowledge
base to the `fox-hyperresearch` workspace preset so chats using that preset
search the reports automatically.

Auth: `OPENWEBUI_API_KEY` (Bearer) if set, else sign in with
`OPENWEBUI_ADMIN_EMAIL` / `OPENWEBUI_ADMIN_PASSWORD`. `OPENWEBUI_URL`
defaults to http://127.0.0.1:3000 (host-side); set http://open-webui:8080
when running inside the compose network. Vault defaults to ./vault next to
this script (`HYPERRESEARCH_VAULT` overrides). Stdlib only; idempotent.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

KNOWLEDGE_NAME = "fox-hyperresearch reports"
PRESET_ID = "fox-hyperresearch"


def find_reports(vault: Path) -> list[Path]:
    notes = vault / "research" / "notes"
    if not notes.is_dir():
        return []
    return sorted(notes.glob("final_report_*.md"))


def build_multipart(filename: str, data: bytes, content_type: str = "text/markdown") -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(),
            data,
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return body, f"multipart/form-data; boundary={boundary}"


def knowledge_item(knowledge: dict) -> dict:
    return {
        "id": knowledge.get("id"),
        "name": knowledge.get("name") or KNOWLEDGE_NAME,
        "description": knowledge.get("description") or "",
        "type": "knowledge",
    }


class OpenWebUIClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token: str | None = os.environ.get("OPENWEBUI_API_KEY") or None

    def request(self, method: str, path: str, body: dict | None = None, *, raw: bytes | None = None, content_type: str | None = None, timeout: float = 60.0):
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = raw
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_text = resp.read().decode()
                return resp.status, (json.loads(raw_text) if raw_text else {})
        except urllib.error.HTTPError as exc:
            raw_text = exc.read().decode(errors="replace")
            try:
                payload = json.loads(raw_text) if raw_text else {}
            except json.JSONDecodeError:
                payload = {"detail": raw_text[:300]}
            return exc.code, payload

    def signin(self, email: str, password: str) -> None:
        status, payload = self.request("POST", "/api/v1/auths/signin", {"email": email, "password": password})
        if status != 200 or not payload.get("token"):
            raise SystemExit(f"signin failed (HTTP {status}): {str(payload)[:300]}")
        self.token = str(payload["token"])


def _existing_filenames(client: OpenWebUIClient, knowledge_id: str) -> set[str]:
    _status, payload = client.request("GET", f"/api/v1/knowledge/{knowledge_id}/files?limit=200")
    names: set[str] = set()
    items = payload.get("items") if isinstance(payload, dict) else payload
    for item in items or []:
        if not isinstance(item, dict):
            continue
        for candidate in (
            item.get("name"),
            (item.get("meta") or {}).get("name"),
            (item.get("file") or {}).get("name"),
        ):
            if candidate:
                names.add(str(candidate))
    return names


def _wait_processed(client: OpenWebUIClient, knowledge_id: str, timeout_s: float = 600.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        _s, pending = client.request("GET", f"/api/v1/knowledge/{knowledge_id}/files/pending")
        if pending in ([], {}, None):
            break
        time.sleep(3)
    _s, failed = client.request("GET", f"/api/v1/knowledge/{knowledge_id}/files/failed")
    if failed:
        print(f"WARNING: some files failed processing: {str(failed)[:300]}", flush=True)


def import_reports(client: OpenWebUIClient, vault: Path, *, attach_preset: bool) -> dict:
    reports = find_reports(vault)
    if not reports:
        return {"reports_found": 0, "uploaded": [], "knowledge_id": None}

    _s, listing = client.request("GET", "/api/v1/knowledge/")
    items = listing if isinstance(listing, list) else (listing.get("items") or [])
    knowledge = next((k for k in items if isinstance(k, dict) and k.get("name") == KNOWLEDGE_NAME), None)
    if knowledge is None:
        status, knowledge = client.request(
            "POST",
            "/api/v1/knowledge/create",
            {"name": KNOWLEDGE_NAME, "description": "Finished hyperresearch reports from the local-AI pipeline (vault research/notes)."},
        )
        if status >= 400 or not knowledge.get("id"):
            raise SystemExit(f"knowledge create failed (HTTP {status}): {str(knowledge)[:300]}")
    knowledge_id = str(knowledge["id"])
    existing = _existing_filenames(client, knowledge_id)

    uploaded: list[str] = []
    for path in reports:
        if path.name in existing:
            continue
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "text/markdown"
        body, header = build_multipart(path.name, data, ctype)
        status, payload = client.request("POST", "/api/v1/files/", raw=body, content_type=header, timeout=120)
        file_id = payload.get("id") if isinstance(payload, dict) else None
        if status >= 400 or not file_id:
            raise SystemExit(f"upload of {path.name} failed (HTTP {status}): {str(payload)[:300]}")
        status, payload = client.request("POST", f"/api/v1/knowledge/{knowledge_id}/file/add", {"file_id": file_id})
        if status >= 400:
            raise SystemExit(f"adding {path.name} to knowledge failed (HTTP {status}): {str(payload)[:300]}")
        uploaded.append(path.name)
        print(f"uploaded {path.name}", flush=True)

    if uploaded:
        _wait_processed(client, knowledge_id)

    if attach_preset:
        status, preset = client.request("GET", f"/api/v1/models/model?id={PRESET_ID}")
        if status == 200 and isinstance(preset, dict):
            meta = dict(preset.get("meta") or {})
            meta["knowledge"] = [knowledge_item(knowledge)]
            form = {
                "id": preset.get("id") or PRESET_ID,
                "base_model_id": preset.get("base_model_id"),
                "name": preset.get("name") or PRESET_ID,
                "meta": meta,
                "params": preset.get("params") or {},
                "is_active": preset.get("is_active", True),
            }
            status, payload = client.request("POST", "/api/v1/models/model/update", form)
            print(f"preset knowledge attach: HTTP {status}", flush=True)
            if status >= 400:
                print(f"WARNING: preset update failed: {str(payload)[:300]}", flush=True)
        else:
            print(f"WARNING: preset {PRESET_ID} not found (HTTP {status}); knowledge imported without attach", flush=True)

    return {"reports_found": len(reports), "uploaded": uploaded, "knowledge_id": knowledge_id, "knowledge_name": KNOWLEDGE_NAME}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", default=os.environ.get("HYPERRESEARCH_VAULT") or str(Path(__file__).resolve().parent / "vault"))
    parser.add_argument("--url", default=os.environ.get("OPENWEBUI_URL", "http://127.0.0.1:3000"))
    parser.add_argument("--attach-preset", action="store_true", help="attach the knowledge base to the fox-hyperresearch preset")
    args = parser.parse_args(argv)

    client = OpenWebUIClient(args.url)
    if not client.token:
        email = os.environ.get("OPENWEBUI_ADMIN_EMAIL", "")
        password = os.environ.get("OPENWEBUI_ADMIN_PASSWORD", "")
        if not email or not password:
            print("Set OPENWEBUI_API_KEY or OPENWEBUI_ADMIN_EMAIL/PASSWORD.", file=sys.stderr)
            return 2
        client.signin(email, password)

    result = import_reports(client, Path(args.vault), attach_preset=args.attach_preset)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
