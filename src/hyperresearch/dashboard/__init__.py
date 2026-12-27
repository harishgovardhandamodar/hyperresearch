"""OpenWebUI dashboard backend for hyperresearch (local-AI-only).

A small FastAPI service that wraps `hyperresearch.local.runner.LocalPipeline`:
starts research runs in a background thread and exposes run status, events,
ship-gate verification and finished reports over HTTP. OpenWebUI (chat) talks
to the local LLM gateway directly; its Tools plugin calls this service to
start/inspect runs. See `dashboard/README.md`.
"""

from __future__ import annotations
