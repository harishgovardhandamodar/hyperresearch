"""Local-AI-only engine for hyperresearch.

Runs the V8 pipeline against OpenAI-compatible local inference endpoints
(fox-services / vLLM / Ollama on axiom-dgx and axiom-01-dgx) without requiring
Claude Code, Codex, or any hosted LLM API.
"""

from hyperresearch.local.guard import LocalOnlyError

__all__ = ["LocalOnlyError"]
