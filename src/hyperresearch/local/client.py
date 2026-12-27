"""OpenAI-compatible client for local fox-services / vLLM gateways.

Talks only to the configured local `/v1` endpoints (with failover across
axiom-dgx and axiom-01-dgx), supports reasoning-model responses, robust JSON
extraction, and local embeddings. Every request URL passes the local-only
guard before it is sent.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx

from hyperresearch.local.config import ResolvedLocalConfig
from hyperresearch.local.guard import assert_local_model, assert_local_url


class LocalInferenceError(RuntimeError):
    """All configured local endpoints failed, or returned an unusable reply."""


@dataclass
class ChatResult:
    content: str
    model: str
    base_url: str
    reasoning: str = ""
    usage: dict = field(default_factory=dict)
    finish_reason: str = ""


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str) -> object:
    """Parse JSON from a model reply, tolerating prose and code fences."""
    raw = text.strip()
    if not raw:
        raise ValueError("empty model reply")
    fenced = _FENCE_RE.search(raw)
    candidates = [raw]
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        # Find the first balanced {...} or [...] block in prose.
        for opener, closer in (("{", "}"), ("[", "]")):
            start = candidate.find(opener)
            if start == -1:
                continue
            depth = 0
            in_str = False
            escaped = False
            for i in range(start, len(candidate)):
                ch = candidate[i]
                if in_str:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        snippet = candidate[start : i + 1]
                        try:
                            return json.loads(snippet)
                        except json.JSONDecodeError:
                            break
    raise ValueError("no valid JSON object/array in model reply")


class LocalLLMClient:
    """Thread-safe OpenAI-compatible client with endpoint failover."""

    def __init__(self, config: ResolvedLocalConfig | None = None, *, transport=None):
        self.config = config or ResolvedLocalConfig.from_env()
        self._urls = list(self.config.base_urls)
        self._client = httpx.Client(
            timeout=httpx.Timeout(
                self.config.settings.timeout_s,
                connect=self.config.settings.connect_timeout_s,
            ),
            follow_redirects=False,
            transport=transport,
        )
        self._headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            self._headers["Authorization"] = f"Bearer {self.config.api_key}"

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LocalLLMClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ordered_urls(self) -> list[str]:
        """Configured priority order: primary node, then failover nodes."""
        return list(self._urls)

    def models(self) -> dict[str, list[str]]:
        """Probe /models on every configured node. Unreachable nodes get []."""
        out: dict[str, list[str]] = {}
        for base in self._urls:
            assert_local_url(base, self.config.settings)
            try:
                resp = self._client.get(f"{base}/models", headers=self._headers, timeout=10.0)
                resp.raise_for_status()
                data = resp.json()
                out[base] = sorted(
                    m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)
                )
            except Exception:
                out[base] = []
        return out

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        role: str = "general",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        json_mode: bool = False,
    ) -> ChatResult:
        model_id = assert_local_model(
            model or self.config.model_for(role), self.config.settings
        )
        payload: dict = {
            "model": model_id,
            "messages": messages,
            "temperature": self.config.settings.temperature if temperature is None else temperature,
            "max_tokens": self.config.settings.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        errors: list[str] = []
        urls = self._ordered_urls()
        for base in urls:
            assert_local_url(base, self.config.settings)
            empty_rounds = 0
            for attempt in range(self.config.settings.max_retries + 1):
                try:
                    resp = self._client.post(
                        f"{base}/chat/completions", json=payload, headers=self._headers
                    )
                    # Some Ollama-compatible gateways reject response_format.
                    if resp.status_code == 400 and json_mode and "response_format" in payload:
                        payload.pop("response_format")
                        continue
                    resp.raise_for_status()
                    result = self._parse_chat(resp.json(), base)
                    # Reasoning models can spend the whole token budget thinking.
                    # Retry once with more room before giving up.
                    if not result.content and result.reasoning and result.finish_reason == "length":
                        bigger = min(32768, int(payload["max_tokens"]) * 2)
                        if bigger > int(payload["max_tokens"]):
                            payload["max_tokens"] = bigger
                            continue
                    # Some gateways occasionally return an empty content with a
                    # `stop` finish reason. Retry once before moving on.
                    if not result.content and empty_rounds < 2:
                        empty_rounds += 1
                        if json_mode and "response_format" in payload:
                            payload.pop("response_format")
                        continue
                    return result
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                    errors.append(f"{base} (attempt {attempt + 1}): {exc}")
                    if isinstance(exc, httpx.HTTPStatusError) and 400 <= exc.response.status_code < 500:
                        break  # don't retry a bad request against this node
                    if attempt < self.config.settings.max_retries:
                        time.sleep(min(2 ** attempt, 4))
                    else:
                        break
        raise LocalInferenceError(
            "local chat completion failed on all endpoints: " + " | ".join(errors[-6:])
        )

    @staticmethod
    def _parse_chat(data: dict, base: str) -> ChatResult:
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("no choices in chat completion response")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if isinstance(content, list):  # vLLM content parts
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict)
            )
        return ChatResult(
            content=content.strip(),
            model=str(data.get("model", "")),
            base_url=base,
            reasoning=reasoning.strip() if isinstance(reasoning, str) else "",
            usage=data.get("usage") or {},
            finish_reason=str(choice.get("finish_reason") or ""),
        )

    def json_chat(
        self,
        messages: list[dict[str, str]],
        *,
        role: str = "general",
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> object:
        """Chat with a JSON-only contract and one repair round if parsing fails."""
        system = (
            "Respond with a single valid JSON value and nothing else. "
            "Do not wrap it in Markdown fences or add commentary."
        )
        msgs = [{"role": "system", "content": system}, *messages]
        last_text = ""
        last_result: ChatResult | None = None
        for attempt in range(2):
            result = self.chat(
                msgs,
                role=role,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            last_result = result
            last_text = result.content
            try:
                return extract_json(last_text)
            except ValueError:
                # Reasoning models sometimes put the JSON in the reasoning
                # trace while leaving `content` empty.
                if not last_text and result.reasoning:
                    try:
                        return extract_json(result.reasoning)
                    except ValueError:
                        pass
                if attempt == 0:
                    msgs.append({"role": "assistant", "content": last_text})
                    msgs.append({
                        "role": "user",
                        "content": "Your previous reply was not valid JSON. "
                                   "Return ONLY the corrected JSON value now.",
                    })
        diag = ""
        if last_result is not None:
            diag = (
                f" [model={last_result.model!r} base_url={last_result.base_url!r} "
                f"finish_reason={last_result.finish_reason!r} "
                f"reasoning_chars={len(last_result.reasoning)} usage={last_result.usage}]"
            )
        raise LocalInferenceError(
            f"local model did not return parseable JSON (last 300 chars): {last_text[-300:]!r}{diag}"
        )

    def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        model_id = assert_local_model(
            model or self.config.embedding_model, self.config.settings
        )
        payload = {"model": model_id, "input": texts}
        errors: list[str] = []
        for base in self._ordered_urls():
            assert_local_url(base, self.config.settings)
            try:
                resp = self._client.post(
                    f"{base}/embeddings", json=payload, headers=self._headers
                )
                resp.raise_for_status()
                data = resp.json().get("data") or []
                ordered = sorted(data, key=lambda d: d.get("index", 0))
                return [list(d["embedding"]) for d in ordered]
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                errors.append(f"{base}: {exc}")
        raise LocalInferenceError("local embeddings failed: " + " | ".join(errors))
