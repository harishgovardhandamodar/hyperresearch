"""Local OpenAI-compatible client tests — offline via httpx MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from hyperresearch.local.client import LocalLLMClient, extract_json
from hyperresearch.local.config import ResolvedLocalConfig
from hyperresearch.local.guard import LocalOnlyError


def _config(tmp_path, urls=None):
    return ResolvedLocalConfig.load(
        tmp_path / "config.toml",
        base_urls=urls or ["http://axiom-dgx:8210/v1", "http://axiom-01-dgx:8210/v1"],
    )


class TestExtractJson:
    def test_plain_json(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_fenced_json(self):
        assert extract_json('```json\n[1, 2]\n```') == [1, 2]

    def test_embedded_in_prose(self):
        text = 'Here is the result:\n{"findings": [{"severity": "major"}]}\nHope that helps.'
        assert extract_json(text) == {"findings": [{"severity": "major"}]}

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            extract_json("no json here")


class TestLocalLLMClient:
    def test_chat_with_reasoning_field(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.host == "axiom-dgx"
            assert json.loads(request.content)["model"] == "qwen4:35b-a3b-q4_K_M"
            return httpx.Response(200, json={
                "model": "qwen4:35b-a3b-q4_K_M",
                "choices": [{"message": {
                    "role": "assistant", "content": "42", "reasoning": "thought about it"
                }, "finish_reason": "stop"}],
                "usage": {"total_tokens": 30},
            })

        with LocalLLMClient(_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
            result = client.chat([{"role": "user", "content": "6*7?"}])
            assert result.content == "42"
            assert result.reasoning == "thought about it"
            assert result.usage["total_tokens"] == 30

    def test_failover_to_second_node(self, tmp_path):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.host)
            if request.url.host == "axiom-dgx":
                return httpx.Response(503, text="unavailable")
            return httpx.Response(200, json={
                "model": "qwen3.8:27b",
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            })

        from dataclasses import replace

        cfg = replace(_config(tmp_path), settings=replace(_config(tmp_path).settings, max_retries=0))
        with LocalLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
            result = client.chat([{"role": "user", "content": "hi"}])
            assert result.content == "ok"
            assert result.base_url == "http://axiom-01-dgx:8210/v1"
            assert "axiom-dgx" in calls and "axiom-01-dgx" in calls

    def test_reasoning_exhaustion_retries_with_bigger_budget(self, tmp_path):
        seen_tokens = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            seen_tokens.append(payload["max_tokens"])
            if len(seen_tokens) == 1:
                return httpx.Response(200, json={
                    "choices": [{"message": {"role": "assistant", "content": "", "reasoning": "thinking"},
                                 "finish_reason": "length"}],
                })
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": "done"},
                             "finish_reason": "stop"}],
            })

        cfg = _config(tmp_path)
        from dataclasses import replace

        cfg = replace(cfg, settings=replace(cfg.settings, max_retries=0))
        with LocalLLMClient(cfg, transport=httpx.MockTransport(handler)) as client:
            result = client.chat([{"role": "user", "content": "hi"}], max_tokens=100)
            assert result.content == "done"
            assert seen_tokens == [100, 200]

    def test_json_chat_repairs_malformed_reply(self, tmp_path):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content)["messages"][-1]["content"])
            content = "not json" if len(seen) == 1 else '{"ok": true}'
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            })

        with LocalLLMClient(_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
            assert client.json_chat([{"role": "user", "content": "give json"}]) == {"ok": True}
            assert len(seen) == 2

    def test_json_from_reasoning_when_content_empty(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "choices": [{"message": {
                    "role": "assistant", "content": "",
                    "reasoning": 'The answer is {"gaps": [{"gap": "missing baseline"}]}',
                }, "finish_reason": "stop"}],
            })

        with LocalLLMClient(_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
            assert client.json_chat([{"role": "user", "content": "hi"}]) == {
                "gaps": [{"gap": "missing baseline"}]
            }

    def test_embeddings_sorted_by_index(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path.endswith("/embeddings")
            return httpx.Response(200, json={"data": [
                {"index": 1, "embedding": [0.2, 0.3]},
                {"index": 0, "embedding": [0.1, 0.4]},
            ]})

        with LocalLLMClient(_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
            assert client.embed(["a", "b"]) == [[0.1, 0.4], [0.2, 0.3]]

    def test_guard_blocks_cloud_model_before_request(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError("request should never be sent")

        with (
            LocalLLMClient(_config(tmp_path), transport=httpx.MockTransport(handler)) as client,
            pytest.raises(LocalOnlyError),
        ):
            client.chat([{"role": "user", "content": "hi"}], model="claude-sonnet-4-5")
