"""Provider implementations: the deterministic fakes' invariants, and the
OpenAI-compatible remote clients exercised via httpx.MockTransport (offline)."""

from __future__ import annotations

import json
import math

import httpx

from sec_filings_analyst.providers.embeddings import (
    HashingEmbedding,
    RemoteEmbedding,
    cosine,
)
from sec_filings_analyst.providers.llm import RemoteLLM

# -- deterministic hashing embedder ---------------------------------------------


def test_embeddings_are_deterministic_and_unit_norm() -> None:
    embedder = HashingEmbedding()
    text = "Supply chain disruption could delay shipments and raise costs."
    first, second = embedder.embed([text, text])
    assert first == second
    assert math.isclose(math.sqrt(sum(v * v for v in first)), 1.0, rel_tol=1e-9)


def test_related_texts_are_closer_than_unrelated_texts() -> None:
    embedder = HashingEmbedding()
    a, b, c = embedder.embed(
        [
            "Semiconductor shortages could delay product shipments to customers.",
            "A prolonged semiconductor shortage would delay shipments and raise costs.",
            "Litigation over patents could result in significant legal expenses.",
        ]
    )
    assert cosine(a, b) > cosine(a, c)
    assert cosine(a, b) > 0.3


def test_cosine_edge_cases() -> None:
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert math.isclose(cosine([1.0, 2.0], [1.0, 2.0]), 1.0, rel_tol=1e-12)
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0  # zero vector never matches


def test_empty_text_embeds_to_zero_vector() -> None:
    (vec,) = HashingEmbedding(dim=16).embed([""])
    assert vec == [0.0] * 16


# -- OpenAI-compatible remote clients (MockTransport: no network) ----------------


def test_remote_embedding_sends_auth_and_restores_order() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["auth"] = request.headers.get("Authorization")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [  # deliberately out of order: index must win
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ]
            },
        )

    provider = RemoteEmbedding(
        "https://embeddings.example/v1",
        "test-embed",
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
    )
    vectors = provider.embed(["first", "second"])
    provider.close()
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert captured["path"] == "/v1/embeddings"
    assert captured["auth"] == "Bearer secret-key"
    assert captured["payload"] == {"model": "test-embed", "input": ["first", "second"]}


def test_remote_llm_posts_deterministic_settings_and_reads_content() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "- bullet (p1)"}}]}
        )

    provider = RemoteLLM(
        "https://llm.example/v1",
        "test-model",
        api_key="secret-key",
        transport=httpx.MockTransport(handler),
    )
    result = provider.complete("TASK: summarize\n[p1] text", max_tokens=99)
    provider.close()
    assert result == "- bullet (p1)"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert payload["temperature"] == 0.0  # reproducibility even on hosted models
    assert payload["max_tokens"] == 99
    assert payload["messages"] == [{"role": "user", "content": "TASK: summarize\n[p1] text"}]
