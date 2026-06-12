"""Embedding providers behind a one-method protocol.

`HashingEmbedding` is the deterministic offline implementation: feature
hashing (hashing trick) over content tokens with log-tf weights and L2
normalisation. Cosine similarity over these vectors behaves like a
bag-of-words similarity, which is exactly what risk-factor matching needs
— and it is fully reproducible with zero model downloads.

`RemoteEmbedding` targets any OpenAI-compatible `/embeddings` endpoint.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import httpx

from sec_filings_analyst.textutil import tokenize


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HashingEmbedding:
    """Deterministic feature-hashing embedder (no model, no network)."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        counts = Counter(tokenize(text))
        for token, n in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[index] += sign * (1.0 + math.log(n))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


class RemoteEmbedding:
    """OpenAI-compatible embeddings endpoint (POST {base_url}/embeddings)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._client.post(
            "/embeddings", json={"model": self._model, "input": list(texts)}
        )
        response.raise_for_status()
        data = response.json()["data"]
        ordered = sorted(data, key=lambda row: int(row["index"]))
        return [[float(x) for x in row["embedding"]] for row in ordered]

    def close(self) -> None:
        self._client.close()
