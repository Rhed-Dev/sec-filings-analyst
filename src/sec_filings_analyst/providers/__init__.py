"""Provider protocols (embeddings, LLM) with offline fakes and HTTP impls."""

from sec_filings_analyst.providers.embeddings import (
    EmbeddingProvider,
    HashingEmbedding,
    RemoteEmbedding,
    cosine,
)
from sec_filings_analyst.providers.llm import (
    DeterministicLLM,
    LLMProvider,
    RemoteLLM,
)

__all__ = [
    "DeterministicLLM",
    "EmbeddingProvider",
    "HashingEmbedding",
    "LLMProvider",
    "RemoteEmbedding",
    "RemoteLLM",
    "cosine",
]
