"""LLM providers behind a one-method protocol.

`DeterministicLLM` is the offline implementation used by tests and the
demo. It is driven entirely by text statistics:

- summarisation is extractive — sentences are scored by the corpus term
  frequency of their content tokens (length-dampened) and the top sentences
  are returned in document order, each citing its paragraph anchor;
- the executive brief is composed from the structured change lines embedded
  in the prompt.

Because both paths are pure functions of the prompt text, every pipeline
run is reproducible byte-for-byte, which keeps the committed sample report
honest and the test suite hermetic.

`RemoteLLM` targets any OpenAI-compatible `/chat/completions` endpoint.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

import httpx

from sec_filings_analyst.textutil import split_sentences, tokenize

SUMMARIZE_TASK = "TASK: summarize"
BRIEF_TASK = "TASK: brief"

_ANCHORED_LINE_RE = re.compile(r"^\[(?P<anchor>[a-z0-9\-]+)\]\s+(?P<text>.+)$")
_MAX_BULLETS_RE = re.compile(r"at most (\d+) bullet")
_CHANGE_LINE_RE = re.compile(r"^(ADDED|REMOVED|MODIFIED|UNCHANGED)\s*\|\s*(.+)$")


class LLMProvider(Protocol):
    def complete(self, prompt: str, *, max_tokens: int = 700) -> str: ...


class DeterministicLLM:
    """Offline, deterministic stand-in for a hosted LLM."""

    def complete(self, prompt: str, *, max_tokens: int = 700) -> str:
        header = prompt.lstrip().splitlines()[0] if prompt.strip() else ""
        if header.startswith(SUMMARIZE_TASK):
            return self._summarize(prompt)
        if header.startswith(BRIEF_TASK):
            return self._brief(prompt)
        raise ValueError(f"DeterministicLLM cannot handle task header: {header!r}")

    # -- extractive summarisation ------------------------------------------

    def _summarize(self, prompt: str) -> str:
        limit_match = _MAX_BULLETS_RE.search(prompt)
        limit = int(limit_match.group(1)) if limit_match else 4
        sentences: list[tuple[int, str, str]] = []  # (position, sentence, anchor)
        corpus = Counter[str]()
        for line in prompt.splitlines():
            match = _ANCHORED_LINE_RE.match(line.strip())
            if not match:
                continue
            anchor = match.group("anchor")
            for sentence in split_sentences(match.group("text")):
                sentences.append((len(sentences), sentence, anchor))
                corpus.update(tokenize(sentence))
        if not sentences:
            return ""
        scored = sorted(
            sentences,
            key=lambda item: self._sentence_score(item[1], corpus),
            reverse=True,
        )
        chosen = sorted(scored[:limit], key=lambda item: item[0])
        return "\n".join(f"- {sentence} ({anchor})" for _, sentence, anchor in chosen)

    @staticmethod
    def _sentence_score(sentence: str, corpus: Counter[str]) -> float:
        tokens = tokenize(sentence)
        if not tokens:
            return 0.0
        # Frequent corpus terms reward topical sentences; the length dampener
        # stops sprawling sentences from always winning.
        return sum(corpus[t] for t in tokens) / math.pow(len(tokens), 0.4)

    # -- executive brief ----------------------------------------------------

    def _brief(self, prompt: str) -> str:
        buckets: dict[str, list[str]] = {
            "ADDED": [],
            "REMOVED": [],
            "MODIFIED": [],
            "UNCHANGED": [],
        }
        for line in prompt.splitlines():
            match = _CHANGE_LINE_RE.match(line.strip())
            if match:
                buckets[match.group(1)].append(match.group(2).strip())
        parts: list[str] = []
        moved = len(buckets["ADDED"]) + len(buckets["REMOVED"]) + len(buckets["MODIFIED"])
        total = moved + len(buckets["UNCHANGED"])
        parts.append(
            f"Of {total} disclosed risk factors, {moved} changed year over year "
            f"({len(buckets['ADDED'])} added, {len(buckets['REMOVED'])} removed, "
            f"{len(buckets['MODIFIED'])} modified)."
        )
        if buckets["ADDED"]:
            parts.append("New this year: " + "; ".join(buckets["ADDED"]) + ".")
        if buckets["REMOVED"]:
            parts.append("No longer disclosed: " + "; ".join(buckets["REMOVED"]) + ".")
        if buckets["MODIFIED"]:
            parts.append(
                "Materially reworded: " + "; ".join(buckets["MODIFIED"]) + " — see the "
                "sentence-level diff for exactly what changed."
            )
        if not moved:
            parts.append("The risk profile is effectively unchanged from the prior year.")
        return " ".join(parts)


class RemoteLLM:
    """OpenAI-compatible chat-completions client."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = 60.0,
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

    def complete(self, prompt: str, *, max_tokens: int = 700) -> str:
        response = self._client.post(
            "/chat/completions",
            json={
                "model": self._model,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return str(content)

    def close(self) -> None:
        self._client.close()
