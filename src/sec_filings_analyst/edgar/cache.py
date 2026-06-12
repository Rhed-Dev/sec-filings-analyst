"""On-disk response cache keyed by URL.

EDGAR documents are immutable once filed, so the cache has no TTL by
default; the ticker and submissions indexes can be refreshed by passing
`refresh=True` at the call site. Each entry stores the raw bytes plus a
small JSON sidecar with provenance (URL, fetch timestamp).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


class ResponseCache:
    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    def _paths(self, url: str) -> tuple[Path, Path]:
        key = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self._root / f"{key}.bin", self._root / f"{key}.meta.json"

    def get(self, url: str) -> bytes | None:
        body, meta = self._paths(url)
        if not (body.exists() and meta.exists()):
            return None
        return body.read_bytes()

    def put(self, url: str, content: bytes) -> None:
        body, meta = self._paths(url)
        body.write_bytes(content)
        meta.write_text(
            json.dumps(
                {
                    "url": url,
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "bytes": len(content),
                },
                indent=2,
            )
        )

    def evict(self, url: str) -> None:
        for path in self._paths(url):
            path.unlink(missing_ok=True)
