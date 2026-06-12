# SEC Filings Analyst

**ETL and LLM analysis for 10-K/10-Q filings: section parsing, year-over-year risk-factor diffing, sentiment reports.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.116-009688?logo=fastapi&logoColor=white)
![Typer](https://img.shields.io/badge/CLI-Typer-2D9C3C)
![mypy](https://img.shields.io/badge/mypy-strict-blue)
![ruff](https://img.shields.io/badge/lint-ruff-D7FF64)
![CI](https://img.shields.io/badge/CI-passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-black)

Every year, public companies quietly rewrite the risk factors in their annual reports — new risks appear, old ones vanish, and existing ones get reworded in ways that signal what management is actually worried about. Finding those changes by hand means reading two 100+ page documents side by side. SEC Filings Analyst automates the whole loop: it downloads filings from EDGAR (politely — rate-limited, cached, identified), carves messy filing HTML into clean sections, splits Item 1A into individual risk factors, matches them across years by embedding similarity rather than text equality, and renders an analyst report that says exactly what was **added**, **removed**, **modified** (down to the sentence), or **unchanged** — plus per-section summaries with paragraph-level citations and a deterministic MD&A tone score.

Everything that touches the outside world (EDGAR, embeddings, LLMs) sits behind a small protocol with both a real implementation and a deterministic offline one, so the entire test suite, the demo, and the committed sample report run with **no network, no API keys, and no services**.

---

## Features

- **Polite EDGAR client** — ticker → CIK resolution, submissions-index parsing, and document download over `httpx`, with a thread-safe rate limiter under the SEC's 10 req/s fair-access cap, exponential backoff on 429/5xx, an on-disk response cache (filings are immutable — fetch once), and a mandatory declared `User-Agent`.
- **Adversarial-HTML section parser** — extracts Items 1, 1A, 7, 7A, and 8 from real-world filing markup using an ordered ladder of strategies (emphasized headings → plain headings → flattened text), defeats table-of-contents ghosts by preferring captions with body mass behind them, and attaches a confidence score and strategy name to every extraction.
- **Semantic risk-factor diffing** (the centerpiece) — Item 1A is split into individual factors via emphasis/title-shape heuristics, each factor is embedded, and years are greedily bipartite-matched by cosine similarity. Matched-but-different pairs get a sentence-level diff of exactly what changed; a renamed factor with the same substance still matches because its body dominates the embedding.
- **LLM analysis with receipts** — extractive per-section summaries where every bullet cites the paragraph anchor it came from, lexicon-based MD&A tone scoring (optimism, risk-language density, hedging density — each with verbatim evidence quotes), and a "what changed this year" executive brief composed from the structured diff.
- **Reports, CLI, and API** — Jinja2-rendered Markdown and styled HTML analyst reports with color-coded change tables and tone gauges; a `sfa fetch/parse/diff/report/serve` Typer CLI; and a FastAPI surface mirroring every stage. Intermediate state lives in a SQLite metadata store so each stage is independently runnable.

A real, committed sample report produced by this pipeline from the bundled fixtures: [`docs/samples/MRID_FY2025_vs_FY2024.md`](docs/samples/MRID_FY2025_vs_FY2024.md) · [`docs/samples/MRID_FY2025_vs_FY2024.html`](docs/samples/MRID_FY2025_vs_FY2024.html)

```text
$ sfa diff --ticker MRID --prior 2024 --current 2025 --data-dir artifacts/demo
MODIFIED  0.95  The loss of, or reduced purchases by, one or more of our largest customers...
MODIFIED  0.87  Cybersecurity incidents could disrupt our operations and compromise sensitive data.
ADDED       —   The adoption of artificial intelligence in our products and operations presents...
UNCHANGED 1.00  We operate in highly competitive markets and face continued pricing pressure.
...
REMOVED     —   Disruptions in the global supply of semiconductors and other critical components...
totals: 1 added, 1 removed, 2 modified, 5 unchanged
```

## Architecture

```mermaid
flowchart LR
    subgraph entry["Entry points"]
        CLI["sfa CLI (Typer)"]
        API["FastAPI"]
    end
    CLI --> PIPE["pipeline.py<br/>stage orchestration"]
    API --> PIPE

    subgraph edgar["EDGAR layer"]
        SVC["EdgarService<br/>ticker→CIK, index, download"]
        SRC{{"FilingSource protocol"}}
        HTTP["EdgarHttpClient<br/>rate limit · retry · cache · UA"]
        FIX["FixtureFilingSource<br/>committed files"]
        SVC --> SRC
        SRC --> HTTP
        SRC --> FIX
    end

    PIPE --> SVC
    HTTP --> SEC[("sec.gov")]

    subgraph parse["Parsing"]
        BLK["blocks.py<br/>HTML → flat blocks"]
        SECT["sections.py<br/>strategy ladder + confidence"]
        RF["risk_factors.py<br/>Item 1A → factors"]
        BLK --> SECT --> RF
    end

    subgraph analyze["Analysis"]
        DIFF["differ.py<br/>embed · match · classify"]
        SUM["summarize.py<br/>cited bullets + brief"]
        TONE["sentiment.py<br/>lexicon tone scoring"]
    end

    subgraph providers["Provider protocols"]
        EMB{{"EmbeddingProvider"}}
        LLM{{"LLMProvider"}}
    end

    PIPE --> BLK
    RF --> DIFF
    DIFF --> EMB
    SUM --> LLM
    PIPE --> SUM
    PIPE --> TONE
    PIPE --> DB[("SQLite store")]
    PIPE --> REP["reports/render.py<br/>Jinja2 → MD + HTML"]
```

The dotted-protocol nodes are the seams: `EmbeddingProvider` is satisfied by a deterministic hashing embedder or any OpenAI-compatible `/embeddings` endpoint; `LLMProvider` by a text-statistics fake or any `/chat/completions` endpoint; `FilingSource` by the live HTTP client or the fixture directory. Tests and the demo only ever use the offline implementations.

## Tech stack

| Technology | Role | Why |
|---|---|---|
| Python 3.12 | Language | Modern typing (`StrEnum`, PEP 695-era syntax) under `mypy --strict` |
| httpx | EDGAR + provider HTTP | `MockTransport` makes the real client testable offline; clean timeout/transport injection |
| BeautifulSoup 4 | Filing HTML | Survives the malformed markup real filers produce |
| pydantic v2 | Boundary models | `extra="forbid"` everywhere — malformed payloads fail loudly |
| Typer | CLI | Typed options, zero boilerplate for a five-command pipeline |
| FastAPI | HTTP API | Mirrors the CLI stages with validated request/response models |
| Jinja2 | Report rendering | One template per format; autoescape on for HTML, off for Markdown |
| SQLite (stdlib) | Metadata store | Each CLI stage is a separate process; provenance + parsed sections persist between them |
| uv | Packaging | Fast, reproducible venv + editable installs in CI and locally |
| pytest / ruff / mypy | Quality gates | 86 offline tests; lint and strict types enforced in CI |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and `make`. Everything below works offline.

```bash
git clone https://github.com/Rhed-Dev/sec-filings-analyst.git
cd sec-filings-analyst
make install   # uv venv (Python 3.12) + editable install with dev extras
make check     # ruff check . && mypy src && pytest -q  — all offline
make demo      # full fetch→parse→diff→report pipeline on the bundled fixtures
```

`make demo` runs the real pipeline against two committed, fictional-but-realistic Meridian Industrial Corp 10-Ks (FY2024 and FY2025) and writes `artifacts/demo/reports/MRID_FY2025_vs_FY2024.{md,html}` — the same files committed under `docs/samples/`.

Against live EDGAR (the only step that needs the network), the SEC requires you to identify yourself:

```bash
export SFA_EDGAR_USER_AGENT="Your Name you@example.com"
.venv/bin/sfa fetch  --ticker AAPL --year 2025 --source edgar --data-dir artifacts
.venv/bin/sfa fetch  --ticker AAPL --year 2024 --source edgar --data-dir artifacts
.venv/bin/sfa parse  --ticker AAPL --year 2025 --data-dir artifacts
.venv/bin/sfa parse  --ticker AAPL --year 2024 --data-dir artifacts
.venv/bin/sfa report --ticker AAPL --prior 2024 --current 2025 --data-dir artifacts
```

Start the API with `make run` — it serves the `artifacts/demo` workspace written by `make demo` (for another workspace, run `.venv/bin/sfa serve --data-dir <dir>` directly) — then:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/diff \
  -H 'content-type: application/json' \
  -d '{"ticker":"MRID","prior_year":2024,"current_year":2025}'
```

### SEC etiquette, encoded

The EDGAR client follows the [SEC's fair-access guidance](https://www.sec.gov/os/accessing-edgar-data) by construction, not by convention: a descriptive `User-Agent` is a constructor *requirement* (blank values raise), request pacing defaults to 8 req/s — under the published 10 req/s cap, with headroom — retries back off exponentially on 429/5xx instead of hammering, and an on-disk cache guarantees an immutable filing is never downloaded twice.

## Configuration

All settings are env vars (see [`.env.example`](.env.example)); none are required for the offline fixture path.

| Variable | Purpose | Default |
|---|---|---|
| `SFA_EDGAR_USER_AGENT` | Identity sent to EDGAR (required for `--source edgar`) | — |
| `SFA_EDGAR_RPS` | Max requests/second against EDGAR | `8` |
| `SFA_LLM_BASE_URL` | OpenAI-compatible chat endpoint; unset = offline deterministic LLM | unset |
| `SFA_LLM_API_KEY` | API key for the LLM endpoint | unset |
| `SFA_LLM_MODEL` | Chat model name | `gpt-4o-mini` |
| `SFA_EMBEDDINGS_BASE_URL` | OpenAI-compatible embeddings endpoint; unset = hashing embedder | unset |
| `SFA_EMBEDDINGS_API_KEY` | API key for the embeddings endpoint | unset |
| `SFA_EMBEDDINGS_MODEL` | Embedding model name | `text-embedding-3-small` |

## CLI and API reference

| CLI | API | What it does |
|---|---|---|
| `sfa fetch --ticker T --year Y [--source edgar\|fixtures]` | `POST /filings/fetch` | Resolve ticker → CIK, locate the filing in the submissions index, download + register it |
| `sfa parse --ticker T --year Y` | `POST /filings/parse` | Extract Items 1, 1A, 7, 7A, 8; print confidence + strategy per Item |
| `sfa diff --ticker T --prior Y1 --current Y2` | `POST /diff` | Classify every Item 1A risk factor as added / removed / modified / unchanged |
| `sfa report --ticker T --prior Y1 --current Y2 [--out DIR]` | `POST /report?fmt=markdown\|html` | Render the full Markdown + HTML analyst report |
| `sfa serve [--host H --port P]` | `GET /health` | Run the API / health probe |

All commands accept `--data-dir` (workspace location) and `--form` (defaults to `10-K`).

## Implementation highlights

### 1. Parsing adversarially messy EDGAR HTML: a strategy ladder, not a clever regex

EDGAR HTML is hostile: the *same company* switched from `<p><b>Item 1A. Risk Factors</b></p>` to `<div style="font-weight:bold">ITEM 1A.&nbsp;&nbsp;RISK FACTORS</div>` between the two bundled fixture years, and other filers use `<h2>`, `<font>`, or nothing at all. Instead of one brittle pattern, the parser flattens the document into typed blocks (carrying `emphasized` and `has_internal_link` signals) and runs ordered strategies until one yields an acceptable set of sections:

```python
def parse_sections(html: str) -> dict[str, Section]:
    """Extract target Items from filing HTML, best strategy first."""
    blocks = extract_blocks(html)
    best: dict[str, Section] = {}
    for strategy, require_emphasis in (("emphasized-heading", True), ("plain-heading", False)):
        candidates = _heading_candidates(blocks, require_emphasis=require_emphasis)
        resolved = _resolve(candidates, blocks)
        sections = _build_sections(blocks, resolved, candidates, strategy)
        if _acceptable(sections):
            return sections
```

with a flattened-text regex pass as the last resort. Each extraction records which strategy produced it and a confidence score blending strategy tier, title match against the expected Item caption, and body mass — so a downstream consumer can *see* that an Item came from the 0.55-confidence fallback instead of silently trusting it. The committed sample report ends with this provenance table.

### 2. Defeating the table of contents with body mass

The classic failure mode of Item extraction is grabbing the TOC entry — "Item 1A. Risk Factors ... 9" — instead of the section. Link-carrying blocks are filtered outright, but a TOC without links (they exist) still gets through. The resolver kills it with a simple observation: a real section heading has paragraphs behind it, a TOC caption is immediately followed by the next caption.

```python
def _resolve(candidates: list[_Candidate], blocks: list[Block]) -> dict[str, int]:
    best: dict[str, tuple[int, int]] = {}  # item -> (mass, position)
    for i, cand in enumerate(candidates):
        mass = _body_mass(candidates, i, blocks)
        current = best.get(cand.item)
        if current is None or mass > current[0]:
            best[cand.item] = (mass, cand.position)
    return {
        item: pos for item, (mass, pos) in best.items() if mass >= _MIN_BODY_CHARS
    }
```

No TOC heuristics, no page-number regexes — occurrences compete on the text mass they govern, and the TOC loses by construction. A test feeds the parser a TOC-only document and asserts it extracts *nothing* rather than garbage.

### 3. Semantic diffing: embedding bipartite matching vs. naive text diff

Diffing Item 1A with `difflib` alone fails the moment a filer renames a caption or reorders factors — everything shows as deleted-and-reinserted. This pipeline embeds every factor (title + body) from both years and greedily bipartite-matches pairs by cosine similarity, highest first, refusing matches below a threshold:

```python
pairs = sorted(
    (
        (sim, i, j)
        for i, row in enumerate(similarity)
        for j, sim in enumerate(row)
        if sim >= threshold
    ),
    key=lambda t: (-t[0], t[1], t[2]),
)
```

A renamed-but-equivalent factor still matches (its body dominates the embedding — the fixture's customer-concentration factor matches at 0.95 despite a fully rewritten title), while a genuinely new topic stays unmatched and is classified ADDED. Matched pairs are then classified by *exact normalized text*: identical → UNCHANGED, different → MODIFIED with a sentence-level `SequenceMatcher` diff showing precisely which sentences were dropped and introduced. Greedy assignment is O(n² log n) on factor counts in the tens; the Hungarian upgrade is deliberately not worth its dependency here, and the threshold dominates behaviour anyway.

### 4. Fixture-first testing for a network pipeline

The whole EDGAR layer is tested without the network, at two different seams. First, the fixture source implements the same one-method protocol as the real client and maps **real EDGAR URLs** to committed files, so ticker resolution, index parsing, and downloads run through production code paths byte-for-byte:

```python
class FilingSource(Protocol):
    """Anything that can return the bytes behind an EDGAR URL."""

    def fetch(self, url: str, *, refresh: bool = False) -> bytes: ...
```

```json
{
  "https://www.sec.gov/files/company_tickers.json": "company_tickers.json",
  "https://data.sec.gov/submissions/CIK0000123456.json": "submissions_CIK0000123456.json"
}
```

Second, the HTTP client itself is tested through `httpx.MockTransport` — declared User-Agent on the wire, 429→503→200 retry sequences, cache hits skipping the transport entirely — and the rate limiter's timing is verified against an injected fake clock (ten acquisitions at 10 req/s must span ≥ 900 ms, with zero real sleeping). The fixtures are two hand-written, structurally authentic abridged 10-Ks for a fictional industrial company, deliberately styled differently per year to keep the parser honest.

### 5. Deterministic providers make the demo a contract, not a screenshot

The offline `EmbeddingProvider` is the hashing trick — no model, no download, fully reproducible:

```python
def _embed_one(self, text: str) -> list[float]:
    vec = [0.0] * self._dim
    counts = Counter(tokenize(text))
    for token, n in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % self._dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[index] += sign * (1.0 + math.log(n))
```

Cosine over these vectors behaves like bag-of-words similarity — exactly what factor matching needs. The offline `LLMProvider` is likewise pure text statistics: extractive summarisation scored by corpus term frequency with a sentence-length dampener, and a brief composed from the structured change lines in the prompt. Because both are deterministic, the committed sample report is not a curated screenshot — it is byte-for-byte what `make demo` produces, and CI re-runs the demo on every push.

### 6. Citations as a data type, not an afterthought

Every paragraph gets a stable anchor (`item7-p004`) at extraction time. Summary prompts embed anchors inline and require them back per bullet; the deterministic LLM honours the contract and a remote LLM is held to the same parse. Sentiment never reports a number without evidence: each hedging/risk signal carries a verbatim quote plus its anchor, capped at one quote per paragraph to keep evidence diverse. The result is a report where every claim — summary bullet, tone score, diff line — is mechanically traceable to a specific paragraph of the filing.

### 7. Tone scoring that is reproducible on purpose

MD&A sentiment uses small, domain-tuned lexicons in the spirit of Loughran–McDonald rather than an LLM judgement call: generic sentiment models misread filing language ("liability" is neutral accounting vocabulary), and a tone score is only useful year-over-year if it is *stable*. Optimism, risk-language density, and hedging density per 1,000 words are pure functions of the text — the fixture pair shows hedging density rising from 29.9 to 39.2 while optimism dips, exactly the kind of subtle management-language shift the tool exists to surface.

## Project structure

```text
sec-filings-analyst/
├── src/sec_filings_analyst/
│   ├── edgar/            # rate limiter, on-disk cache, HTTP client, fixture source, service
│   ├── parsing/          # block flattening, section strategy ladder, risk-factor splitting
│   ├── diffing/          # embedding bipartite matcher + sentence-level diff
│   ├── analysis/         # cited summaries, executive brief, lexicon sentiment
│   ├── providers/        # EmbeddingProvider / LLMProvider protocols, offline + remote impls
│   ├── reports/          # Jinja2 renderer + Markdown/HTML templates
│   ├── store/            # SQLite metadata store
│   ├── api.py            # FastAPI surface
│   ├── cli.py            # `sfa` Typer CLI
│   ├── config.py         # env-driven settings + EDGAR URL constants
│   ├── models.py         # pydantic v2 boundary models (extra="forbid")
│   ├── pipeline.py       # fetch→parse→diff→report orchestration
│   └── textutil.py       # sentence splitting, tokenisation, normalisation
├── tests/                # 86 tests, all offline
│   └── fixtures/edgar/   # two abridged Meridian 10-Ks + EDGAR-shaped JSON indexes
├── docs/samples/         # committed analyst report — real `make demo` output
├── Makefile              # install · lint · type · test · check · demo · run
└── .github/workflows/ci.yml
```

## Testing

`make test` runs 86 tests in well under a second, entirely offline — no network, no API keys, no services, no model downloads. The suite covers:

- **EDGAR client** — ticker → zero-padded CIK resolution from the fixture index, form filtering, archive URL construction, declared User-Agent on the wire, disk-cache hits, 429/5xx retry-then-succeed and give-up paths (via `httpx.MockTransport`)
- **Rate limiter** — timing logic against a mocked clock: burst pacing, natural gaps, the 10 req/s SEC cap
- **Section parser** — both fixture years: all five Items found with correct boundaries (TOC excluded, Item 1A ends before 1B), nested-table content captured, anchor stability, confidence levels, plain-heading and flat-text fallbacks, TOC-only documents yielding nothing
- **Risk-factor splitting** — factor counts and titles per year, anchor propagation, fallback heuristics when emphasis is stripped
- **Differ** — crafted cases: renamed-but-same factor → MODIFIED at high similarity; truly new topic → ADDED, not force-matched; dropped → REMOVED; cross-matching resistance; greedy preference for the most similar candidate; sentence-level diff contents; plus end-to-end classification of every change in the fixture pair, and determinism across runs
- **Analysis & reports** — summary bullets cite real anchors, sentiment scores and evidence quotes, executive brief composition, Markdown/HTML rendering (including escaping)
- **Store & API** — SQLite round-trips, every endpoint exercised offline through the FastAPI test client

The philosophy: if a behaviour involves the network, test the *logic* against committed bytes and the *transport* against a mock — never against the live host. CI (`.github/workflows/ci.yml`) runs ruff, mypy --strict, pytest, and the full offline demo on every push.

## Roadmap

- Quarter-aware 10-Q sequencing — `--form 10-Q` plumbs through today, but filing lookup assumes one filing per fiscal year
- XBRL company-facts ingestion to pair narrative changes with reported numbers
- Full Loughran–McDonald lexicons behind the same `SentimentReport` schema
- N-way multi-year trend reports (currently pairwise)
- Structured-output hardening for remote LLMs (JSON-schema validation with bounded retries)
- Optional optimal assignment (Hungarian) for pathological many-to-many factor rewrites

## License

MIT — see [LICENSE](LICENSE). Not affiliated with or endorsed by the U.S. Securities and Exchange Commission. This tool produces research artifacts, not investment advice.
