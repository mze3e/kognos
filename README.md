# Kognos

**Governed knowledge and context for AI agents.** Kognos is the Company Brain data plane in the Kognita family. Kognibase is its canonical Git-versioned Markdown vault; Kognita governs access and Kontexa runs agents. The Python package is early alpha, version 0.1.0.

Kognos provides a stdlib-only, zero-Docker SQLite index with FTS5 search, cosine vectors, catalog filters and typed wikilink traversal. Sections can have stricter classifications than their documents. Both valid and recorded time are supported. Indexes can be rebuilt from the vault.

```bash
pip install kognos
kognos --version
kognos info
kognos doctor --vault ./vault --db ./kognos.sqlite3
kognos index --vault ./vault --db ./kognos.sqlite3
```

The Firm Brain contract has nine tools: `whoami`, `get_truth_map`, `get_context_pack`, `get_playbook`, `resolve_source`, `get_passage`, `list_signals_since`, `propose`, and `health`. Mount the dispatcher behind Kognita's MCP proxy and supply a trusted caller context. Missing or unauthorized passages and playbooks raise `NotFoundError`; missing entitlements raise `AccessDeniedError`; locked proposals raise `ProposeLockedError`. Proposals never change vault files.

See [the plan](docs/PLAN.md) for the architecture and roadmap. The JavaScript scaffold remains available separately. MIT licensed; see [LICENSE](LICENSE).

## Python quickstart

Create a vault directory containing Markdown notes, then build and query a local index:

```python
from kognos.index import SqliteIndex
from kognos.models import CallerContext
from kognos.service import FirmBrainService

index = SqliteIndex("kognos.sqlite3")
index.rebuild_from_vault("./vault")
caller = CallerContext(
    caller_id="agent", purpose="research", collections=["policies"],
    zones=["advisory"], max_classification="internal",
)
service = FirmBrainService(index)
pack = service.get_context_pack(caller, "research", query="policy")
print(pack["passages"])
index.close()
```

Python 3.12 or later and SQLite with FTS5 are required. For a local checkout use `pip install -e .`; `pip install -e '.[dev]'` also installs the test tooling. The index is derived data; retain the vault and back up the SQLite database separately if its proposals must be preserved.

## Retrieval and indexing

`kognos index --vault ./vault --db ./kognos.sqlite3` incrementally applies changes and deletions. Failures remove stale notes, appear in the sync summary and health status, and produce a nonzero exit status. `--rebuild` replaces the index; use `--drop-vectors` with it to explicitly discard existing vectors. `--vectorize` enables deterministic local hash embeddings, which subsequent CLI syncs restore automatically.

Context packs combine FTS5 and cosine retrieval using reciprocal rank fusion. Citations include vault-relative paths, section anchors, snippets, and score breakdowns. Vector search excludes zero and negative similarity and supports `min_score` on the index API. Indexes track parser versions and reindex when they change.

The core has no dependencies. Install `kognos[openai]` or `kognos[local-embeddings]` for optional providers. External providers are treated as remote unless explicitly marked local. Configure `SqliteIndex(..., remote_max_classification="internal")` to permit eligible text to leave the vault; the default sends no text. Draft and withdrawn content is never sent to remote providers; other sections must be within the configured classification ceiling.
