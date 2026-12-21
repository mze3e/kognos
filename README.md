# Kognos

**Governed knowledge and context for AI agents.** Kognos is the Company Brain data plane in the Kognita family. Kognibase is its canonical Git-versioned Markdown vault; Kognita governs access and Kontexa runs agents. The Python package is early alpha, version 0.0.1.

Step 1 provides a stdlib-only, zero-Docker SQLite index with FTS5 search, cosine vectors, catalog filters and typed wikilink traversal. Sections can have stricter classifications than their documents. Both valid and recorded time are supported. Indexes can be rebuilt from the vault.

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
