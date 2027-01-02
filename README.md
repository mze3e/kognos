# Kognos

**Governed knowledge and context for AI agents.** Kognos is the Company Brain data plane in the Kognita family. Kognibase is its canonical Git-versioned Markdown vault; Kognita governs access and Kontexa runs agents. The Python package is early alpha, version 0.2.0.

Kognos provides a stdlib-only, zero-Docker SQLite index with FTS5 search, cosine vectors, catalog filters and typed wikilink traversal. Sections can have stricter classifications than their documents. Both valid and recorded time are supported. Indexes can be rebuilt from the vault.

```bash
pip install kognos
kognos --version
kognos info
kognos doctor --vault ./vault --db ./kognos.sqlite3
kognos index --vault ./vault --db ./kognos.sqlite3
```

Ordinary notes in the playbooks collection cannot be added or superseded through the service. When a note is closed, `recorded_until` may be at most five minutes in the past; `valid_to` may be earlier. If a supersede logs the closure but fails to write the replacement, the same caller can repeat it with the same replacement ID. The gate decides again, and only the replacement is written. A replacement that was written and later removed or renamed is not written again: `.kognos/replacements/` records this, so keep it with the vault. If the process is killed just as the replacement is being written, the mark can exist without the note; check that it was never written before deleting the mark. Supersedes that failed before this version cannot be retried. A query about a past recorded time uses every closure known by then, including one a later deprecation replaced; after upgrading, run `ensure_schema()` on PostgreSQL or Neo4j, then sync once to restore them from the vault. A read-only PostgreSQL role needs `SELECT` on `kognos_meta`. Submitting, publishing and deprecating a playbook need a writable vault, for the lock files under `.kognos/locks`.

The Firm Brain contract has nine tools: `whoami`, `get_truth_map`, `get_context_pack`, `get_playbook`, `resolve_source`, `get_passage`, `list_signals_since`, `propose`, and `health`. Mount the dispatcher behind Kognita's MCP proxy and supply a trusted caller context. Missing or unauthorized passages and playbooks raise `NotFoundError`; missing entitlements raise `AccessDeniedError`; locked proposals raise `ProposeLockedError`. `propose` never changes vault files; applying an approved proposal with `apply_proposal` writes one.

`get_passage` in grep mode takes a restricted regular expression of up to 256 characters. The characters `+ * { ? (` are rejected anywhere in the query, including when escaped or inside a character class, so that a query cannot cause runaway backtracking. Use `|` for alternatives, such as `invoice|receipt`. `get_context_pack` accepts up to 4096 characters each for `purpose`, `entity` and `query`, and text search uses the first 64 distinct words.

## Direct use, without Kognita

Any agent that speaks MCP can store and find knowledge in a vault that its owner has opened:

```bash
kognos access open --vault ./vault
kognos serve --config kognos.json --agent helper   # over standard input and output
kognos serve --config kognos.json --http 8765      # http://127.0.0.1:8765/mcp
```

```json
{
  "vault": "./vault",
  "db": "./kognos.sqlite3",
  "agents": {
    "helper": {
      "token_env": "HELPER_TOKEN",
      "collections": ["research"],
      "zones": ["team"],
      "max_classification": "internal",
      "write": {"collection": "research", "zones": ["team"], "classification": "internal"}
    }
  }
}
```

- **Access** comes only from this file. An agent cannot ask for more, and one without `write` can only read. Keep the file where agents cannot change it. An agent that can read the vault folder or the database directly is not limited by it.
- **Over HTTP**, each agent sends its own token, which the server reads from the environment variable in `token_env`. The server listens on this machine only; to reach it from elsewhere, put a proxy with TLS in front.
- **Storing:** `remember` writes a note to `direct/<agent>/` with the agent's name and as a draft. Every result says `verified: false` for it until a person sets `approval_status: approved` in the vault. An agent can correct its own unverified notes with `replaces`. The old note is closed, not deleted.
- **Agents see drafts** within their access, including drafts by people and by other agents.
- **Open or connected, never both.** A vault is connected unless its owner opens it. An open vault refuses calls through Kognita's connection, and a connected one refuses direct calls. After `kognos access connected --vault ./vault`, notes that agents stored stay drafts.

`propose` is not offered here, because nobody would decide on the proposal. Search matches words; there are no limits yet on how much an agent may store. An answer holds at most 100 passages or matching lines, 100 links with no more than three between two notes, and 4 MB of data.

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

`kognos index --vault ./vault --db ./kognos.sqlite3` incrementally applies changes and deletions. Changed notes that fail to index are removed, unchanged notes that fail to re-embed are kept, and both appear in the sync summary and health status, and produce a nonzero exit status. `--rebuild` replaces the index; use `--drop-vectors` with it to explicitly discard existing vectors. `--vectorize` enables deterministic local hash embeddings, which subsequent CLI syncs restore automatically.

Context packs combine FTS5 and cosine retrieval using reciprocal rank fusion. Citations include vault-relative paths, section anchors, snippets, and score breakdowns. Vector search excludes zero and negative similarity and supports `min_score` on the index API. Indexes track parser versions and reindex when they change.

Graph retrieval supports one to five hops, outgoing, incoming, or both directions, and optional link-type filters. Context packs include paths and edge provenance citations. Caller-scoped traversal checks every node and edge against the caller's scope, classification, approval, and valid and recorded times; an inaccessible intermediate node blocks the path.

The core has no dependencies. Install `kognos[openai]` or `kognos[local-embeddings]` for optional providers. External providers are treated as remote unless explicitly marked local. Configure `SqliteIndex(..., remote_max_classification="internal")` to permit eligible text to leave the vault; the default sends no text. Draft and withdrawn content is never sent to remote providers; other sections must be within the configured classification ceiling.

## Ontologies and staged ingestion

Step 3 provides a built-in `kognita-pwm-ontology` starter pack and domain-independent ontology models. Load a custom named pack from a Python dictionary or dataclass, a JSON file, a directory containing `ontology.json`, or an entry point in the `kognos.ontology_packs` group. Register packs with `register_ontology_pack`. Packs define entity types, property shapes, typed relations, and classification floors. Validation reports identify missing fields, invalid datatypes, cardinality, patterns, enum values, unknown classes, invalid relation targets, and insufficient classification.

Pack names may contain letters and digits separated by dots, underscores
or hyphens. Installed names must be unique. Installing a plugin does not
activate it. Restart the process after changing installed plugins. Loaded
packs are immutable snapshots. Changes to a JSON file produce a new snapshot.

Inspect and pin the reviewed definitions before admitting vault traffic.

```sh
kognos ontology show --pack ./ontology.json
kognos ontology pin --vault ./vault --pack ./ontology.json --expect "$REVIEWED_SHA256"
```

The fingerprint covers the normalized definitions. Supply the matching
pack to validation and ingestion. A different definition, including an
edited file with the same name, fails. A pin cannot be overwritten by
this command. Protect the vault metadata directory with operator-only
write access. Unpinned vaults retain their previous behavior.

A parent and a nested vault cannot be pinned to different definitions, even
by two commands at once. Pinning locks only files in the vault's own
`.kognos` directory, and gives up after a limited wait.

```python
from kognos import EntityRegistry, IngestionPipeline, ReviewQueue, load_ontology_pack
from kognos.vault import load_note

registry = EntityRegistry("kognos.sqlite3")
queue = ReviewQueue("kognos.sqlite3")
note = load_note("vault/client.md", "vault")
pipeline = IngestionPipeline(load_ontology_pack(), registry, queue)
result = pipeline.ingest(note, "deep", extraction={"entities": [], "relations": []}, submitted_by="analyst")
print(result.approval_status, result.review_id)
registry.close()
queue.close()
```

Deep ingestion validates supplied extraction candidates and resolves names against the registry. An extractor callable can supply candidates; without one, no extraction is assumed. Unverified or invalid candidates enter review. Medium produces typed mention link candidates using registered aliases, with ambiguous matches left unresolved. Light returns section tags and keywords. All modes return staged data and retain the note's front matter and time fields. They do not modify vault files, publish facts, or insert extracted entities into the canonical registry. A trusted integration must verify sources, apply write gates, and publish separately. Entity registry merge and split events retain audit history. Back up the SQLite database to preserve the review queue and registry; index rebuilds do not rebuild them.

Review listing and decisions require a trusted `CallerContext` with matching collection, zone, and classification ceiling. Decisions include reviewer identity and rationale. A nonconforming item cannot be approved; correct it and submit a newly validated item. Review approval is a workflow decision, not publication. Kognita remains responsible for authenticating callers and authorizing reviewers.

```bash
kognos validate ./vault/client.md --vault ./vault
kognos ingest ./vault/client.md --vault ./vault --db ./kognos.sqlite3 --mode deep --extraction ./candidates.json --actor analyst
kognos review --db ./kognos.sqlite3 --caller reviewer --collection policies --zone advisory --ceiling confidential
```

## Optional graph adapters

Install `kognos[postgres]` for the PostgreSQL adapter, which requires PostgreSQL with the pgvector and Apache AGE extensions. Construct `PostgresAgeIndexBackend` with a DSN or connection and call `ensure_schema()` before indexing.

Install `kognos[neo4j]` for the Neo4j adapter and construct `Neo4jIndexBackend` with a URI and authentication or an existing driver. Both adapters support indexing, scoped retrieval, vector search, and graph traversal. The `create_index_backend` factory can construct either adapter.


## Approvals

Kognita HUMAN_APPROVAL is a hold, not permission to execute. A trusted gate must verify a non-empty approval ID, approved status, any supplied expiry, and the exact canonical payload hash before Kognos accepts it. Pending, marked, rejected, expired, missing, and mismatched approvals are denied. ALLOW decisions require decision and evidence IDs.

## Importing document sections for review

Install the optional parser with `pip install 'kognos[docling]'`. Run
`kognos parse-document report.docx --document Handbook` or
`kognos parse-document report.html` to print a JSON list of passages.
The Python entry point is `kognos.documents.parse_document(path)`.
Markdown input shares the same parser.

Each section keeps its heading path and source character range. For HTML
the range refers to the original UTF-8 text. For Word it refers to the
paragraph text returned by `kognos.documents.source_text(path)`. A failed
conversion or a passage without a source location stops the import.

The command prints the document contents. Use trusted local files and
keep output within the document's access boundary. Review, classification
and authorization are still required before storage. The parser cannot
publish to a vault, change approvals or write to the search index.

For SQLite text search, BM25 statistics come from the caller's eligible
sections only. Ranking uses a temporary in-memory FTS5 table on a separate
SQLite connection closed in a finally block. Scratch writes cannot roll back
the caller’s transaction. This keeps excluded documents out
of visible scores at the cost of rebuilding the eligible text corpus for
each query. Size memory for the largest scope a caller can access.

An interrupt on the catalog connection stops its own SQL. It does not
interrupt a ranking query already running on the scratch connection.
A proxy must withhold canceled results and wait for the worker to settle.
The shared index still scans rows and checks eligibility. Search scores
are scoped, but timing isolation is not guaranteed. Use separate vaults
and indexes when tenants require timing isolation.

Document citations use character offsets into the original UTF-8 text,
including both characters in CRLF. Headings inside HTML tables are refused
because flattening them could merge sections with different access rules.
Markdown tables are unsupported. Word offsets refer to the extracted text.

A page title, classification metadata, page headers and footers, and Word
document properties, headers, footers and notes are returned as
`document_context` on every passage. They have no body offsets. Treat any
handling mark or identity in them as a floor for the whole document.

The HTML parser is not a browser. It accepts a short list of CSS
declarations that keep text readable on any element, in attributes and in
`<style>`, and refuses the document otherwise. External stylesheets, white
or very small text, off-page positions, embedded media and text inside SVG
drawings are refused. Scripts are not run. An SVG title is kept as its
description. Word text that is hidden, white or under 4 points is refused.

### Offline passage snapshots

Use `kognos.passage_store.PassageStore(path, model, dimension)` to build a
new local SQLite file from a trusted, consistent sequence of
`(title, body, float32_bytes_or_None)` tuples. Supply a fresh destination on a
filesystem with hard links. Build returns the number of inputs including
duplicates. A failed build never replaces the current generation.

Call `score(query, vector, keys)` with `passage_key(*row)` for each
already selected row, in order. The result has one score per key. Repeated
keys keep their positions. A missing key or different model requires a new
generation. For existing NumPy applications, install NumPy and select
`numpy_compat=True` to retain batch reduction order.

The snapshot contains plaintext and embeddings. Use the same storage
controls and retention policy as the source. Switch readers only after
parity checks. Keep the previous file for rollback only as long as policy
permits, and retire obsolete generations when a source must be erased.
The owner still controls authorization, updates and citations. No live
replication, deletion propagation or power-loss durability is implied.
