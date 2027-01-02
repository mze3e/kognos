# Kognos plan

Kognos is the Company Brain data plane inside the Kognita family, under a new ADR superseding ADR 0008. Kognibase is its canonical Git-versioned Markdown vault. Kognita is the deterministic runtime governance control plane, while Kontexa runs agents and acts. With Kognita connected, every caller reaches Kognos through Kognita, the one way in. Kognos can also run alone, as a knowledge vault that any agent stores to and searches over MCP. Importing Kognita never loads Kognos or graph or provider SDKs.

## Ontology and ingestion

Pluggable ontology packs start with `kognita-pwm-ontology`, followed by `kognita-<domain>-ontology`. Deep ingestion extracts typed entities and validates with SHACL, routing failures for review. Medium ingestion links entities. Light ingestion tags passages.

## Vault and time

Front matter contains the Know-Do-Prove minimum:

- Know: `ontology_class`, `collection`, `source_ref`, `content_hash`.
- Do: document-default `classification`, `sections` with per-anchor classification overrides, `zones`, `owner`, `approval_status` (`draft`, `in_review`, `approved`, `withdrawn`).
- Prove: `retention_date`, `supersedes`, `valid_from`, `valid_to`, `recorded_at`, `recorded_until`.

Valid and recorded time are independent half-open intervals. Append-only end records close bi-temporal timelines without erasing earlier knowledge. Vault commits remain canonical and indexes are rebuildable.

## Index and deployment

The default `pip install kognos` requires zero Docker: a Markdown vault and one local SQLite file. SQLite FTS5 provides BM25 text search; catalog tables filter collection, zone, classification, approval and both timelines; vectors use sqlite-vec or pure Python or numpy cosine similarity; typed `[[wikilinks]]` use an edges table and recursive CTEs or in-memory networkx. `kognos doctor` and `health()` check FTS5 availability.

The `IndexBackend` interface defines `index_note`, `remove_note`, `search_text`, `search_vector`, `filter_catalog`, `neighbours`, and `rebuild_from_vault`. Optional enterprise adapters can use PostgreSQL with pgvector and Apache AGE, or Neo4j (GPLv3 or commercial), behind the same interface.

## Firm Brain MCP contract

Behind Kognita's proxy, every tool uses its caller scope. An open vault serves the same tools directly, with `remember` in place of `propose`.

| Tool | Contract |
| --- | --- |
| `whoami()` | Return identity, purpose, entitlements, classification ceiling and draft entitlement. |
| `get_truth_map()` | Map visible question classes to authoritative owners and systems. |
| `get_context_pack(purpose, entity=None, ...)` | Retrieve scoped passages with optional hybrid search and entity context. |
| `get_playbook(key)` | Return an approved playbook with key, title, body, version and publication time. |
| `resolve_source(question_class)` | Return answerability and owner within scope. |
| `get_passage(ref, mode="read", ...)` | Read or grep authorized notes and sections. |
| `list_signals_since(cursor=None)` | Return a page of signals and a continuation cursor. |
| `propose(kind, payload)` | Store a gated proposal and return its identifier. |
| `health()` | Report index freshness, counts, FTS5 availability and backend status. |

Write-back tiers are Working, Relationship, Institutional and Verified fact, each through Kognita gates. Working memory expires with the run; Relationship proposals require independent verification; Institutional proposals require knowledge-lead approval; Verified facts require a source reference. Proposals are separate from canonical vault changes.

## Roadmap

1. Implement the vault, SQLite catalog, FTS5, vectors, typed links, scoped nine-tool contract and CLI. Establish the new ADR and Kognita proxy integration.
2. Improve hybrid ranking, embedding integration, citation packs and incremental indexing.
3. Add ontology packs, Deep, Medium and Light ingestion, SHACL validation, review and entity resolution.
4. Expand graph retrieval and add optional PostgreSQL, pgvector and Apache AGE and Neo4j adapters.
5. Integrate Kognita write-back gates, append-only end records, signals and published playbook workflows.
6. Connect Kontexa through Kognita and demonstrate a second domain ontology pack.

## Concept

| Component | Responsibility |
| --- | --- |
| Kontexa | Runs agents and takes actions through governed interfaces. |
| Kognita | Authenticates callers, supplies trusted scope, and enforces governance and write-back gates. |
| Kognos | Provides the Firm Brain retrieval and proposal service. |
| Kognibase | Stores the canonical Git-versioned Markdown knowledge vault. |

## Who owns what

| Part | Job | Does not |
| --- | --- | --- |
| Kontexa | Runs agents, alone or with Kognita | Decide policy, or call its run log evidence |
| Kognita | Decides, approves and keeps the evidence | Run agents, or store business knowledge |
| Kognos | Finds, checks and serves knowledge and memory | Decide who a caller is, or approve its own governed writes |
| Kognibase | The vault folder that Kognos reads and writes | Contain any logic |

- **Memory:** Kognos stores it. Kognita decides who may write it and keeps the proof. Working and relationship memory leave Kognita. Institutional standards stay there, because they are governance records.
- **Search and document import:** these move from Kognita to Kognos, after Kognos has a server, a connection through Kognita, and HTML and Word import as an optional extra.
- **Review queue:** it checks that data is correct. It never gives permission.

## Running without Kognita

`kognos serve` lets any agent store and retrieve directly. The README describes it.

- Access is set in the server's configuration, never by what an agent says about itself.
- Each note stored directly records which agent wrote it and is marked unverified until someone approves it, also if Kognita is connected later.
- A vault is either open to direct connections or connected to Kognita, never both.

## Decisions

| Decision | Rationale and boundary |
| --- | --- |
| Markdown in Git is canonical | Human review, history, and portable source files; indexes can be rebuilt. |
| SQLite is the default | A local, zero-Docker deployment with no core Python dependencies. |
| Scope is supplied by Kognita, or by the server's configuration when Kognos runs alone | Callers must not supply self-asserted entitlements. |
| Separate valid and recorded time | Reconstruct both when information applied and when it was known. |
| Proposals are not vault edits | Gated review and publication remain separate from retrieval. |
| Ontologies and enterprise stores are adapters | Domain and deployment choices do not define the core contract. |

## Storage example

The supported front matter is a deliberately limited YAML subset. Times are ISO dates or timestamps and intervals include their start and exclude their end. A section override sets that section's classification; access also requires the document to be in scope.

```yaml
---
title: Client review guide
ontology_class: Procedure
collection: playbooks
classification: internal
sections:
  - anchor: restricted-details
    classification: restricted
zones: [advisory]
owner: knowledge-team
source_ref: policy-123
approval_status: approved
retention_date: 2030-01-01
supersedes: "[[older-guide]]"
content_hash: "sha256:example"
valid_from: 2024-01-01
valid_to: 2027-01-01
recorded_at: 2024-02-01
recorded_until: null
playbook_key: client-review
version: "1"
published_at: 2024-02-01
---
```

A supplied content hash is metadata; when absent Kognos calculates a SHA-256 hash from normalized file text. Review and publication workflows must validate supplied metadata. The SQLite proposal table is durable independently of a rebuild, so back it up separately from the rebuildable index. The current parser is a limited subset, not a general YAML implementation.

## Access, time and write-back

Ordinary notes in the playbooks collection cannot be added or superseded through the service. When a note is closed, `recorded_until` may be at most five minutes in the past; `valid_to` may be earlier. Collection and zone entitlements, approval status, and document and section classification ceilings constrain retrieval. Empty collection or zone entitlements fail closed. Valid and recorded time each default to the current instant; explicit as-of values support historical queries. Signals paginate with a cursor. The feed announces playbook changes without the playbook text; `get_playbook` returns the current vault sections that the caller may read. These controls depend on a trusted caller context and do not replace authentication at the proxy.

Note-event cursors retain skipped events so that later access changes and later as-of times can reveal them. New cursors retain durable signals outside the caller's scope for later access changes. Cursors created by earlier versions may have discarded those signals and must be restarted to recover them. Note events record their visibility scope at indexing time; a scope or approval change receives a new sequence so it can be delivered once to eligible callers. New cursors retain per-scope watermarks, allowing wider access to recover earlier events without listing every inaccessible ID.

A cursor holds one entry for each visible scope (collection, zones, classification and approval status) plus the sequence numbers it has deferred. Deferred items are visible signals and note events that are not yet due, and earlier events of notes that have since changed. Each deferred set is stored as a bitmap or as range pairs, whichever serializes smaller. A set whose IDs span more than about 8 million uses range pairs. Dense sets use the bitmap and stay small: 5,000 IDs with a spacing of 2 take about 1.7 KB of JSON. Sparse sets use range pairs and cost about 14 to 18 bytes per ID: with a spacing of 1,000, about 16 KB of JSON for 1,000 IDs and 34 KB for 2,000, and base64 encoding of the cursor adds a third. There is no fixed maximum size, so transports and callers must accept cursors of tens of KB when thousands of scattered signals are scheduled. A decoded bitmap larger than 1 MiB is rejected as an invalid cursor. Storing the deferred set on the server is a future option.

| Tier | Intended gate |
| --- | --- |
| Working | Run-scoped working memory. |
| Relationship | Independent verification before acceptance. |
| Institutional | Knowledge-lead approval before publication. |
| Verified fact | Source reference and verification before publication. |

The current service records proposals, enforces the lock, asks the gate again when a proposal is applied and then writes the note to the vault. Kognos checks only that each tier's fields are present: an unexpired `expires_at` for working memory, a `verifier` other than the submitter for a relationship, `knowledge_lead_approval` for institutional knowledge and a `source_ref` for a verified fact. It does not verify what they say. The gate, supplied by the integration, must enforce the verification itself.

## Kognita integration points

The Kognita connection shipped as `kognita_kognos.Mount` in Kognita 0.10.0; separately, `kognos serve` provides direct access to an open vault and cannot serve a Kognita-connected vault.

Kognita authenticates the agent, constructs `CallerContext`, mounts the dispatcher behind its MCP proxy, applies policy and proposal locks, and handles review and publication. Kognos does not authenticate callers itself in this setup. The index returns scoped citations and classification metadata to the proxy; health and signals support operational monitoring. Kognita remains independently importable without loading Kognos.
