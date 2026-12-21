# Kognos

**Governed knowledge and context layer for AI agents.**

Kognos is part of the [Kognita](https://github.com/mze3e/kognita) ecosystem. It gives agents a knowledge and context layer where every read is governed: Kognita decides whether an agent may see a piece of knowledge, and the decision is recorded in Kognita's evidence chain.

> **Status: 0.0.1 early alpha.** This release is a placeholder scaffold that reserves the `kognos` name on PyPI and npm. It exposes a version and a short description only. APIs will change without notice.

## Design

- **Kognibase: Markdown in Git is the source of truth.** Knowledge lives as plain Markdown notes in a Git repository. Every index is a derived view and can be rebuilt from the vault.
- **Zero-Docker embedded index by default.** One local SQLite file, in-process, with no server and no containers:
  - full-text search with SQLite FTS5 (BM25 ranking),
  - vector search with `sqlite-vec` or exact `numpy` cosine similarity,
  - graph traversal over typed `[[wikilinks]]` using an `edges` table with recursive CTEs, or `networkx` loaded in memory.
- **Optional enterprise adapter.** PostgreSQL with `pgvector` and Apache AGE, or Neo4j, behind the same index interface, for firms that already run those systems and need multi-node scale.
- **Kognita-enforced MCP access.** Agents reach Kognos through MCP tools whose calls pass through Kognita's `decide()` and MCP proxy. Access is authorised before retrieval, fails closed, and every answer cites the rule that permitted it.

## Packages

This repository holds two packages:

- Python: `pip install kognos` (source in `src/kognos`)
- JavaScript: `npm install kognos` (source in `js/`)

```bash
pip install kognos
kognos info
```

```bash
npm install kognos
npx kognos info
```

## License

MIT. See [LICENSE](LICENSE).
