# pgp-search

Local search over docs sites and markdown notes, for you and your coding agent. Runs on Postgres with [pg_pinecone](https://github.com/pinecone-io/pg_pinecone).

Use it to:

- Give your coding agent the docs for the libraries you use. It searches them and reads whole pages, not a summary.
- Search your notes: an Obsidian vault or any folder of markdown, kept current with `sync --watch`.
- Search internal docs: any site with an `llms.txt`, including sites on your company network.
- See pg_pinecone at work: `--sql` prints the SQL statement behind each search, and `pgp-search ui` shows how long each step takes.

## Quick start

Requires Docker and [uv](https://docs.astral.sh/uv/). Without a [Pinecone API key](https://app.pinecone.io), embeddings run locally ([embedders](docs/guide.md#no-api-key)). Each search loads the local model first: about half a second for the default model, about 5 seconds for the larger ones.

```bash
uv tool install git+https://github.com/pinecone-io/pg-pinecone-search
pgp-search add https://docs.pinecone.io/_llms/pinecone-database/guides.txt
pgp-search search "how do I filter by metadata"
pgp-search skill --install   # Claude Code skill
```

To index all of Pinecone's docs instead of the database guides:

```bash
pgp-search add https://docs.pinecone.io
```

pgp-search finds the site's `llms.txt`, follows the index files it links to, and downloads every page it lists: about 840 pages. Without an API key this takes about a minute and a half, almost all of it downloading; embedding takes a few seconds. `pgp-search sync` later re-downloads the pages and re-embeds only the ones that changed.

## How it works

- Indexes any site with an `llms.txt`, or a folder of `.md` files.
- Hybrid search: vector distance and Postgres full-text rank, fused in one SQL statement.
- `read` prints the complete page as markdown, not a summary.

## Examples

- [Obsidian](examples/obsidian/): search a vault of notes and ask your agent about it.

Reference: [docs/guide.md](docs/guide.md). Adding pg_pinecone to your own app: [PROMPT.md](PROMPT.md).
