# pgp-search

Local search over docs sites and markdown notes, for you and your coding agent. Runs on Postgres with [pg_pinecone](https://github.com/pinecone-io/pg_pinecone).

- Indexes any site with an `llms.txt`, or a folder of `.md` files.
- Hybrid search: vector distance and Postgres full-text rank, fused in one SQL statement.
- `read` prints the complete page as markdown, not a summary.

Requires Docker and [uv](https://docs.astral.sh/uv/). Without a [Pinecone API key](https://app.pinecone.io), embeddings run locally ([embedders](docs/guide.md#no-api-key)).

```bash
uv tool install git+https://github.com/pinecone-io/pg-pinecone-search
pgp-search add https://docs.pinecone.io/_llms/pinecone-database/guides.txt
pgp-search search "how do I filter by metadata"
pgp-search skill --install   # Claude Code skill
```

## Examples

- [Obsidian](examples/obsidian/): search a vault of notes and ask your agent about it.

Reference: [docs/guide.md](docs/guide.md). Adding pg_pinecone to your own app: [PROMPT.md](PROMPT.md).
