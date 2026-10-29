# pgp-search guide

## Commands

| Command | What it does |
|---|---|
| `add <url-or-folder>` | Index a docs site (found through its `llms.txt`) or a folder of `.md` files. `--max-pages N` for a quick try. |
| `sync [name] [--watch 30]` | Re-fetch sources. Only pages whose content changed are re-embedded. |
| `search "..."` | `--mode hybrid\|vector\|text`, `--source NAME`, `--rerank`, `-k N`, `--sql` to print the query. |
| `ui` | Search page at http://localhost:8787 with a mode toggle, source filter, timings and the SQL that ran. |
| `mcp` | MCP server over stdio for coding agents. |
| `remote on\|off` | Move the vector index to Pinecone serverless, or back to this machine. |
| `sources`, `remove <name>`, `status` | What's indexed, and the database, engine and key state. |
| `down [--delete-data]` | Stop Postgres. Data is kept unless you pass `--delete-data`. |

## Sources

- **Docs sites:** pass the site root (`https://nextjs.org/docs`) and pgp-search finds its `llms.txt` and follows nested index files. A whole site can be hundreds of pages and several minutes of embedding, so try `--max-pages 50` first.
- **Folders:** every `.md`/`.mdx` file in every subfolder, skipping hidden folders and `node_modules`. Obsidian `[[wikilinks]]` become plain text.

## API key

The first `add` takes your key from `PINECONE_API_KEY` in a `.env` file in the current folder, then from the environment, else it asks. It's stored in the local database, so later commands don't need it. To change it, run `add` or `sync` with the new one.

## No API key

Embed on your machine with [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) instead. Install with the `local` extra and pick it on your first `add`:

```bash
uv tool install --force 'pgp-search[local] @ git+ssh://git@github.com/pinecone-io/pg-pinecone-search'
pgp-search add ~/path/to/notes --embedder local
```

(Over HTTPS: `git+https://github.com/pinecone-io/pg-pinecone-search` in place of the `git+ssh://` URL.)

- The first run downloads about 1.5 GB. Embedding runs at about 15 chunks per second on an M-series Mac.
- Folders get their images (`.png`, `.jpg`, `.webp`, `.gif`) indexed too, so "whiteboard sketch of the architecture" finds the picture.
- A terminal `search` loads the model first (about 7 s). The UI and MCP server load it once.
- A database keeps the embedder it started with. To switch: `pgp-search down --delete-data`, then add your sources again.
- `--rerank` and `remote on` still need a key.

## Coding agents

Claude Code:

```bash
claude mcp add pgp-search -- pgp-search mcp
```

Cursor (`~/.cursor/mcp.json`) and other MCP clients (use the full path from `which pgp-search` if the client can't find it):

```json
{ "mcpServers": { "pgp-search": { "command": "pgp-search", "args": ["mcp"] } } }
```

Tools: `search` (hybrid, optional source filter and rerank), `read_page` (full markdown of a result), `list_sources`.

## Move the vector index to Pinecone

`pgp-search remote on` creates a Pinecone serverless index (AWS us-east-1), and pg_pinecone's background worker copies your vectors to it. Search keeps using the local index until the copy finishes, then switches with no downtime. `remote off` rebuilds the local index, and pg_pinecone deletes the Pinecone index.

The SQL doesn't change. New chunks reach Pinecone through a queue, so they can take up to a minute to show up in vector results. Vectors and their source ID go to Pinecone; page text stays in Postgres. At docs scale remote is slower (about 270 ms instead of 30 ms on 6,000 chunks); it pays off at millions of vectors.

## How it works

```
llms.txt / folder ──> markdown pages ──> heading-aware chunks
                                              │
          INSERT ... SELECT pinecone.embed_batch(chunks)   (Pinecone embeds, Postgres stores)
                                              │
            chunks(embedding vector(1024), tsv tsvector)
             ├─ pg_pinecone native index, filter key: source_id
             └─ GIN full-text index
```

A search is one SQL statement. It ranks chunks by vector distance (`ORDER BY embedding <=> $query`) and by Postgres full-text rank, then merges the two lists with reciprocal rank fusion. `--rerank` sends the top 40 to `pinecone.rerank`, also in SQL. Run `pgp-search search "..." --sql` to see the statement.

The vector part is plain pgvector SQL, served by pg_pinecone's index. On a few thousand chunks Postgres may skip the index for a sequential scan; both take milliseconds.

## Where things live

- Postgres runs in the Docker container `pgp-search`, listening only on `127.0.0.1:54329`, with data in the `pgp-search-data` volume.
- **Bring your own Postgres:** set `PGP_SEARCH_DATABASE_URL` to a PostgreSQL 17 or 18 server with pgvector and pg_pinecone. For `remote on`, add `shared_preload_libraries = 'pg_pinecone'` to its `postgresql.conf` and restart it.

## Develop

```bash
git clone git@github.com:pinecone-io/pg-pinecone-search && cd pg-pinecone-search
uv run pgp-search --help
```
