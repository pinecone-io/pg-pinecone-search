# pgp-search guide

## Commands

| Command | What it does |
|---|---|
| `add <url-or-folder>` | Index a docs site (found through its `llms.txt`) or a folder of `.md` files. `--max-pages N` for a quick try; `0` means no limit. |
| `sync [name] [--watch 30]` | Re-fetch sources. Only pages whose content changed are re-embedded. |
| `search "..."` | `--mode hybrid\|vector\|text`, `--source NAME`, `--rerank`, `-k N`, `--sql` to print the query, `--json` for full passages. |
| `read <location-or-url>` | Complete markdown of a page, verbatim. `--start N` for pages over 60,000 characters. |
| `ui` | Search page at http://localhost:8787 with a mode toggle, source filter, timings and the SQL that ran. |
| `skill [--install]` | Print the Claude Code skill, or install it to `~/.claude/skills/pgp-search/`. |
| `remote on\|off` | Move the vector index to Pinecone serverless, or back to this machine. |
| `sources`, `remove <name>`, `status` | What's indexed, and the database, engine and key state. |
| `down [--delete-data]` | Stop Postgres. Data is kept unless you pass `--delete-data`. |

## Sources

- **Docs sites:** pass the site root (`https://nextjs.org/docs`) and pgp-search finds its `llms.txt` and follows nested index files. A whole site can be hundreds of pages and several minutes of embedding, so try `--max-pages 50` first.
- **Folders:** every `.md`/`.mdx` file in every subfolder, skipping hidden folders and `node_modules`. Obsidian `[[wikilinks]]` become plain text. A `description:` (or `summary:`) line in the frontmatter is indexed with the page.

## API key

The first `add` takes your key from `PINECONE_API_KEY` in a `.env` file in the current folder, then from the environment. Without one it uses the local embedder (below). The key is stored in the local database, so later commands don't need it. To change it, run `add` or `sync` with the new one.

## No API key

With no key found, the first `add` embeds on your machine with a static [model2vec](https://github.com/MinishLab/model2vec) model. No PyTorch, no extra install.

| `--embedder` | Model | Download | Startup per search | Notes |
|---|---|---|---|---|
| `pinecone` | `llama-text-embed-v2`, 1024-d | none | none (one API call) | Default when a key is found. |
| `local` | [`potion-retrieval-32M`](https://huggingface.co/minishlab/potion-retrieval-32M), 512-d | about 130 MB | about 0.5 s | Default without a key. Embeds thousands of chunks per second on CPU. |
| `granite` | [`granite-embedding-small-english-r2`](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2), 384-d | about 100 MB | about 5 s | Better ranking. Fast on a GPU (Apple or NVIDIA), slow on CPU. Needs the `local` extra. |
| `gemma` | [`embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), 768-d | about 1.5 GB | about 7 s | Also indexes folder images (`.png`, `.jpg`, `.webp`, `.gif`). Needs the `local` extra. |

Each `search` is a new process that loads its model before the query runs. For `granite` and `gemma`, most of that time is importing PyTorch; the query itself takes milliseconds. `pgp-search ui` loads the model once and keeps it. Times are from an Apple Silicon Mac with the model already downloaded.

```bash
uv tool install --force 'pgp-search[local] @ git+https://github.com/pinecone-io/pg-pinecone-search'
pgp-search add ~/path/to/notes --embedder granite
```

- The `local` extra installs PyTorch (about 850 MB on macOS).
- `PGP_SEARCH_DEVICE` picks where `granite` and `gemma` run (`cpu`, `mps`, `cuda`); the default is the GPU when there is one. `PGP_SEARCH_BATCH_SIZE` sets how many chunks are embedded at once (default 32 for `granite`, 16 for `gemma`). If embedding runs out of memory, lower it or use `PGP_SEARCH_DEVICE=cpu`.
- A database keeps its embedder once something is indexed. To switch: `pgp-search down --delete-data`, then add your sources again.
- `--rerank` and `remote on` need a key.

## Coding agents

Agents use the CLI through their shell tool. For Claude Code, install the skill:

```bash
pgp-search skill --install
```

It tells the agent to use `search --json` for passages and `read` for complete pages. Other agents: paste the output of `pgp-search skill` into their instructions.

`read` matches locations loosely (trailing slash, `#fragment`, `?query`, `.md`). Given an `http(s)` URL that isn't indexed, it fetches the page as markdown (trying the `.md` variant) and indexes it into the `fetched` source, which `sync` re-fetches.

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
git clone https://github.com/pinecone-io/pg-pinecone-search && cd pg-pinecone-search
uv run pgp-search --help
uv run pytest -q
```

`tests/test_e2e.py` runs against a real pg_pinecone. It is skipped unless `PGP_SEARCH_E2E_URL` points at a scratch database, because it drops the pgp-search tables there:

```bash
docker exec pgp-search createdb -U postgres pgps_e2e
PGP_SEARCH_E2E_URL=postgresql://postgres:pgps@127.0.0.1:54329/pgps_e2e uv run pytest tests/test_e2e.py
```
