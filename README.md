# pg-pinecone-search

Search any docs site or folder of markdown, from your terminal, a web page, or your coding agent. Runs on a local Postgres with [pg_pinecone](https://github.com/pinecone-io/pg_pinecone). The command is `pgp-search`.

You need [Docker](https://www.docker.com/products/docker-desktop/) running, [uv](https://docs.astral.sh/uv/), and a [Pinecone API key](https://app.pinecone.io).

```bash
uv tool install git+ssh://git@github.com/pinecone-io/pg-pinecone-search
pgp-search add https://docs.pinecone.io/_llms/pinecone-database/guides.txt   # asks for your key once
pgp-search search "how do I filter by metadata"
pgp-search ui
```

- GitHub over HTTPS instead of SSH: run `gh auth setup-git`, then install from `git+https://github.com/pinecone-io/pg-pinecone-search`
- Your notes: `pgp-search add ~/path/to/notes`
- Claude Code: `claude mcp add pgp-search -- pgp-search mcp`
- No API key: [run the embedder locally](docs/guide.md#no-api-key)
- Everything else: `pgp-search --help` and the [guide](docs/guide.md)
- Adding pg_pinecone to your own app? Hand [PROMPT.md](PROMPT.md) to your coding agent.
