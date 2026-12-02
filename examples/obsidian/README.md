# Search an Obsidian vault

Sometimes, you just wanna make your Obsidian markdown files searchable, entirely locally. This is how to do that with pg_pinecone, for free, for you and your agents.

An Obsidian vault is a folder of markdown files, so pgp-search indexes it like any folder. Wikilinks (`[[Note]]`, `[[Note|text]]`, `[[Note#Heading]]`, `[[#Heading]]`, `![[embeds]]`) become plain text, and the `.obsidian/` settings folder is skipped.

`vault/` is a small sample vault: the personal notes of a fictional astronaut heading to Mars, with a crew list, a timeline, a packing list and a decision about where to land.

## Index

```bash
uv tool install git+https://github.com/pinecone-io/pg-pinecone-search
pgp-search add ~/path/to/your/vault --name notes
pgp-search search "how much personal stuff can I bring"
```

To try the sample vault, clone this repo and run `pgp-search add examples/obsidian/vault --name notes`.

## Keep it fresh

```bash
pgp-search sync notes
pgp-search sync notes --watch 60
```

`sync` re-embeds only the notes that changed and drops deleted ones. `--watch 60` repeats every 60 seconds.

## Ask your agent

```bash
pgp-search skill --install
```

The skill tells Claude Code to search with `pgp-search search --json` and to `read` the full note before quoting it. Questions to try on the sample vault:

- Why did we pick our landing site?
- How much can I bring, and what's still missing from my packing list?
- When do we get back to Earth?

Other agents: paste the output of `pgp-search skill` into `AGENTS.md`, or whichever instructions file your agent reads.

## Images

With the `gemma` embedder, `.png`, `.jpg`, `.webp` and `.gif` files in the vault are indexed too, so an image can match a text query. It needs the `local` extra, and the embedder is chosen on the first `add`:

```bash
uv tool install --force 'pgp-search[local] @ git+https://github.com/pinecone-io/pg-pinecone-search'
pgp-search add ~/path/to/your/vault --name notes --embedder gemma
```

## Notes

- Template folders are indexed like any other notes, so a template such as `Templates/Log entry template.md` can show up in results.
- Inline tags such as `#training` stay in the text and are searchable. Frontmatter is not indexed, except a `title:` field, which becomes the note's title.
