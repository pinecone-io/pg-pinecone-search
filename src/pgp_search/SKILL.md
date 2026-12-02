---
name: pgp-search
description: Search and read documentation and notes the user indexed locally with pgp-search. Use for questions about libraries, APIs and internal docs, and to read a complete docs page as markdown instead of fetching a summary.
---

# pgp-search

A local index of docs sites and markdown notes. Run these commands with the shell tool.

- `pgp-search sources`: what is indexed.
- `pgp-search search "<question or exact identifier>" --json`: passages with `location`, `heading` and `body`. Options: `--source <name>`, `-k <n>` (default 8).
- `pgp-search read "<location>"`: the complete page as markdown, verbatim. Pages over 60,000 characters end with the `--start` offset for the next part.

`read` also takes a docs URL that isn't indexed: it fetches the page as markdown (trying its `.md` variant) and indexes it. Use `read` instead of a web fetch for docs pages.

When the user means their own notes ("my notes", "our meeting notes"), run `pgp-search sources` and pass that source with `--source <name>`.

Search results are passages. Before quoting or summarizing a page or note, `read` it in full.

Ask the user before running `pgp-search add <url-or-folder>`: it indexes a whole site or folder.
