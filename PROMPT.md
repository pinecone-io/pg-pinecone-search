# Prompt: add pg_pinecone search to your app

Paste the prompt below into Claude Code, Cursor, or another coding agent, from your app's repository. It sets up semantic and hybrid search on one of your existing tables with [pg_pinecone](https://github.com/pinecone-io/pg_pinecone):

- Your rows stay in your Postgres.
- Pinecone embeds the text, called from SQL.
- Search runs inside Postgres on pg_pinecone's native engine.

pgp-search, in this repository, is a working example of the same pattern.

---

```text
Add semantic + keyword (hybrid) search to this app using pg_pinecone, a Postgres extension
(https://github.com/pinecone-io/pg_pinecone). Work in small, verifiable steps and show me the
diff for each.

## Ground rules
- Postgres stays the source of truth. Do not add a separate vector database or a sync job.
- Embeddings come from Pinecone's hosted model, called from SQL. Model: llama-text-embed-v2
  (1024 dims). Use input_type 'passage' for stored rows and 'query' for searches.
  - pinecone.embed(text, model, input_type) returns real[]; cast it with ::vector.
  - pinecone.embed_batch(text[], model, input_type) returns rows (ordinal int, embedding real[]),
    where ordinal is the 1-based position in the input array.
- The API key goes into the database with SELECT pinecone.set_api_key('<key>'), run from a
  one-off setup script or command, once per database (dev and test included). Read the key
  from PINECONE_API_KEY in .env, and make sure .env is gitignored. Never hard-code it, log it,
  or put it in a migration.
- pinecone.embed is VOLATILE: embed the query in its own statement, then pass the vector to the
  search as a bound parameter. Never put pinecone.embed(...) inside ORDER BY.

## Steps
1. Inspect the language, framework, ORM or migration tool, and how Postgres runs in dev (docker
   compose, local install, managed service).
   - Then ask me which table to make searchable, which text column(s) to embed, and whether
     searches should filter on a column (tenant, user, category).
   - Wait for my answer.
2. Get Postgres with pg_pinecone. It needs PostgreSQL 17 or 18 with pgvector and superuser
   access.
   - If Postgres is managed (RDS, Cloud SQL, Neon, Supabase, ...) or older than 17, stop and tell
     me. Do not attempt an upgrade or a workaround.
   - Docker dev setup: switch the image to pineconeteam/pg_pinecone:0.13.0-pg17, or the -pg18
     tag to match the current major. It is the pgvector image plus pg_pinecone, so existing data
     volumes of the same major keep working.
   - Otherwise: install a release archive from
     https://github.com/pinecone-io/pg_pinecone/releases and tell me what you ran.
   - Verify with: SELECT extversion FROM pg_extension WHERE extname = 'pg_pinecone'.
3. Write a migration in the project's own migration tool.
   - First define one embed-text expression and use it everywhere below, for example:
       <embed_text> = coalesce(title, '') || E'\n\n' || body
   - CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS pg_pinecone;
   - ALTER TABLE <t> ADD COLUMN embedding vector(1024);
   - ALTER TABLE <t> ADD COLUMN tsv tsvector
       GENERATED ALWAYS AS (to_tsvector('english', <embed_text>)) STORED;
   - CREATE INDEX ON <t> USING gin (tsv);
4. Backfill existing rows with a script that is safe to re-run.
   - Loop until no rows are left: take a batch with
       SELECT id, <embed_text> FROM <t> WHERE embedding IS NULL ORDER BY id LIMIT 96
     then run this, with $1 = the ids and $2 = the texts:
       UPDATE <t> SET embedding = e.embedding::vector
       FROM unnest($1::bigint[], $2::text[]) WITH ORDINALITY AS u(id, txt, ord)
       JOIN pinecone.embed_batch($2::text[], 'llama-text-embed-v2', 'passage') e
         ON e.ordinal = u.ord
       WHERE <t>.id = u.id;
   - Commit per batch.
   - If the error message contains "429" (rate or monthly limit), wait 15-60 s and retry the
     batch. If it keeps failing, stop and tell me.
5. Build the index after the backfill:
     SELECT pinecone.create_index('<t>', 'embedding', filter_column => '<filter col>');
   - Omit filter_column if there is none. It must be a smallint, integer, bigint, text or
     varchar column.
   - Then run ANALYZE <t>.
6. Keep embeddings fresh.
   - Wherever the app inserts or updates the embedded columns, set the embedding in the same
     statement:
       ... embedding = pinecone.embed(<embed_text>, 'llama-text-embed-v2', 'passage')::vector
     For high write volume, use a queued job instead. Tell me which one you chose and why.
   - Rows inserted after the build don't recalibrate the index. Add a periodic job or command
     that runs
       SELECT drift_fraction FROM pinecone.index_drift('<t>_embedding_pinecone_idx')
     and does REINDEX INDEX <t>_embedding_pinecone_idx when the result is above 0.2.
7. Add a search function or endpoint. The vector part is plain pgvector SQL.
   - First: SELECT pinecone.embed($q, 'llama-text-embed-v2', 'query')::vector
   - Then hybrid search with reciprocal rank fusion ($1 = the query vector, $2 = the query
     text, $3 = k):
       WITH vec AS (SELECT id, row_number() OVER (ORDER BY d) AS rank
                    FROM (SELECT id, embedding <=> $1::vector AS d FROM <t>
                          WHERE <filter> ORDER BY d LIMIT 40) v),
            lex AS (SELECT id, row_number() OVER (ORDER BY r DESC) AS rank
                    FROM (SELECT id, ts_rank_cd(tsv, q) AS r
                          FROM <t>, websearch_to_tsquery('english', $2) q
                          WHERE tsv @@ q AND <filter> ORDER BY r DESC LIMIT 40) l)
       SELECT coalesce(vec.id, lex.id) AS id,
              coalesce(1.0/(60+vec.rank),0) + coalesce(1.0/(60+lex.rank),0) AS score
       FROM vec FULL JOIN lex ON vec.id = lex.id ORDER BY score DESC LIMIT $3;
   - Optional: rerank the top 40 with pinecone.rerank($q, docs, 'bge-reranker-v2-m3', k). It
     returns (position, document, score), where position is 1-based into docs. Keep each
     document under about 2,000 characters: the limit is 1,024 tokens per query+document pair.
8. Write tests. They call Pinecone, so they need the key in the test database.
   - A filtered search returns only rows that match the filter.
   - A newly inserted row is searchable right away.
   - An exact identifier (a name, an error code) is found through the keyword part.

## Done means
- The index exists and is usable: after SET enable_seqscan = off, EXPLAIN on the vector subquery
  shows "Index Scan using <t>_embedding_pinecone_idx" with "Order By: (embedding <=> ...)".
  Without that setting, below roughly 10,000 rows the planner usually picks a sequential scan.
  That is expected; don't change planner settings in the app to avoid it.
- Hybrid search returns sensible results for three queries I give you.
- The README has a short "Search" section: how to set the key, run the backfill, and call the
  search.
- No API key in the repo, in logs, or in migrations.
```

---

**Later, if one Postgres server is no longer enough:** add `-c shared_preload_libraries=pg_pinecone` to the server. Then `SELECT pinecone.set_engine('<t>', 'remote')` moves that table's search to a Pinecone serverless index. Queries stay the same, and Postgres keeps every row.
