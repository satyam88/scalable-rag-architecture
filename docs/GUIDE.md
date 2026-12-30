# Hands-on guide

Ten exercises, about 60 to 90 minutes. Do 1 to 3 first; the others can be done in any order, but
leave 10 for last.

**You need** Docker (12 GB of memory for Docker is comfortable), `make`, `curl`, and free ports
8000 and 6333.

## 1. Start the platform

```bash
make up
```

This starts Postgres, Kafka, Kafka Connect, Redis, Qdrant, two workers and the API. A one-time
`setup` container creates the topics, the collections and the CDC connector.

```bash
docker compose ps
docker compose logs setup
```

**Expect:** `ready: alias rag_chunks -> rag_chunks_v1, CDC connector running`.

## 2. Load documents

```bash
make corpus
make status
make wait
```

`make corpus` only writes rows to Postgres. Nothing tells the workers directly: Debezium sees the
rows and Kafka delivers them.

**Expect:** lag falls to 0, then `documents=2000 chunks=10000`.

Run `make corpus` again. Lag stays at 0, because unchanged rows create no events.

Vectors and text can be viewed at <http://localhost:6333/dashboard>. Open a point and note that the
chunk **text** is stored next to the vector.

## 3. Ask questions

Open <http://localhost:8000> and run the five examples from left to right. The last two ask the
same question as staff and as admin: only admin gets an answer.

The page calls the same API you can use from a terminal:

```bash
curl -s localhost:8000/query -H 'X-API-Key: lab-key-acme' -H 'Content-Type: application/json' \
  -d '{"question": "How long are database backups retained for maple-catalog?"}' | python3 -m json.tool
```

Look at `citations`, `cache` and `timings_ms`. Now try:

| Change | Expect |
|---|---|
| The same question again | `"cache": "exact"` |
| "For how long are database backups retained for maple-catalog?" | `"cache": "semantic"` |
| `maple-search` instead of `maple-catalog` | Not found, instead of an answer about another service |
| Key `lab-key-globex` | A different number: another tenant's document |
| Key `wrong` | 401 |

## 4. Measure retrieval quality

```bash
make eval
```

**Expect:** a table comparing four strategies, and `results outside the caller's access: 0`.
**Think about:** why is vector-only search weakest on error codes? Why is BM25 perfect here, and
why would it not be with real users?

## 5. Follow a change from database to search

```bash
make cdc
```

This inserts, updates, restricts and deletes one document, and times each step.
**Expect:** each change is searchable within a few seconds.

## 6. Test the semantic cache

```bash
make cache-eval
```

**Find** the lowest threshold with no wrong hits, then see how many good hits it costs. Compare the
guard `off` and `on` rows.

## 7. Kill a worker

Load more documents, then kill a worker while it works:

```bash
make corpus DOCS=4000
docker kill scalable-rag-lab-worker-1
make wait
make status
```

**Expect:** 4,000 documents and exactly 20,000 chunks. Kafka moves the dead worker's partitions
after about 15 seconds. Bring the worker back with `make scale WORKERS=2`.

## 8. Send a broken document

```bash
docker compose exec postgres psql -U rag -c "INSERT INTO documents VALUES ('acme/broken', 'acme', 'Broken', '', '{staff}')"
docker compose run --rm --no-deps tools python -m rag.admin dlq
```

**Expect:** `acme/broken` with the error `empty body`, while other documents continue normally.
Remove it with:

```bash
docker compose exec postgres psql -U rag -c "DELETE FROM documents WHERE doc_id = 'acme/broken'"
```

## 9. Load and scale

```bash
make load
docker compose run --rm --no-deps tools python -m lab.loadtest --url http://api:8000 --concurrency 40
make bench
make size
```

**Expect:** with 40 clients many requests get a fast 503 while accepted ones stay near a second.
Try `make bench VECTORS=300000` and watch the exact scan slow down. Then change the plan:
`docker compose run --rm --no-deps tools python -m lab.sizing --docs 50000000`.

Scaling workers: `make scale WORKERS=4`. On one laptop this helps little, because all workers share
the same CPU. On a cluster, KEDA does it from Kafka lag; see `deploy/k8s/worker.yaml`.

## 10. Re-index without downtime

```bash
make reindex
```

Keep asking questions while it runs: v1 answers until the alias moves. Then make v2 permanent:

```bash
cp -n .env.example .env
sed -i.bak 's/^COLLECTION=.*/COLLECTION=rag_chunks_v2/' .env && rm .env.bak
make up
docker rm -f rag-reindex
docker compose run --rm --no-deps tools python -m rag.admin drop rag_chunks_v1
make status
```

## Answers from Claude (optional)

Copy `.env.example` to `.env`, set `GENERATOR=claude` and `ANTHROPIC_API_KEY`, and run `make up`.
Ask a question from exercise 3: the answer is now a sentence, and each citation quotes its source.
This costs money per question. If you see a 502, read the message in the response.

## Run the tests

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
make test
make integration
```

`make integration` needs exercises 1 and 2 to be done.

## Clean up

```bash
make clean
```

This stops everything and **deletes all local data**.

## Troubleshooting

| Problem | Try |
|---|---|
| `setup` exits with an error | `docker compose logs setup connect` |
| Lag does not fall | `docker compose logs worker` |
| Kafka or Connect restarts | Give Docker more memory |
| Port already in use | Change the left side of the port in `docker-compose.yml` |
