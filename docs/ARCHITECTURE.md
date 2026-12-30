# Scalable RAG architecture

How to answer questions over millions of private documents, quickly, with citations, and without
showing anyone a document they may not read.

## 1. The idea in one minute

A RAG system has two separate paths:

- **Ingestion** runs in the background. It turns each document into small text chunks, turns each
  chunk into a vector, and stores both.
- **Query** runs for each request. It turns the question into a vector, finds the closest chunks,
  and gives their **text** to the LLM.

They scale differently. Ingestion needs throughput and may lag. Queries need low latency.

### "Who converts the vector into chunks during retrieval?"

**Nobody. That conversion does not happen, and it is not possible.** An embedding cannot be turned
back into its original text.

| Step | When | Done by |
|---|---|---|
| Document to chunks | Ingestion | The chunker in the worker |
| Chunk to vector | Ingestion | The embedding model |
| Store vector **and** chunk text together | Ingestion | The vector DB |
| Question to vector | Query | The same embedding model |
| Find the nearest vectors | Query | The vector DB |
| Return the text stored next to them | Query | The vector DB, as a lookup |

The vector is like an index card: you search the cards, then read the page the card points to.

## 2. The parts

| Diagram box | In this project | At large scale | Code |
|---|---|---|---|
| Source (DB / API) | Postgres | Your databases, wikis, file stores | `deploy/postgres/init.sql` |
| CDC + queue | Debezium, Kafka (12 partitions) | 3+ brokers, more partitions | `rag/setup.py` |
| Autoscaled worker | Docker replicas | Kubernetes + KEDA, GPU embedding | `rag/worker.py` |
| Vector DB | Qdrant, 1 node | Sharded, replicated cluster | `rag/store.py` |
| API gateway | API key to tenant and roles | OIDC at a gateway, rate limits | `rag/api.py` |
| Semantic caching | Redis (exact) + Qdrant (similar) | Same | `rag/semantic_cache.py` |
| Hybrid search + RRF | One Qdrant query | Same | `rag/store.py` |
| Cross-encoder reranker | MiniLM on CPU | Larger model on GPU | `rag/models.py` |
| LLM + citations | Claude, or off | Same, with token budgets | `rag/generate.py` |

## 3. Ingestion

### CDC and Kafka

Debezium reads the Postgres write-ahead log, so every insert, update and delete becomes a Kafka
event. The application does not need to remember to notify the RAG system, and there is no
nightly full scan.

- **The key is `doc_id`.** Kafka keeps order within a key, so an old version cannot overtake a
  newer one.
- **The topic is compacted.** Kafka keeps the latest event of each document. A new index can be
  built by replaying the topic, with no load on the database.
- **`REPLICA IDENTITY FULL` matters.** Without it, an update that changes only the permissions
  leaves a large body out of the event, and a placeholder would be indexed instead of the text.
- **Permissions travel the same way.** Removing a role in Postgres removes access in search,
  in about a second in this project.

Kafka's default message limit is about 1 MB. For large files, put the file in object storage and
send only its location.

### Worker steps

1. **Split** at headings with LangChain `MarkdownHeaderTextSplitter`, so a chunk does not mix topics.
2. **Tokenize** with the embedding model's own tokenizer. Models silently cut off text beyond
   their limit, and that limit is counted in their tokens, not in words.
3. **Chunk** long sections with LangChain `RecursiveCharacterTextSplitter`: up to 256 tokens, up to
   40 of them overlapping, cut at a paragraph, line, sentence or word.
4. **Embed** the chunk with its document title and heading in front. "Kept for 30 days" means
   nothing without knowing what is kept.
5. **Write** the new version, **then delete** the old one, **then commit** the Kafka offset.

### What happens when things fail

| Failure | Result |
|---|---|
| Worker dies mid-batch | The offset was not committed, so another worker repeats the batch. Point ids are derived from document, version and position, so repeats overwrite and never duplicate |
| Broken document | Goes to the dead letter topic; the rest of the batch continues |
| Vector DB is down | Worker retries, then exits without committing. Good documents are **not** sent to the dead letter topic |
| More workers than partitions | The extra workers stay idle. Partitions are the upper limit, so choose them generously |

## 4. Vector storage

- **INT8 quantization** stores each number in 1 byte instead of 4. The small copy stays in RAM and
  the full vectors stay on disk. The search takes twice as many candidates from the small copy and
  rescores them with the full vectors.
- **One graph per tenant** (`m=0, payload_m=16`). Every query is filtered by tenant, so one global
  graph would waste memory and lose accuracy under filtering. If you have a single tenant, use a
  normal global graph instead.
- **Readers use an alias**, writers use a real collection. This allows a new embedding model
  without downtime.

Measured with 100,000 synthetic vectors (`make bench`):

| Search | Recall@10 | p50 ms | p95 ms |
|---|---|---|---|
| Exact scan | 1.000 | 4.3 | 7.6 |
| INT8, no rescoring | 0.940 | 2.2 | 4.5 |
| INT8 + rescoring | 1.000 | 2.1 | 5.0 |

At this size an exact scan is still fast. Its cost grows with the number of vectors, while HNSW
grows much more slowly, so the gap widens with scale.

### Zero-downtime re-index

Vectors from different models cannot be compared, so changing the model means re-embedding all
documents:

1. Create `rag_chunks_v2` and start workers for it. They form a new consumer group, so they replay
   the topic from the start while v1 keeps serving **and** keeps receiving updates.
2. Compare quality on v2.
3. Move the alias in one atomic step. The tool refuses if v2 is behind or incomplete.
4. Keep v1 until you are sure. Rolling back is the same alias move.

If the new model has different dimensions, query encoding has to change at the same moment: deploy
a second API version that reads the v2 collection and shift traffic to it.

## 5. Query

### Hybrid search and RRF

- **Vector search** (cosine similarity with an approximate nearest neighbour index) finds meaning:
  "disaster" matches "recovery point objective".
- **BM25** finds exact terms: `ERR-48213` or a service name.

Their scores are on different scales and cannot be added. **Reciprocal Rank Fusion** uses only the
positions: each result earns `1 / (k + rank)` from each list, and the sums decide the order.

### Reranking

Search compares vectors made separately. A cross-encoder reads question and passage **together**,
which is more accurate but too slow for the whole corpus. So: search finds 30 candidates, the
reranker picks 5.

Results on 200 generated questions (`make eval`):

| Strategy | Recall@1 | Recall@5 | MRR@5 | Recall@5 on error codes |
|---|---|---|---|---|
| Vector only | 0.895 | 0.975 | 0.924 | 0.927 |
| BM25 only | 1.000 | 1.000 | 1.000 | 1.000 |
| Hybrid (RRF) | 0.990 | 1.000 | 0.995 | 1.000 |
| Hybrid + reranker | 1.000 | 1.000 | 1.000 | 1.000 |

BM25 is perfect here only because each question repeats an exact name or code. Real users do not
write that way. **Run this on your own questions before you choose a strategy.**

### Refusing to answer

Testing found a serious error: asked about `maple-search`, which that user could not see, the
system confidently returned the timeout of `maple-catalog`. The reranker scores look-alike names
highly, so no score threshold separates them. The fix is a rule: when a question contains an
identifier, passages without any of those identifiers are dropped, and the system says it found
nothing.

### LLM and citations

- The model receives only the selected passages, with citations enabled, so each quote points to a
  real passage.
- Passages are labelled as untrusted data. A document may contain "ignore your instructions", so
  the model that reads documents should not also hold powerful tools.
- **About "temperature 0.1":** a low temperature is common advice, but current Claude models reject
  the parameter. It was never what made answers truthful: it reduces variation, not mistakes.
  Grounding comes from good passages, instructions, citations and permission to say "not found".

## 6. Caching

| Layer | Matches | Cost saved |
|---|---|---|
| Exact (Redis) | Same question text | Everything |
| Semantic (Qdrant) | Same meaning | Search, reranking and LLM |

### A semantic cache can return wrong answers

"Who is the **primary** contact?" and "Who is the **secondary** contact?" look almost the same to an
embedding model. `make cache-eval` measures this with deliberately tricky pairs:

| Similarity threshold | Rewordings reused (good) | Other service (wrong) | Other service, with guard | Other fact, same service (wrong) |
|---|---|---|---|---|
| 0.90 | 99% | 78% | 0% | **72%** |
| 0.95 | 74% | 10% | 0% | **34%** |
| 0.97 | 51% | 0% | 0% | **7%** |
| **0.98 (default)** | 26% | 0% | 0% | 0% |

Many examples use 0.90 to 0.95. In this test those values give wrong answers often. This project
therefore uses 0.98 **and** requires the same names, codes and numbers in both questions. The
price is fewer hits. Zero errors in this small test is not a guarantee: if a wrong answer is
costly, use the exact cache only.

### Cache keys

Every key contains the **tenant, roles, index epoch and pipeline fingerprint**:

- Without roles, an admin's cached answer would leak to other staff.
- Without the epoch, answers would outlive the document they came from.
- Without the fingerprint, a new deployment would keep serving answers from the old code. This
  happened while building this project.

The epoch clears a tenant's cache on every change to its documents. If documents change every few
seconds, that leaves few hits; then store the source document ids with each answer and remove only
the affected entries.

## 7. Access control

- Tenant and roles come from the verified credential, never from the request body.
- The filter runs **inside** the vector search. Filtering afterwards can leave too few results, and
  one forgotten check becomes a leak.
- Authentication comes **before** the cache.
- The test data gives all tenants the same service names with different facts, so a leak shows up as a
  wrong answer. `make eval` fails if any result is outside the caller's access.

Customers with strict isolation or very large data can get their own shard or collection.

## 8. Sizing for 10 million documents

`make size` calculates this. Assumptions: 10 chunks per document, 1,024 dimensions, 2 replicas,
500 chunks per second per embedding worker (an assumed GPU figure: measure yours).

| Item | Result | How |
|---|---|---|
| Chunks | 100 million | 10M x 10 |
| Full vectors | 410 GB | 100M x 1,024 x 4 bytes |
| INT8 vectors | 102 GB | a quarter of that |
| RAM in the cluster | about 300 GB | (INT8 + graph) x 1.3 headroom x 2 replicas |
| Disk in the cluster | about 2 TB | vectors, text and graph x 1.5 x 2 replicas |
| Nodes with 128 GB RAM | 4 | RAM used to 70% |
| First full load | 5.6 hours | 10 workers |

This is an estimate for planning. Load 1% of your real data, measure, then extrapolate.

### What to scale first

| Sign | Likely limit | Action |
|---|---|---|
| Kafka lag grows | Embedding | More workers up to the partition count, then GPUs |
| `rerank` stage is slow | CPU | Fewer candidates, more API replicas, or a GPU reranker service |
| `search` stage is slow | Vector DB | Keep INT8 in RAM, add shards or replicas |
| API returns 503 | Too many requests at once | More API replicas |
| LLM cost is high | Tokens | Fewer or shorter passages, better cache hit rate |

In local tests the reranker is the largest part of the latency. At 40 parallel clients one API instance
rejected 170 of 200 requests with a fast 503 and answered the other 30 in about a second. That is
intentional: rejecting early is better than making everyone time out.

## 9. What to monitor

- **Freshness:** Kafka lag, CDC connector state, time from database change to searchable.
- **Quality:** recall on a fixed question set in CI, share of "not found", user feedback.
- **Speed:** p95 per stage. `/metrics` exposes `rag_stage_seconds` and `rag_cache_total`.
- **Safety:** results outside the caller's access must be 0. Alert on any.
- **Postgres disk:** if the CDC connector stops, Postgres keeps its log files until it returns and
  can fill the disk. Alert on replication slot lag and set `max_slot_wal_keep_size`.

## 10. Production checklist

- [ ] Replace demo API keys with OIDC tokens; take tenant and roles from signed claims
- [ ] TLS and authentication for Kafka, Kafka Connect, Qdrant, Redis and Postgres
- [ ] A separate Postgres user for CDC with only the rights it needs
- [ ] Secrets in a secret manager
- [ ] At least 3 Kafka brokers with replication 3; Qdrant replication of 2 or more
- [ ] Tested backups and restore for Qdrant (a rebuild from Kafka also works, but takes hours)
- [ ] Rate limits and token budgets per tenant
- [ ] A question set from real users, running in CI
- [ ] A decision about personal data: what may be indexed, sent to the LLM and cached
- [ ] A scheduled `python -m rag.admin purge-cache`
