# Scalable RAG Architecture

A retrieval-augmented generation (RAG) system designed for millions of documents, which
you can also run on a laptop. Everything except the optional LLM runs locally, with no API key.

![RAG architecture: a source database feeds Kafka through CDC, autoscaled workers write to the vector DB; a user request passes the API gateway, semantic cache, hybrid search, RRF, reranker and LLM, and returns an answer with citations](docs/images/architecture.png)

> This project follows this design with one difference: it does not set temperature 0.1, because
> current Claude models reject that parameter. See
> [LLM and citations](docs/ARCHITECTURE.md#llm-and-citations).

<details>
<summary>Text version of the diagram, with the tools used</summary>

```mermaid
flowchart LR
  subgraph ingest [Ingestion, runs in the background]
    PG[(Source DB<br/>Postgres)] -->|CDC: Debezium| K[Kafka]
    K --> W[Autoscaled workers<br/>split, tokenize, chunk, embed]
  end
  W --> V[(Vector DB: Qdrant<br/>INT8 + ACL)]
  subgraph query [Query, runs per request]
    U[User] --> G[API<br/>authentication + RBAC]
    G --> C{Exact and<br/>semantic cache}
    C -->|miss| H[Hybrid search<br/>ANN cosine + BM25]
    H --> F[RRF] --> R[Cross-encoder<br/>reranker] --> L[LLM] --> A[Answer with citations]
  end
  H <--> V
  C -.->|hit| U
  A --> U
```

</details>

- **[Architecture](docs/ARCHITECTURE.md)**: how each part works, why, and how to size it
- **[Hands-on guide](docs/GUIDE.md)**: 10 hands-on exercises, including failure drills

## Quick start

You need Docker with about 6 GB of free memory, and `make`.

```bash
make up        # build and start everything (the first run downloads images and models)
make corpus    # write 2,000 documents to Postgres; CDC does the rest
make wait      # wait until every document is searchable (about 3 minutes)
make eval      # measure retrieval quality and check access control
```

Open <http://localhost:8000> to ask questions in the browser. Choose which user to ask as, and
see the answer, its citations, cache hits and the time each stage took.

Or use the API directly:

```bash
curl -s localhost:8000/query -H 'X-API-Key: lab-key-acme' -H 'Content-Type: application/json' \
  -d '{"question": "How long are database backups retained for maple-catalog?"}'
```

By default the API returns the best matching passage. For answers written by Claude, copy
`.env.example` to `.env`, set `GENERATOR=claude` and `ANTHROPIC_API_KEY`, then run `make up`.
API usage is billed to your account.

## Models and text splitting

Everything here is set in [`rag/config.py`](rag/config.py) and can be changed with environment
variables.

| Step | What is used | Setting |
|---|---|---|
| Text splitting, step 1 | LangChain `MarkdownHeaderTextSplitter`: split at headings | `rag/chunking.py` |
| Text splitting, step 2 | LangChain `RecursiveCharacterTextSplitter`: cut long sections at a paragraph, line, sentence or word | `rag/chunking.py` |
| Chunk size | Up to 256 tokens | `CHUNK_TOKENS` |
| Chunk overlap | Up to 40 tokens, about 16% | `CHUNK_OVERLAP` |
| Token counting | The embedding model's own tokenizer | follows `DENSE_MODEL` |
| Embedding | `BAAI/bge-small-en-v1.5`, 384 dimensions, English | `DENSE_MODEL`, `DENSE_DIM` |
| Keyword search | `Qdrant/bm25` | `SPARSE_MODEL` |
| Reranking | `Xenova/ms-marco-MiniLM-L-6-v2`, picks 5 of 30 passages | `RERANK_MODEL` |
| Answer (optional) | `claude-opus-5-6` | `CLAUDE_MODEL` |

- Text splitting uses no AI model.
- The overlap applies only when a section is longer than 256 tokens. It repeats whole sentences or
  lines, so it is smaller than 40 tokens, or absent, when the last one is longer than that. Two
  sections never overlap.
- `MarkdownHeaderTextSplitter` removes indentation and blank lines by default. The code protects
  them, so code, YAML and nested lists stay intact in citations.
- The document title and section heading are added in front of each chunk before embedding.
- After changing the embedding model or the chunk settings, every document must be
  [re-indexed](docs/GUIDE.md#10-re-index-without-downtime). A model change also needs an image
  rebuild, because the models are stored in the image.

## Who can see which document

Each document has a tenant and a list of allowed roles in Postgres. The filter runs inside the
search, so a restricted document never reaches the answer, the citations or the source list. The
caches are separate for each tenant and set of roles.

To make a document admin-only:

```bash
docker compose exec postgres psql -U rag -c "UPDATE documents SET allowed_roles = '{admin}' WHERE doc_id = 'acme/svc-000123'"
```

The change reaches search through CDC, usually within a few seconds. More in
[Access control](docs/ARCHITECTURE.md#7-access-control).

## Measured results

Apple Silicon laptop, Docker limited to 12 CPUs and 12 GB, no GPU, LLM off.

| What | Result |
|---|---|
| Ingestion after 1 of 2 workers was killed | 2,000 of 2,000 documents, no duplicate chunks |
| Database change to searchable | 1.0 to 2.1 s (7.7 s for the first change after a worker restart) |
| Recall@5, vector search only / full pipeline | 0.975 / 1.000 |
| Search results outside the caller's access | 0 |
| INT8 + rescoring, 100,000 vectors | recall@10 1.000, p50 2.1 ms |
| Query latency without cache, 1 client | p50 172 ms, p95 360 ms |

**Read these with care.** The corpus is synthetic and its questions repeat exact service names,
which makes retrieval easier than on real documents. It has not been run with millions of
documents. The sizing in the architecture document is a calculation, not a test result.

## Layout

| Path | Content |
|---|---|
| `rag/` | The application: setup, worker, pipeline, caches, API, admin commands, web page |
| `lab/` | Corpus generator, evaluation, CDC drill, load test, benchmark, sizing |
| `tests/` | Unit tests (no services needed) and integration tests |
| `deploy/k8s/` | Example Kubernetes manifests with HPA and KEDA. Schema-checked, not deployed |
| `.github/workflows/` | CI: unit tests plus the whole stack end to end |

## Before production

The local setup uses demo keys and passwords, no TLS and one node of each service. See
[the production checklist](docs/ARCHITECTURE.md#10-production-checklist).
