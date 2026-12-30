# Scalable RAG architecture lab

A retrieval-augmented generation (RAG) system designed for millions of documents, with a lab
you can run on a laptop. Everything except the optional LLM runs locally, with no API key.

![RAG architecture: a source database feeds Kafka through CDC, autoscaled workers write to the vector DB; a user request passes the API gateway, semantic cache, hybrid search, RRF, reranker and LLM, and returns an answer with citations](docs/images/architecture.png)

> The lab follows this design with one difference: it does not set temperature 0.1, because
> current Claude models reject that parameter. See
> [LLM and citations](docs/ARCHITECTURE.md#llm-and-citations).

<details>
<summary>Text version of the diagram, with the tools used in the lab</summary>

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
- **[Lab guide](docs/LAB.md)**: 10 hands-on exercises, including failure drills

## Quick start

You need Docker with about 6 GB of free memory, and `make`.

```bash
make up        # build and start everything (the first run downloads images and models)
make corpus    # write 2,000 documents to Postgres; CDC does the rest
make wait      # wait until every document is searchable (about 3 minutes)
make eval      # measure retrieval quality and check access control
```

Ask a question:

```bash
curl -s localhost:8000/query -H 'X-API-Key: lab-key-acme' -H 'Content-Type: application/json' \
  -d '{"question": "How long are database backups retained for maple-catalog?"}'
```

By default the API returns the best matching passage. For answers written by Claude, copy
`.env.example` to `.env`, set `GENERATOR=claude` and `ANTHROPIC_API_KEY`, then run `make up`.
API usage is billed to your account.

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
which makes retrieval easier than on real documents. The lab has not been run with millions of
documents. The sizing in the architecture document is a calculation, not a test result.

## Layout

| Path | Content |
|---|---|
| `rag/` | The application: setup, worker, pipeline, caches, API, admin commands |
| `lab/` | Corpus generator, evaluation, CDC drill, load test, benchmark, sizing |
| `tests/` | Unit tests (no services needed) and integration tests |
| `deploy/k8s/` | Example Kubernetes manifests with HPA and KEDA. Schema-checked, not deployed |
| `.github/workflows/` | CI: unit tests plus the whole stack end to end |

## Before production

The lab uses demo keys and passwords, no TLS and one node of each service. See
[the production checklist](docs/ARCHITECTURE.md#10-production-checklist).
