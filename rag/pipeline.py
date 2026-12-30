"""Online path: caches -> hybrid search (ANN + BM25, RRF) -> rerank -> LLM -> citations."""
import hashlib
import json
import time
from contextlib import contextmanager

from prometheus_client import Counter, Histogram

from rag import config, models, semantic_cache, state, store
from rag.generate import generate

STAGE = Histogram(
    "rag_stage_seconds", "Time per query stage", ["stage"],
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
CACHE = Counter("rag_cache_total", "Answers by cache result", ["result"])


@contextmanager
def timed(stage: str, timings: dict):
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        STAGE.labels(stage).observe(elapsed)
        timings[stage] = round(elapsed * 1000, 1)


def cache_scope(tenant: str, roles, epoch: str) -> str:
    """Everything besides the question that changes the answer. Shared by both caches."""
    return json.dumps([tenant, sorted(roles), epoch, config.FINGERPRINT])


def exact_key(scope: str, question: str) -> str:
    normalized = " ".join(question.lower().split())
    return "answer:" + hashlib.sha256(json.dumps([scope, normalized]).encode()).hexdigest()


def passage(hit: dict) -> str:
    return f"{hit['title']} | {hit['section']}\n{hit['text']}"


def mentions_identifier(question: str, hit: dict) -> bool:
    """Look-alike names get high rerank scores, so a score threshold cannot reject them."""
    wanted = set(semantic_cache.identifiers(question).split())
    return not wanted or bool(wanted & set(semantic_cache.identifiers(passage(hit)).split()))


def retrieve(qdrant, tenant, roles, question: str, dense, sparse, timings: dict) -> list[dict]:
    with timed("search", timings):
        hits = store.search(qdrant, tenant, roles, dense, sparse, config.CANDIDATES)
    if config.REQUIRE_IDENTIFIER:
        hits = [hit for hit in hits if mentions_identifier(question, hit)]
    with timed("rerank", timings):
        scores = models.rerank(question, [passage(hit) for hit in hits])
    for hit, score in zip(hits, scores, strict=True):
        hit["rerank_score"] = float(score)
    hits.sort(key=lambda h: h["rerank_score"], reverse=True)
    return [h for h in hits if h["rerank_score"] >= config.MIN_RERANK_SCORE][: config.TOP_K]


def answer(r, qdrant, tenant: str, roles, question: str) -> dict:
    timings: dict = {}

    def done(result: dict, cache: str) -> dict:
        CACHE.labels(cache).inc()
        return {**result, "cache": cache, "timings_ms": timings}

    # Read the epoch BEFORE retrieval: if the index changes during this request, the
    # answer is stored under an epoch that nobody will read again.
    scope = cache_scope(tenant, roles, state.epoch(r, tenant))
    key = exact_key(scope, question)
    if cached := r.get(key):
        return done(json.loads(cached), "exact")
    with timed("embed", timings):
        dense, sparse = models.embed_query(question)
    with timed("semantic_cache", timings):
        similar = semantic_cache.lookup(qdrant, scope, question, dense)
    if similar:
        return done(similar, "semantic")

    chunks = retrieve(qdrant, tenant, roles, question, dense, sparse, timings)
    with timed("generate", timings):
        result = generate(question, chunks)
    result["sources"] = [
        {k: chunk[k] for k in ("doc_id", "title", "section", "rerank_score")} for chunk in chunks
    ]
    r.set(key, json.dumps(result), ex=config.CACHE_TTL)
    if chunks:  # do not spread "not found" to similar questions
        semantic_cache.save(qdrant, scope, question, dense, result)
    return done(result, "miss")
