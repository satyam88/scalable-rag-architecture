"""All settings come from environment variables so API and workers share one image."""
import os

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
POSTGRES_DSN = os.getenv("POSTGRES_DSN", "postgresql://rag:lab-only@localhost:5432/rag")
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:9092")
CONNECT_URL = os.getenv("CONNECT_URL", "http://localhost:8083")

# Readers use the alias, writers use a concrete collection. That split is what
# makes a zero-downtime re-index possible.
ALIAS = os.getenv("COLLECTION_ALIAS", "rag_chunks")
DEFAULT_COLLECTION = os.getenv("COLLECTION", "rag_chunks_v1")
SHARDS = int(os.getenv("QDRANT_SHARDS", "2"))
REPLICAS = int(os.getenv("QDRANT_REPLICAS", "1"))

DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")
DENSE_DIM = int(os.getenv("DENSE_DIM", "384"))
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
MODEL_CACHE = os.getenv("MODEL_CACHE") or None

CHUNK_TOKENS = int(os.getenv("CHUNK_TOKENS", "256"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))

# Debezium writes here, keyed by doc_id: all changes to one document stay in order.
TOPIC = "rag.public.documents"
DLQ = "rag.documents.dlq"
PARTITIONS = int(os.getenv("KAFKA_PARTITIONS", "12"))  # upper limit on useful workers
KAFKA_REPLICATION = int(os.getenv("KAFKA_REPLICATION", "1"))
BATCH_DOCS = int(os.getenv("BATCH_DOCS", "16"))
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "5"))

CANDIDATES = int(os.getenv("CANDIDATES", "30"))
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0"))
# If a question names an identifier (amber-billing, ERR-48213), drop passages that
# contain none of the named identifiers. Turn off if it rejects too much on your data.
REQUIRE_IDENTIFIER = os.getenv("REQUIRE_IDENTIFIER", "true").lower() == "true"
CACHE_COLLECTION = "semantic_cache"
# Measured with lab/cache_eval.py: lower values return wrong answers. Re-measure this
# whenever the embedding model changes.
CACHE_MIN_SIMILARITY = float(os.getenv("CACHE_MIN_SIMILARITY", "0.98"))
CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))
MAX_INFLIGHT = int(os.getenv("MAX_INFLIGHT", "16"))

GENERATOR = os.getenv("GENERATOR", "extractive")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")

# Raise this when prompt or retrieval CODE changes. Together with the settings below it is
# part of every cache key, so a deployment never serves answers made by the old pipeline.
PIPELINE_VERSION = 1
FINGERPRINT = [
    PIPELINE_VERSION, GENERATOR, CLAUDE_MODEL, DENSE_MODEL, SPARSE_MODEL, RERANK_MODEL,
    CANDIDATES, TOP_K, MIN_RERANK_SCORE, REQUIRE_IDENTIFIER,
]

# LAB ONLY: "key:tenant:role+role". In production the gateway verifies an identity
# token (OIDC) and tenant and roles come from its signed claims.
_DEMO_KEYS = ",".join(
    f"lab-key-{t}:{t}:staff,lab-key-{t}-admin:{t}:staff+admin"
    for t in ("acme", "globex", "initech", "umbrella")
)
API_KEYS = {
    key: (tenant, tuple(sorted(roles.split("+"))))
    for key, tenant, roles in (
        entry.split(":") for entry in os.getenv("API_KEYS", _DEMO_KEYS).split(",")
    )
}
