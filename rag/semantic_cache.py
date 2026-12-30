"""Semantic cache: reuse an answer when a NEW question means the same as an old one.

Embeddings score "timeout of amber-billing?" and "timeout of amber-catalog?" as almost
equal, so similarity alone returns confident wrong answers. These guards reduce that risk:
  1. same tenant and same roles, so a cached answer never bypasses the ACL
  2. same index epoch, so nothing outlives a document change
  3. same identifiers (names with hyphens, codes, numbers) in both questions
  4. a strict similarity threshold, chosen by measurement (lab/cache_eval.py)
"""
import json
import re
import time
import uuid

from qdrant_client import models

from rag import config
from rag.store import match


def identifiers(question: str) -> str:
    """Tokens where one character changes the answer: amber-billing, ERR-48213, v2.1."""
    tokens = re.findall(r"\w+(?:[-_./]\w+)*", question.lower())
    return " ".join(sorted({t for t in tokens if re.search(r"[\d\-_./]", t)}))


def create(qdrant) -> None:
    if qdrant.collection_exists(config.CACHE_COLLECTION):
        return
    qdrant.create_collection(
        config.CACHE_COLLECTION,
        vectors_config=models.VectorParams(
            size=config.DENSE_DIM, distance=models.Distance.COSINE),
    )
    for field in ("scope", "identifiers"):
        qdrant.create_payload_index(
            config.CACHE_COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    qdrant.create_payload_index(
        config.CACHE_COLLECTION, "expires_at", models.PayloadSchemaType.INTEGER)


def lookup(qdrant, scope: str, question: str, vector: list[float]) -> dict | None:
    hits = qdrant.query_points(
        config.CACHE_COLLECTION,
        query=vector,
        limit=1,
        score_threshold=config.CACHE_MIN_SIMILARITY,
        query_filter=models.Filter(
            must=[
                match("scope", scope),
                match("identifiers", identifiers(question)),
                models.FieldCondition(key="expires_at", range=models.Range(gt=int(time.time()))),
            ]
        ),
    ).points
    return json.loads(hits[0].payload["result"]) if hits else None


def save(qdrant, scope: str, question: str, vector: list[float], result: dict) -> None:
    qdrant.upsert(
        config.CACHE_COLLECTION,
        [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "scope": scope,
                    "identifiers": identifiers(question),
                    "expires_at": int(time.time()) + config.CACHE_TTL,
                    "result": json.dumps(result),
                },
            )
        ],
    )


def purge(qdrant) -> None:
    """Expired entries are never returned; this frees their space. Run it on a schedule."""
    expired = models.FieldCondition(key="expires_at", range=models.Range(lte=int(time.time())))
    qdrant.delete(
        config.CACHE_COLLECTION,
        points_selector=models.FilterSelector(filter=models.Filter(must=[expired])),
    )
