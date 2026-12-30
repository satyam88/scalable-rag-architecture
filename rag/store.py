"""Vector store: collection layout, writes, aliases and hybrid search."""
import uuid

from qdrant_client import QdrantClient, models

from rag import config

NAMESPACE = uuid.UUID("6f1c1f0e-4c38-4c55-9a53-6a1f7c1f2b11")


def client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY, timeout=30)


def match(key: str, value: str) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def access_filter(tenant: str, roles) -> models.Filter:
    """The ACL. Same tenant AND at least one role the document allows."""
    return models.Filter(
        must=[
            match("tenant", tenant),
            models.FieldCondition(key="allowed_roles", match=models.MatchAny(any=list(roles))),
        ]
    )


def create_collection(qdrant: QdrantClient, name: str) -> None:
    if qdrant.collection_exists(name):
        return
    qdrant.create_collection(
        name,
        vectors_config={
            # Full-size vectors live on disk; the int8 copies below stay in RAM.
            "dense": models.VectorParams(
                size=config.DENSE_DIM, distance=models.Distance.COSINE, on_disk=True
            )
        },
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        shard_number=config.SHARDS,
        replication_factor=config.REPLICAS,
        on_disk_payload=True,
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=0.99, always_ram=True
            )
        ),
        # Every query is filtered by tenant, so build one graph per tenant
        # (payload_m) rather than one global graph (m).
        hnsw_config=models.HnswConfigDiff(m=0, payload_m=16),
    )
    qdrant.create_payload_index(
        name, "tenant", models.KeywordIndexParams(type="keyword", is_tenant=True)
    )
    qdrant.create_payload_index(name, "allowed_roles", models.PayloadSchemaType.KEYWORD)
    qdrant.create_payload_index(name, "doc_id", models.PayloadSchemaType.KEYWORD)
    qdrant.create_payload_index(name, "seq", models.PayloadSchemaType.INTEGER)


def point_id(doc_id: str, lsn: int, seq: int) -> str:
    """Same change gives the same id, so a redelivered event overwrites, never duplicates."""
    return str(uuid.uuid5(NAMESPACE, f"{doc_id}|{lsn}|{seq}"))


def delete_document(
    qdrant: QdrantClient, collection: str, doc_id: str, older_than: int | None = None
) -> None:
    """Delete all chunks of a document, or only versions older than one database change."""
    must = [match("doc_id", doc_id)]
    if older_than is not None:
        must.append(models.FieldCondition(key="lsn", range=models.Range(lt=older_than)))
    qdrant.delete(
        collection, points_selector=models.FilterSelector(filter=models.Filter(must=must)),
        wait=True,
    )


def count_documents(qdrant: QdrantClient, collection: str) -> int:
    """Every document has exactly one chunk with seq 0."""
    first = models.Filter(must=[models.FieldCondition(key="seq", match=models.MatchValue(value=0))])
    return qdrant.count(collection, count_filter=first, exact=True).count


def current_target(qdrant: QdrantClient) -> str | None:
    for alias in qdrant.get_aliases().aliases:
        if alias.alias_name == config.ALIAS:
            return alias.collection_name
    return None


def point_alias(qdrant: QdrantClient, collection: str) -> None:
    """Atomically move readers to another collection."""
    operations = []
    if current_target(qdrant):
        operations.append(
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=config.ALIAS))
        )
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=collection, alias_name=config.ALIAS)
        )
    )
    qdrant.update_collection_aliases(change_aliases_operations=operations)


def search(qdrant, tenant, roles, dense, sparse, limit: int, mode: str = "hybrid") -> list[dict]:
    """mode is dense, sparse or hybrid. The ACL is applied inside every search branch."""
    scope = access_filter(tenant, roles)
    params = models.SearchParams(
        quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)
    )
    if mode == "dense":
        kwargs = {"query": dense, "using": "dense", "search_params": params}
    elif mode == "sparse":
        kwargs = {"query": sparse, "using": "sparse"}
    elif mode == "hybrid":
        kwargs = {
            "prefetch": [
                models.Prefetch(
                    query=dense, using="dense", filter=scope, params=params, limit=limit * 2
                ),
                models.Prefetch(query=sparse, using="sparse", filter=scope, limit=limit * 2),
            ],
            "query": models.FusionQuery(fusion=models.Fusion.RRF),
        }
    else:
        raise ValueError(f"unknown search mode: {mode}")
    result = qdrant.query_points(
        config.ALIAS, query_filter=scope, limit=limit, with_payload=True, **kwargs
    )
    return [{**p.payload, "score": p.score} for p in result.points]
