"""Measure recall and latency of quantized vector search at a size you choose.

Uses synthetic clustered vectors, so it tests the INDEX, not embedding quality.
"""
import argparse
import time

import numpy as np
from qdrant_client import models

from rag import store

NAME, DIM, K = "bench_vectors", 384, 10


def make_vectors(rng, centers, count: int) -> np.ndarray:
    picks = centers[rng.integers(0, len(centers), count)]
    vectors = picks + rng.normal(0, 0.7 / np.sqrt(DIM), (count, DIM))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=int, default=200_000)
    parser.add_argument("--queries", type=int, default=200)
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    centers = rng.normal(size=(1000, DIM))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    qdrant = store.client()
    qdrant.delete_collection(NAME)
    qdrant.create_collection(
        NAME,
        vectors_config=models.VectorParams(
            size=DIM, distance=models.Distance.COSINE, on_disk=True),
        quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8, quantile=0.99, always_ram=True)),
        shard_number=2,
    )
    try:
        started = time.perf_counter()
        qdrant.upload_collection(
            NAME,
            vectors=(row for start in range(0, args.vectors, 10_000)
                     for row in make_vectors(rng, centers, min(10_000, args.vectors - start))),
            ids=range(args.vectors), batch_size=500, parallel=1, wait=True,
        )
        print(f"uploaded {args.vectors:,} vectors in {time.perf_counter() - started:.0f}s")
        while True:
            info = qdrant.get_collection(NAME)
            if info.status == models.CollectionStatus.GREEN and info.indexed_vectors_count:
                break
            time.sleep(2)
        print(f"indexed after {time.perf_counter() - started:.0f}s "
              f"({info.indexed_vectors_count:,} in HNSW)\n")

        queries = make_vectors(rng, centers, args.queries).tolist()

        def run(params) -> tuple[list[set], list[float]]:
            for query in queries[:20]:
                qdrant.query_points(NAME, query=query, limit=K, search_params=params)
            found, times = [], []
            for query in queries:
                begin = time.perf_counter()
                points = qdrant.query_points(
                    NAME, query=query, limit=K, search_params=params).points
                times.append((time.perf_counter() - begin) * 1000)
                found.append({point.id for point in points})
            return found, times

        def quantized(rescore: bool, ef: int):
            return models.SearchParams(hnsw_ef=ef, quantization=models.QuantizationSearchParams(
                rescore=rescore, oversampling=2.0 if rescore else None))

        truth, exact_times = run(models.SearchParams(exact=True))
        print(f"| search | recall@{K} | p50 ms | p95 ms |\n|---|---|---|---|")
        print(f"| exact scan | 1.000 | {np.percentile(exact_times, 50):.1f} | "
              f"{np.percentile(exact_times, 95):.1f} |")
        for label, params in [
            ("HNSW int8, no rescore, ef=64", quantized(False, 64)),
            ("HNSW int8 + rescore, ef=64", quantized(True, 64)),
            ("HNSW int8 + rescore, ef=256", quantized(True, 256)),
        ]:
            found, times = run(params)
            recall = np.mean([len(a & b) / K for a, b in zip(found, truth, strict=True)])
            print(f"| {label} | {recall:.3f} | {np.percentile(times, 50):.1f} | "
                  f"{np.percentile(times, 95):.1f} |")
    finally:
        qdrant.delete_collection(NAME)


if __name__ == "__main__":
    main()
