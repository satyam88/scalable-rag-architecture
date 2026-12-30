"""Back-of-envelope capacity plan. Change the inputs to match your own measurements."""
import argparse
import math


def size(docs, chunks_per_doc, dim, replicas, node_ram_gb, chunks_per_s, workers, text_bytes=1500):
    chunks = docs * chunks_per_doc
    float_gb = chunks * dim * 4 / 1e9
    int8_gb = chunks * dim / 1e9
    graph_gb = chunks * 16 * 2 * 4 / 1e9  # HNSW m=16: about 32 four-byte links per vector
    ram_gb = (int8_gb + graph_gb) * 1.3  # headroom for the sparse index, filters and merges
    disk_gb = (float_gb + int8_gb + graph_gb + chunks * text_bytes / 1e9) * 1.5
    return {
        "chunks": chunks,
        "float32_gb": float_gb,
        "int8_gb": int8_gb,
        "graph_gb": graph_gb,
        "cluster_ram_gb": ram_gb * replicas,
        "cluster_disk_gb": disk_gb * replicas,
        "nodes": max(replicas, math.ceil(ram_gb * replicas / (node_ram_gb * 0.7))),
        "backfill_hours": chunks / (chunks_per_s * workers) / 3600,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=10_000_000)
    parser.add_argument("--chunks-per-doc", type=int, default=10)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--node-ram-gb", type=int, default=128)
    parser.add_argument("--chunks-per-s", type=float, default=500, help="per embedding worker")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    for key, value in size(**vars(args)).items():
        print(f"{key:>16}: {value:,.1f}" if isinstance(value, float) else f"{key:>16}: {value:,}")


if __name__ == "__main__":
    main()
