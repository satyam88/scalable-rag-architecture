"""Compare retrieval strategies on the same questions, and check access control."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from rag import config, models, store

K = 5


def rank_of_answer(hits: list[dict], question: dict) -> int | None:
    """Right document AND a chunk that contains the answer. Right document alone is not enough."""
    for rank, hit in enumerate(hits[:K], 1):
        if hit["doc_id"] == question["doc_id"] and question["answer"] in hit["text"]:
            return rank
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="data/questions.jsonl")
    parser.add_argument("--min-recall", type=float, help="exit 1 if the full pipeline is below")
    args = parser.parse_args()
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines()]
    qdrant, ranks, leaks = store.client(), defaultdict(list), 0

    for q in questions:
        dense, sparse = models.embed_query(q["question"])
        results = {
            mode: store.search(
                qdrant, q["tenant"], q["roles"], dense, sparse, config.CANDIDATES, mode
            )
            for mode in ("dense", "sparse", "hybrid")
        }
        hits = results["hybrid"]
        scores = models.rerank(
            q["question"], [f"{h['title']} | {h['section']}\n{h['text']}" for h in hits]
        )
        order = sorted(range(len(hits)), key=lambda i: scores[i], reverse=True)
        results["hybrid+rerank"] = [hits[i] for i in order]
        for mode, found in results.items():
            leaks += sum(
                hit["tenant"] != q["tenant"] or not set(hit["allowed_roles"]) & set(q["roles"])
                for hit in found
            )
            ranks[mode].append((q["kind"], rank_of_answer(found, q)))

    kinds = sorted({q["kind"] for q in questions})
    print(f"{len(questions)} questions\n")
    print(f"| strategy | recall@1 | recall@{K} | MRR@{K} | "
          + " | ".join(f"{kind} recall@{K}" for kind in kinds) + " |")
    print("|---" * (4 + len(kinds)) + "|")
    recall = {}
    for mode, rows in ranks.items():
        found = [rank for _, rank in rows]
        recall[mode] = sum(rank is not None for rank in found) / len(found)
        cells = [sum(rank == 1 for rank in found) / len(found), recall[mode],
                 sum(1 / rank for rank in found if rank) / len(found)]
        for kind in kinds:
            subset = [rank for k, rank in rows if k == kind]
            cells.append(sum(rank is not None for rank in subset) / len(subset))
        print(f"| {mode} | " + " | ".join(f"{cell:.3f}" for cell in cells) + " |")
    print(f"\nresults outside the caller's access: {leaks}")
    if leaks:
        sys.exit("FAIL: access control is broken")
    if args.min_recall and recall["hybrid+rerank"] < args.min_recall:
        sys.exit(f"FAIL: recall@{K} is below {args.min_recall}")


if __name__ == "__main__":
    main()
