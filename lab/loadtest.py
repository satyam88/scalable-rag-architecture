"""Closed-loop load test of the HTTP API, standard library only."""
import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--repeat-share", type=float, default=0.0,
                        help="share of requests that repeat an earlier question (cache hits)")
    args = parser.parse_args()
    lines = Path("data/questions.jsonl").read_text().splitlines()
    questions = [json.loads(line) for line in lines]
    distinct = max(1, round(args.requests * (1 - args.repeat_share)))
    run = time.time_ns()  # a unique suffix keeps earlier runs from pre-filling the cache

    def call(number: int) -> tuple[int, bool, float]:
        slot = number % distinct
        q = questions[slot % len(questions)]
        request = urllib.request.Request(
            f"{args.url}/query",
            json.dumps({"question": f"{q['question']} (ref {run}-{slot})"}).encode(),
            {"Content-Type": "application/json", "X-API-Key": q["api_key"]},
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return 200, json.load(response)["cache"] != "miss", time.perf_counter() - started
        except urllib.error.HTTPError as error:
            return error.code, False, time.perf_counter() - started

    started = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(call, range(args.requests)))
    wall = time.perf_counter() - started
    good = [seconds * 1000 for code, _, seconds in results if code == 200]
    print(f"status codes: {dict(Counter(code for code, _, _ in results))}")
    print(f"cache hits: {sum(hit for _, hit, _ in results)}/{len(results)}")
    print(f"successful requests/s: {len(good) / wall:.1f}")
    if len(good) > 1:
        cuts = statistics.quantiles(good, n=100, method="inclusive")
        print(f"latency ms: p50={cuts[49]:.0f} p95={cuts[94]:.0f} p99={cuts[98]:.0f}")


if __name__ == "__main__":
    main()
