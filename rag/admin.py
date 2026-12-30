"""Operations: status, wait, create / switch / drop a collection, DLQ, cache purge."""
import argparse
import sys
import time

import psycopg
from confluent_kafka import Consumer, ConsumerGroupTopicPartitions, TopicPartition
from confluent_kafka.admin import AdminClient

from rag import config, semantic_cache, state, store
from rag.worker import group_id


def _consumer(group: str) -> Consumer:
    return Consumer({"bootstrap.servers": config.KAFKA_BOOTSTRAP, "group.id": group,
                     "enable.auto.commit": False})


def lag(collection: str) -> int:
    """Change events this collection's workers have not finished."""
    partitions = [TopicPartition(config.TOPIC, p) for p in range(config.PARTITIONS)]
    admin = AdminClient({"bootstrap.servers": config.KAFKA_BOOTSTRAP})
    request = ConsumerGroupTopicPartitions(group_id(collection), partitions)
    [future] = admin.list_consumer_group_offsets([request]).values()
    consumer, total = _consumer("admin-watermarks"), 0
    try:
        for partition in future.result().topic_partitions:
            low, high = consumer.get_watermark_offsets(partition, timeout=10)
            total += high - max(partition.offset, low)  # offset is negative if none committed
    finally:
        consumer.close()
    return total


def source_documents() -> int:
    with psycopg.connect(config.POSTGRES_DSN) as db:
        return db.execute("SELECT count(*) FROM documents").fetchone()[0]


def dead_letters() -> list:
    consumer, partition = _consumer("admin-dlq"), TopicPartition(config.DLQ, 0)
    try:
        low, high = consumer.get_watermark_offsets(partition, timeout=10)
        if high == low:
            return []
        consumer.assign([TopicPartition(config.DLQ, 0, low)])
        return consumer.consume(min(high - low, 1000), timeout=10)
    finally:
        consumer.close()


def status(qdrant) -> None:
    print(f"postgres: documents={source_documents()}  dead letters={len(dead_letters())}")
    target = store.current_target(qdrant)
    for name in sorted(c.name for c in qdrant.get_collections().collections):
        if name == config.CACHE_COLLECTION or name.startswith("bench"):
            continue
        print(f"{name}: documents={store.count_documents(qdrant, name)} "
              f"chunks={qdrant.count(name, exact=True).count} lag={lag(name)}"
              + (f"  <- alias {config.ALIAS}" if name == target else ""))


def wait(qdrant, collection: str, timeout: int) -> None:
    """Zero lag is not enough: the CDC snapshot may still be filling the topic."""
    started = time.monotonic()
    while True:
        expected = source_documents() - len({m.key() for m in dead_letters()})
        have, behind = store.count_documents(qdrant, collection), lag(collection)
        if behind == 0 and have >= expected:
            break
        if time.monotonic() - started > timeout:
            sys.exit(f"timeout: {have}/{expected} documents, lag={behind}")
        time.sleep(1)
    print(f"{collection} caught up: {have} documents after {time.monotonic() - started:.0f}s")


def switch(r, qdrant, collection: str) -> None:
    if not qdrant.collection_exists(collection):
        sys.exit(f"{collection} does not exist")
    old = store.current_target(qdrant)
    behind = lag(collection)
    counts = [store.count_documents(qdrant, name) for name in (old, collection)]
    if behind or counts[1] < counts[0]:
        sys.exit(f"not switching: lag={behind}, documents old={counts[0]} new={counts[1]}")
    store.point_alias(qdrant, collection)
    r.incr("epoch:global")  # answers cached from the old index must not survive
    print(f"alias {config.ALIAS}: {old} -> {collection}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "dlq", "purge-cache"):
        commands.add_parser(name)
    waiter = commands.add_parser("wait")
    waiter.add_argument("--timeout", type=int, default=1800)
    waiter.add_argument("--collection", default=config.DEFAULT_COLLECTION)
    for name in ("create", "switch", "drop"):
        commands.add_parser(name).add_argument("collection")
    args = parser.parse_args()
    qdrant = store.client()
    if args.command == "status":
        status(qdrant)
    elif args.command == "wait":
        wait(qdrant, args.collection, args.timeout)
    elif args.command == "create":
        store.create_collection(qdrant, args.collection)
        print(f"created {args.collection}")
    elif args.command == "switch":
        switch(state.connect(), qdrant, args.collection)
    elif args.command == "drop":
        if store.current_target(qdrant) == args.collection:
            sys.exit("that collection is live; switch the alias first")
        qdrant.delete_collection(args.collection)
        print(f"dropped {args.collection}")
    elif args.command == "purge-cache":
        semantic_cache.purge(qdrant)
    else:
        for message in dead_letters():
            print(message.key().decode(), dict(message.headers() or []))


if __name__ == "__main__":
    main()
