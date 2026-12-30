"""Ingestion worker: Kafka change event -> split, tokenize, chunk, embed -> vector DB.

Workers in one consumer group share the topic's partitions. Offsets are committed only
after the index write, so a crash means repeated work, never lost work. Repeats are
harmless because point ids are deterministic.
"""
import json
import logging
import signal
import time

from confluent_kafka import Consumer, KafkaException, Producer
from qdrant_client import models

from rag import config, state, store
from rag.chunking import chunk_document, embedding_text

log = logging.getLogger("worker")


class BadDocument(Exception):
    """The document itself is wrong. Retrying cannot help, so it goes to the DLQ."""


def group_id(collection: str) -> str:
    """One group per collection: a new collection replays the topic from the start."""
    return f"ingest-{collection}"


def parse(raw: bytes) -> dict:
    try:
        event = json.loads(raw)
        deleted = str(event.get("__deleted")).lower() == "true"
        change = {"doc_id": event["doc_id"], "lsn": int(event["__lsn"]), "deleted": deleted}
        if not deleted:
            change |= {k: event[k] for k in ("tenant", "title", "body", "allowed_roles")}
            if not change["body"] or not change["body"].strip():
                raise ValueError("empty body")
            if not change["allowed_roles"]:
                raise ValueError("no allowed_roles, nobody could read it")
        return change
    except (ValueError, KeyError, TypeError) as error:
        raise BadDocument(repr(error)) from error


class Worker:
    def __init__(self, consumer, producer, r, qdrant, collection: str):
        self.consumer, self.producer = consumer, producer
        self.r, self.qdrant, self.collection = r, qdrant, collection
        self.running = True

    def stop(self, *_) -> None:
        self.running = False

    def index(self, changes: list[dict]) -> None:
        """Embedding many chunks per call is the main throughput lever, hence batches."""
        from rag.models import count_tokens, embed_passages  # lazy: unit tests need no models

        latest = {change["doc_id"]: change for change in changes}  # later events win
        prepared = []
        for change in latest.values():
            if not change["deleted"]:
                chunks = chunk_document(
                    change["body"], config.CHUNK_TOKENS, config.CHUNK_OVERLAP, count_tokens)
                prepared += [(change, chunk) for chunk in chunks]
        if prepared:
            dense, sparse = embed_passages(
                [embedding_text(change["title"], chunk) for change, chunk in prepared])
            points = [
                models.PointStruct(
                    id=store.point_id(change["doc_id"], change["lsn"], chunk.seq),
                    vector={"dense": d, "sparse": s},
                    payload={
                        **{k: change[k] for k in
                           ("tenant", "allowed_roles", "doc_id", "lsn", "title")},
                        "seq": chunk.seq, "section": chunk.section, "text": chunk.text,
                    },
                )
                for (change, chunk), d, s in zip(prepared, dense, sparse, strict=True)
            ]
            for start in range(0, len(points), 256):
                self.qdrant.upsert(self.collection, points[start : start + 256], wait=True)
        # The new version is searchable; now remove the old one.
        for change in latest.values():
            store.delete_document(
                self.qdrant, self.collection, change["doc_id"],
                older_than=None if change["deleted"] else change["lsn"])
        if store.current_target(self.qdrant) != self.collection:
            return  # building a future index; "switch" will clear the caches
        for tenant in {doc_id.split("/", 1)[0] for doc_id in latest}:
            self.r.incr(f"epoch:{tenant}")

    def handle(self, messages: list) -> None:
        changes = []
        for message in messages:
            if message.value() is None:  # tombstone: only tells Kafka to compact the key
                continue
            try:
                changes.append(parse(message.value()))
            except BadDocument as error:
                self._dead_letter(message, error)
        for attempt in range(1, config.MAX_ATTEMPTS + 1):
            try:
                if changes:
                    self.index(changes)
                    log.info("indexed %d changes", len(changes))
                return
            except Exception:
                # Qdrant or Redis is unavailable. This is not the documents' fault, so
                # nothing goes to the DLQ: retry, then exit without committing.
                if attempt == config.MAX_ATTEMPTS:
                    raise
                log.warning("attempt %d failed, retrying", attempt, exc_info=True)
                time.sleep(2**attempt)

    def _dead_letter(self, message, error: Exception) -> None:
        log.warning("dead letter %s: %s", message.key(), error)
        self.producer.produce(config.DLQ, key=message.key(), value=message.value(),
                              headers={"error": str(error)[:500]})
        if self.producer.flush(30):
            raise RuntimeError("could not write to the dead letter topic")

    def run(self) -> None:
        self.consumer.subscribe([config.TOPIC])
        log.info("worker ready, writing to %s", self.collection)
        try:
            while self.running:
                messages = self.consumer.consume(config.BATCH_DOCS, timeout=1.0)
                for message in messages:
                    if message.error():
                        raise KafkaException(message.error())
                if messages:
                    self.handle(messages)
                    self.consumer.commit(asynchronous=False)
        finally:
            self.consumer.close()  # hands the partitions over at once
        log.info("worker stopped cleanly")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    consumer = Consumer({
        "bootstrap.servers": config.KAFKA_BOOTSTRAP,
        "group.id": group_id(config.DEFAULT_COLLECTION),
        "enable.auto.commit": False,
        "auto.offset.reset": "earliest",
        "partition.assignment.strategy": "cooperative-sticky",
        "session.timeout.ms": 15000,  # how long until a dead worker's partitions move
    })
    producer = Producer({"bootstrap.servers": config.KAFKA_BOOTSTRAP, "acks": "all"})
    worker = Worker(consumer, producer, state.connect(), store.client(), config.DEFAULT_COLLECTION)
    signal.signal(signal.SIGTERM, worker.stop)
    signal.signal(signal.SIGINT, worker.stop)
    worker.run()


if __name__ == "__main__":
    main()
