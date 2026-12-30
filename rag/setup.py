"""Create topics, collections and the CDC connector. Safe to run again."""
import json
import time
import urllib.error
import urllib.request

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

from rag import config, semantic_cache, store

CONNECTOR = "documents-cdc"


def create_topics() -> None:
    admin = AdminClient({"bootstrap.servers": config.KAFKA_BOOTSTRAP})
    topics = [
        # Compaction keeps the newest event per document forever, so a new index can be
        # built by reading the topic from the start, with no load on the database.
        NewTopic(config.TOPIC, config.PARTITIONS, config.KAFKA_REPLICATION,
                 config={"cleanup.policy": "compact"}),
        NewTopic(config.DLQ, 1, config.KAFKA_REPLICATION),
    ]
    for future in admin.create_topics(topics).values():
        try:
            future.result()
        except KafkaException as error:
            if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def connector_config() -> dict:
    # The ${env:...} placeholders are resolved inside Kafka Connect, so the password is
    # neither sent here nor returned by the Connect REST API.
    return {
        "connector.class": "io.debezium.connector.postgresql.PostgresConnector",
        "database.hostname": "${env:PG_HOST}",
        "database.user": "${env:PG_USER}",
        "database.password": "${env:PG_PASSWORD}",
        "database.dbname": "${env:PG_DATABASE}",
        "plugin.name": "pgoutput",
        "publication.autocreate.mode": "filtered",
        "topic.prefix": "rag",
        "table.include.list": "public.documents",
        "snapshot.mode": "initial",
        "key.converter": "org.apache.kafka.connect.json.JsonConverter",
        "key.converter.schemas.enable": "false",
        "value.converter": "org.apache.kafka.connect.json.JsonConverter",
        "value.converter.schemas.enable": "false",
        # Flatten the change envelope to the new row plus __op, __lsn and __deleted.
        "transforms": "unwrap",
        "transforms.unwrap.type": "io.debezium.transforms.ExtractNewRecordState",
        "transforms.unwrap.add.fields": "op,lsn",
        "transforms.unwrap.delete.tombstone.handling.mode": "rewrite-with-tombstone",
    }


def connect_request(path: str, method: str = "GET", body: dict | None = None) -> dict:
    request = urllib.request.Request(
        config.CONNECT_URL + path, method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def start_connector() -> None:
    connect_request(f"/connectors/{CONNECTOR}/config", "PUT", connector_config())
    for _ in range(60):
        try:
            tasks = connect_request(f"/connectors/{CONNECTOR}/status")["tasks"]
        except urllib.error.HTTPError:
            tasks = []
        if tasks and tasks[0]["state"] == "RUNNING":
            return
        if tasks and tasks[0]["state"] == "FAILED":
            raise SystemExit(f"CDC connector failed: {tasks[0].get('trace', '')[:2000]}")
        time.sleep(1)
    raise SystemExit("CDC connector did not start within 60s")


def main() -> None:
    qdrant = store.client()
    create_topics()
    store.create_collection(qdrant, config.DEFAULT_COLLECTION)
    if store.current_target(qdrant) is None:
        store.point_alias(qdrant, config.DEFAULT_COLLECTION)
    semantic_cache.create(qdrant)
    start_connector()
    print(f"ready: alias {config.ALIAS} -> {store.current_target(qdrant)}, CDC connector running")


if __name__ == "__main__":
    main()
