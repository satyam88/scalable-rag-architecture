"""Change rows in Postgres and time how long until search reflects each change."""
import time

import psycopg

from rag import config, models, store

DOC = "acme/drill-doc"
BODY = "# Drill\nThe zebra-lighthouse access phrase rotates every {} days."
QUESTION = "How often does the zebra-lighthouse access phrase rotate?"


def main() -> None:
    qdrant = store.client()
    dense, sparse = models.embed_query(QUESTION)

    def visible(role: str) -> str | None:
        hits = store.search(qdrant, "acme", [role], dense, sparse, 5)
        return next((hit["text"] for hit in hits if hit["doc_id"] == DOC), None)

    def step(label: str, sql: str, values: tuple, check) -> None:
        with psycopg.connect(config.POSTGRES_DSN) as db:
            db.execute(sql, values)
        started = time.perf_counter()
        while not check():
            if time.perf_counter() - started > 60:
                raise SystemExit(f"FAIL: {label} not visible after 60s")
            time.sleep(0.05)
        print(f"{label:<42} searchable after {time.perf_counter() - started:.2f}s")

    remove = ("DELETE FROM documents WHERE doc_id = %s", (DOC,))
    with psycopg.connect(config.POSTGRES_DSN) as db:
        db.execute(*remove)
    step("INSERT, staff can read it",
         "INSERT INTO documents VALUES (%s, 'acme', 'Drill', %s, '{staff,admin}')",
         (DOC, BODY.format(30)), lambda: "30 days" in (visible("staff") or ""))
    step("UPDATE body, old text is gone", "UPDATE documents SET body = %s WHERE doc_id = %s",
         (BODY.format(45), DOC), lambda: "45 days" in (visible("staff") or ""))
    step("UPDATE ACL, staff loses access, admin keeps",
         "UPDATE documents SET allowed_roles = '{admin}' WHERE doc_id = %s", (DOC,),
         lambda: visible("staff") is None and "45 days" in (visible("admin") or ""))
    step("DELETE, nobody finds it", *remove, lambda: visible("admin") is None)


if __name__ == "__main__":
    main()
