"""Generate a repeatable multi-tenant corpus and a question set with known answers.

Every tenant has services with the SAME names but DIFFERENT facts. A tenant leak
therefore shows up as a wrong answer, not just as an extra search result. Every
fifth document is restricted to the admin role.
"""
import argparse
import json
import random
from pathlib import Path

import psycopg

from rag import config

TENANTS = ["acme", "globex", "initech", "umbrella"]
FIRST = ("amber basalt cedar cobalt coral crimson delta ember falcon frost garnet harbor indigo "
         "ivory jade lunar maple marble nimbus onyx opal orchid pearl quartz raven saffron sierra "
         "silver solar summit tidal topaz umber velvet violet walnut willow winter zephyr zinc"
         ).split()
SECOND = ("billing catalog checkout consent customs delivery discount document email escrow "
          "exchange export feature fraud identity import inventory invoice ledger login loyalty "
          "media notification order payment payroll pricing profile quota refund report returns "
          "review routing search session shipping subscription tax telemetry ticket token transfer "
          "upload vendor voucher wallet warehouse webhook workflow").split()
TEAMS = "Atlas Borealis Condor Dynamo Everest Fjord Granite Horizon Ion Juniper".split()
CAUSES = ["an expired TLS certificate", "a full disk on the primary node",
          "a connection pool that ran out", "a bad feature flag rollout",
          "a missing database index", "a DNS record with a stale address"]
MAX_PER_TENANT = len(FIRST) * len(SECOND)


def make_document(tenant: str, index: int) -> tuple[dict, list[dict]]:
    rng = random.Random(f"{tenant}-{index}")
    # A stride coprime to the name space spreads the names evenly.
    slot = index * 787 % MAX_PER_TENANT
    name = f"{FIRST[slot // len(SECOND)]}-{SECOND[slot % len(SECOND)]}"
    team, backup = rng.sample(TEAMS, 2)
    keep, rpo = rng.randint(7, 400), rng.randint(5, 240)
    timeout, retries = rng.randint(200, 9000), rng.randint(2, 9)
    code, cause = f"ERR-{rng.randint(10000, 99999)}", rng.choice(CAUSES)
    text = f"""# Overview
The {name} service is owned by team {team}. It runs in three availability zones behind an
internal load balancer. Changes go out through the standard deployment pipeline, and every
release needs one approval from the owning team.

# Data protection
Snapshots of the {name} database are kept for {keep} days and then removed automatically.
The recovery point objective is {rpo} minutes. Restores are rehearsed every quarter in an
isolated account, and the result is recorded in the audit log.

# Client settings
Callers should set a request timeout of {timeout} milliseconds and retry at most {retries} times
with exponential backoff and jitter. Do not retry requests that are not idempotent.

# Troubleshooting
Error {code} means the service rejected the request because of {cause}. Check the
dashboard first, then the most recent deployment. Roll back if the error rate stays above two
percent for ten minutes.

# Escalation
Page the primary on-call engineer of team {team}. If nobody responds within fifteen minutes,
page team {backup}, who act as the secondary contact for {name}.
"""
    restricted = index % 5 == 0
    doc_id = f"{tenant}/svc-{index:06d}"
    facts = [
        ("name", f"How long are database backups retained for {name}?", f"{keep} days"),
        ("name", f"What request timeout should clients of {name} use?", f"{timeout} milliseconds"),
        ("code", f"What causes {code}?", cause),
        ("paraphrase", f"Who do I contact if the first responder for {name} does not reply?",
         f"team {backup}"),
        ("paraphrase", f"How much data could we lose if {name} has a disaster?", f"{rpo} minutes"),
    ]
    questions = [
        {"tenant": tenant, "roles": ["admin", "staff"] if restricted else ["staff"],
         "api_key": f"lab-key-{tenant}" + ("-admin" if restricted else ""),
         "doc_id": doc_id, "kind": kind, "question": question, "answer": value}
        for kind, question, value in facts
    ]
    document = {"doc_id": doc_id, "tenant": tenant, "title": f"{name} service runbook",
                "body": text, "allowed_roles": ["admin"] if restricted else ["staff", "admin"]}
    return document, questions


UPSERT = """
INSERT INTO documents (doc_id, tenant, title, body, allowed_roles)
VALUES (%(doc_id)s, %(tenant)s, %(title)s, %(body)s, %(allowed_roles)s)
ON CONFLICT (doc_id) DO UPDATE
SET title = EXCLUDED.title, body = EXCLUDED.body, allowed_roles = EXCLUDED.allowed_roles
-- Unchanged rows are not written, so they create no change event and no embedding cost.
WHERE (documents.title, documents.body, documents.allowed_roles)
      IS DISTINCT FROM (EXCLUDED.title, EXCLUDED.body, EXCLUDED.allowed_roles)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=int, default=2000, help="total across all tenants")
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    per_tenant = args.docs // len(TENANTS)
    if not 1 <= per_tenant <= MAX_PER_TENANT:
        parser.error(f"--docs must be between {len(TENANTS)} and {MAX_PER_TENANT * len(TENANTS)}")
    out, pool = Path(args.out), []
    with psycopg.connect(config.POSTGRES_DSN) as db, db.cursor() as cursor:
        for tenant in TENANTS:
            made = [make_document(tenant, index) for index in range(per_tenant)]
            cursor.executemany(UPSERT, [document for document, _ in made])
            pool += [question for _, questions in made for question in questions]
    sample = random.Random(7).sample(pool, min(args.questions, len(pool)))
    (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in sample))
    print(f"{per_tenant * len(TENANTS)} documents in Postgres, {len(sample)} questions in {out}/")


if __name__ == "__main__":
    main()
