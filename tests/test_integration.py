"""Needs: make up corpus wait"""
import json
import os
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.integration
URL = os.getenv("API_URL", "http://localhost:8000")


def ask(key, question):
    return httpx.post(f"{URL}/query", json={"question": question},
                      headers={"X-API-Key": key}, timeout=60)


def find(text, restricted):
    lines = Path("data/questions.jsonl").read_text().splitlines()
    return next(q for q in map(json.loads, lines)
                if text in q["question"] and ("admin" in q["roles"]) == restricted)


def test_answer_is_correct_cited_and_then_cached():
    q = find("backups", restricted=False)
    first = ask(q["api_key"], q["question"]).json()
    assert q["answer"] in first["answer"]
    assert first["citations"][0]["doc_id"] == q["doc_id"]
    second = ask(q["api_key"], q["question"]).json()
    assert second["cache"] in ("exact", "semantic") and second["answer"] == first["answer"]


def test_semantic_cache_hits_rewording_but_not_another_service():
    q = find("backups", restricted=False)
    ask(q["api_key"], q["question"])
    reworded = ask(q["api_key"], q["question"].replace("How long are", "For how long are")).json()
    assert reworded["cache"] == "semantic" and q["answer"] in reworded["answer"]
    name = q["question"].split()[-1]
    other = ask(q["api_key"], q["question"].replace(name, "other-service?")).json()
    assert other["cache"] != "semantic" and other["sources"] == []


def test_roles_are_enforced_even_when_the_answer_is_cached():
    q = find("backups", restricted=True)
    admin = ask(q["api_key"], q["question"]).json()
    assert q["answer"] in admin["answer"]
    staff = ask(f"lab-key-{q['tenant']}", q["question"]).json()
    assert staff["sources"] == [] and "could not find" in staff["answer"]


def test_other_tenant_never_sees_the_document():
    q = find("backups", restricted=False)
    other = "globex" if q["tenant"] != "globex" else "acme"
    sources = ask(f"lab-key-{other}-admin", q["question"]).json()["sources"]
    assert sources and all(s["doc_id"].startswith(f"{other}/") for s in sources)


def test_unrelated_question_is_not_answered():
    body = ask("lab-key-acme", "What is the best recipe for chocolate cake?").json()
    assert body["sources"] == [] and "could not find" in body["answer"]


def test_bad_key_is_rejected():
    assert ask("nobody", "What is this?").status_code == 401


def test_web_page_is_served():
    page = httpx.get(URL)
    assert page.status_code == 200 and "<title>RAG search</title>" in page.text
