import json

import anthropic
import httpx2
import pytest

from lab.corpus import make_document
from lab.sizing import size
from rag import generate, pipeline, setup, store, worker
from rag.chunking import Chunk, chunk_document
from rag.semantic_cache import identifiers


def test_chunks_follow_headings_and_overlap():
    text = "# A\n" + " ".join(f"w{i}" for i in range(25)) + "\n# B\nshort"
    chunks = chunk_document(text, max_tokens=10, overlap=2)
    assert [c.section for c in chunks] == ["A", "A", "A", "B"]
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    assert {w for c in chunks for w in c.text.split()} == {f"w{i}" for i in range(25)} | {"short"}


def test_long_sections_break_at_sentences_and_overlap():
    text = "# A\nOne two three four. Five six seven. Eight nine ten eleven twelve."
    assert [c.text for c in chunk_document(text, max_tokens=10, overlap=3)] == [
        "One two three four. Five six seven.",
        "Five six seven. Eight nine ten eleven twelve.",
    ]


def test_chunks_keep_code_and_nested_lists_intact():
    body = "Intro.\n\n- a\n  - nested\n\n```yaml\n# not a heading\nkey:\n  child: 1\n```"
    assert chunk_document(f"# T\n## Setup\n{body}") == [Chunk(0, "Setup", body)]


def test_chunking_edge_cases():
    assert chunk_document("") == []
    with pytest.raises(ValueError):
        chunk_document("text", max_tokens=5, overlap=5)


def test_point_ids_are_deterministic_per_change():
    assert store.point_id("t/a", 1, 0) == store.point_id("t/a", 1, 0)
    assert store.point_id("t/a", 1, 0) != store.point_id("t/a", 2, 0)


def test_cache_scope_separates_tenants_roles_and_epochs():
    base = pipeline.cache_scope("acme", ["staff", "admin"], "0:1")
    assert base == pipeline.cache_scope("acme", ["admin", "staff"], "0:1")
    assert base != pipeline.cache_scope("globex", ["staff", "admin"], "0:1")
    assert base != pipeline.cache_scope("acme", ["staff"], "0:1")
    assert base != pipeline.cache_scope("acme", ["staff", "admin"], "0:2")
    assert pipeline.exact_key(base, "What is  X?") == pipeline.exact_key(base, "what is x?")


def test_cache_scope_changes_with_the_pipeline(monkeypatch):
    before = pipeline.cache_scope("acme", ["staff"], "0:1")
    monkeypatch.setattr(pipeline.config, "FINGERPRINT", ["something else"])
    assert pipeline.cache_scope("acme", ["staff"], "0:1") != before


def test_identifier_guard():
    assert identifiers("Timeout of amber-billing?") == identifiers("amber-billing timeout")
    assert identifiers("Timeout of amber-billing?") != identifiers("Timeout of amber-catalog?")
    assert identifiers("What causes ERR-10001?") != identifiers("What causes ERR-10002?")
    assert identifiers("Who owns it?") == ""


def test_passage_must_mention_the_named_identifier():
    hit = {"title": "maple-catalog runbook", "section": "Clients", "text": "Timeout 5 ms."}
    assert pipeline.mentions_identifier("Timeout of maple-catalog?", hit)
    assert not pipeline.mentions_identifier("Timeout of maple-search?", hit)
    assert pipeline.mentions_identifier("What is the timeout?", hit)


def test_connector_config_holds_no_password():
    assert setup.connector_config()["database.password"] == "${env:PG_PASSWORD}"


def test_same_service_has_different_facts_per_tenant():
    a, b = make_document("acme", 3)[0], make_document("globex", 3)[0]
    assert a["title"] == b["title"] and a["body"] != b["body"]


def test_sizing():
    plan_ = size(10_000_000, 10, 1024, 2, 128, 500, 10)
    assert plan_["chunks"] == 100_000_000
    assert round(plan_["float32_gb"]) == 410 and round(plan_["int8_gb"]) == 102


class Message:
    def __init__(self, value):
        self._value = value if value is None or isinstance(value, bytes) else (
            json.dumps(value).encode())

    def value(self):
        return self._value

    def key(self):
        return b"key"


def event(**changes):
    return {"doc_id": "t/a", "tenant": "t", "title": "T", "body": "text",
            "allowed_roles": ["staff"], "__lsn": 5, "__deleted": "false", **changes}


@pytest.fixture
def ingest(monkeypatch):
    """A worker whose index step and dead letter topic only record what they are given."""
    w = worker.Worker(None, None, None, None, "c")
    w.indexed, w.dead = [], []
    monkeypatch.setattr(w, "index", w.indexed.extend)
    monkeypatch.setattr(w, "_dead_letter", lambda message, error: w.dead.append(message))
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    return w


def test_bad_documents_are_isolated(ingest):
    bad = [Message(b"not json"), Message(event(body=" ")), Message(event(allowed_roles=[]))]
    ingest.handle([Message(event()), *bad, Message(None)])
    assert [change["doc_id"] for change in ingest.indexed] == ["t/a"]
    assert ingest.dead == bad


def test_delete_event_needs_no_body(ingest):
    ingest.handle([Message(event(__deleted="true", body=None, title=None))])
    assert ingest.indexed == [{"doc_id": "t/a", "lsn": 5, "deleted": True}]


def test_outage_never_sends_good_documents_to_the_dlq(ingest, monkeypatch):
    def down(_):
        raise ConnectionError("vector DB is down")

    monkeypatch.setattr(ingest, "index", down)
    with pytest.raises(ConnectionError):  # exits without committing the offset
        ingest.handle([Message(event())])
    assert ingest.dead == []


CHUNKS = [
    {"doc_id": "t/a", "title": "A", "section": "S1", "text": "Kept for 30 days."},
    {"doc_id": "t/b", "title": "B", "section": "S2", "text": "Owned by Atlas."},
]


def fake_claude(stop_reason="end_turn", status=200):
    """Real SDK client, fake network: checks our request and our response parsing."""
    seen = {}

    def respond(request):
        seen.update(json.loads(request.content))
        if status != 200:
            return httpx2.Response(status, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": "no"}})
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [{"type": "text", "text": "Team Atlas.", "citations": [{
                "type": "char_location", "cited_text": "Owned by Atlas.", "document_index": 1,
                "document_title": "B | S2", "start_char_index": 0, "end_char_index": 15}]}]})

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(respond))
    return anthropic.Anthropic(api_key="test", http_client=http, max_retries=0), seen


def test_claude_request_and_citations():
    client, seen = fake_claude()
    result = generate.claude("Who owns it?", CHUNKS, client)
    assert result == {"answer": "Team Atlas.", "citations": [
        {"doc_id": "t/b", "section": "S2", "quote": "Owned by Atlas."}]}
    content = seen["messages"][0]["content"]
    assert [part["type"] for part in content] == ["document", "document", "text"]
    assert all(part["citations"]["enabled"] for part in content[:2])


@pytest.mark.parametrize("kwargs", [{"stop_reason": "refusal"}, {"status": 400}])
def test_claude_failures_are_reported(kwargs):
    with pytest.raises(generate.GenerationError):
        generate.claude("q", CHUNKS, fake_claude(**kwargs)[0])


def test_no_chunks_means_no_answer():
    assert generate.generate("q", []) == {"answer": generate.NOT_FOUND, "citations": []}
