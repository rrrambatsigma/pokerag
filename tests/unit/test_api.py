"""HTTP contract tests with a fake retriever and the stub generator."""

from __future__ import annotations

from fastapi.testclient import TestClient

from pokerag.api.app import create_app
from pokerag.llm.base import Answer
from pokerag.retrieval.document_meta import DocMeta
from pokerag.retrieval.types import Hit

META = {
    "d1": DocMeta(
        doc_id="d1",
        title="Cloyster",
        dex=91,
        types=("water", "ice"),
        url="https://bulbapedia.bulbagarden.net/wiki/Cloyster",
    ),
    "d2": DocMeta(
        doc_id="d2",
        title="Charizard",
        dex=6,
        types=("fire", "flying"),
        url="https://bulbapedia.bulbagarden.net/wiki/Charizard",
    ),
}


def hit(rank: int = 1, chunk_id: str = "c1", doc_id: str = "d1") -> Hit:
    return Hit(
        chunk_id=chunk_id,
        score=0.87,
        rank=rank,
        source="hybrid",
        doc_id=doc_id,
        text="Cloyster is a  Water / Ice  Pokémon.",
        heading_path=["Biology"],
        char_start=100,
        char_end=160,
        url="https://bulbapedia.bulbagarden.net/wiki/Cloyster",
    )


class FakeRetriever:
    strategy = "heading"
    collection = "chunks_heading"
    index_version = "abc123"

    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, str, int]] = []
        self.filters: list[object] = []
        self.closed = False

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        filters=None,
    ) -> list[Hit]:
        self.calls.append((query, mode, top_k))
        self.filters.append(filters)
        return self.hits[:top_k]

    def close(self) -> None:
        self.closed = True


def client(hits: list[Hit] | None = None) -> tuple[TestClient, FakeRetriever]:
    retriever = FakeRetriever(hits if hits is not None else [hit()])
    app = create_app(
        retrievers={"heading": retriever},
        doc_meta=META,
    )
    return TestClient(app), retriever


def test_health_reports_index_and_generator() -> None:
    with client()[0] as http:
        response = http.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["snapshot"] == "pokerag-corpus-v2"
    assert payload["index_version"] == "abc123"
    assert payload["generator"] == "stub"
    assert "off" in payload["modes"]
    assert payload["tools"] == []
    assert payload["temporal"] is False
    assert payload["filter"] is True


def test_health_reports_b6_capabilities() -> None:
    app = create_app(
        retrievers={"heading": FakeRetriever([hit()])},
        doc_meta=META,
        variant_name="B6",
        tools=("document_version", "generation_check"),
        temporal=True,
        filter_enabled=True,
    )
    with TestClient(app) as http:
        payload = http.get("/api/health").json()

    assert payload["variant"] == "B6"
    assert payload["tools"] == ["document_version", "generation_check"]
    assert payload["temporal"] is True
    assert payload["filter"] is True


def test_b2_has_no_metadata_filter() -> None:
    retriever = FakeRetriever([hit()])
    app = create_app(
        retrievers={"heading": retriever},
        doc_meta=META,
        variant_name="B2",
        filter_enabled=False,
    )
    with TestClient(app) as http:
        health = http.get("/api/health").json()
        chat = http.post(
            "/api/chat",
            json={
                "message": "which fire type",
                "settings": {
                    "dense": True,
                    "bm25": False,
                    "strategy": "heading",
                    "topK": 3,
                    "filter": {"types": ["fire"]},
                },
            },
        )

    assert health["filter"] is False
    assert chat.status_code == 200
    assert retriever.filters[-1] is None


def test_b4_abstains_when_evidence_is_insufficient() -> None:
    retriever = FakeRetriever([hit()])
    app = create_app(
        retrievers={"heading": retriever},
        doc_meta=META,
        variant_name="B4",
        sufficiency=True,
        retrieval_retry=True,
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "Which ability does Charizard have?",
                "settings": {"dense": True, "bm25": True, "strategy": "heading", "topK": 3},
            },
        )

    message = response.json()["message"]
    assert message["text"] == "Not enough evidence in the corpus."
    assert message["citations"] == []
    assert message["retrieval"]["retry_triggered"] is True


def test_search_returns_citations_with_metadata() -> None:
    with client()[0] as http:
        response = http.get("/api/search", params={"q": "type of Cloyster", "k": 1})

    assert response.status_code == 200
    citation = response.json()["citations"][0]
    assert citation["title"] == "Cloyster"
    assert citation["dex"] == 91
    assert citation["types"] == ["water", "ice"]
    assert citation["headingPath"] == ["Biology"]
    assert citation["excerpt"] == "Cloyster is a Water / Ice Pokémon."
    assert citation["score"] == 0.87


def test_search_rejects_unknown_mode_and_strategy() -> None:
    with client()[0] as http:
        assert http.get("/api/search", params={"q": "x", "mode": "nope"}).status_code == 400
        assert http.get("/api/search", params={"q": "x", "strategy": "fixed"}).status_code == 400


def test_chat_maps_settings_to_retrieval_mode() -> None:
    http, retriever = client()
    with http:
        response = http.post(
            "/api/chat",
            json={
                "message": "type of Cloyster",
                "settings": {"dense": True, "bm25": False, "strategy": "heading", "topK": 3},
            },
        )

    assert response.status_code == 200
    assert retriever.calls[-1] == ("type of Cloyster", "dense", 3)
    message = response.json()["message"]
    assert message["role"] == "assistant"
    assert message["settings"]["topK"] == 3
    assert len(message["citations"]) == 1


def test_b0_chat_does_not_retrieve_or_attach_citations() -> None:
    retriever = FakeRetriever([hit()])
    app = create_app(
        retrievers={"heading": retriever},
        doc_meta=META,
        variant_name="B0",
        retrieval_enabled=False,
        filter_enabled=False,
        generator=SilentGenerator(),
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "What type is Charizard?",
                "settings": {"dense": True, "bm25": True, "strategy": "heading", "topK": 5},
            },
        )

    message = response.json()["message"]
    assert retriever.calls == []
    assert message["citations"] == []


def test_chat_off_abstains_without_retrieval() -> None:
    http, retriever = client()
    with http:
        response = http.post(
            "/api/chat",
            json={
                "message": "type of Garchomp",
                "settings": {"dense": False, "bm25": False, "strategy": "heading", "topK": 5},
            },
        )

    assert response.status_code == 200
    assert retriever.calls == []
    message = response.json()["message"]
    assert message["citations"] == []
    assert "Not enough evidence" in message["text"]


def test_chat_abstains_when_retrieval_is_empty() -> None:
    with client(hits=[])[0] as http:
        response = http.post("/api/chat", json={"message": "unknown"})

    assert response.status_code == 200
    assert response.json()["message"]["citations"] == []


def test_chat_validates_top_k() -> None:
    with client()[0] as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "x",
                "settings": {"dense": True, "bm25": True, "strategy": "heading", "topK": 0},
            },
        )

    assert response.status_code == 422


class SilentGenerator:
    name = "silent"

    def generate(self, question, evidence):
        return Answer(text="Catch rate 60.", cited_chunk_ids=(), abstained=False)


def test_chat_falls_back_to_top_source_when_model_omits_citations() -> None:
    app = create_app(
        retrievers={"heading": FakeRetriever([hit()])},
        doc_meta=META,
        generator=SilentGenerator(),
    )
    with TestClient(app) as http:
        response = http.post("/api/chat", json={"message": "catch rate?"})

    message = response.json()["message"]
    assert message["citations"][0]["chunkId"] == "c1"


class TooledGenerator:
    name = "tooled"

    def generate(self, question, evidence):
        return Answer(
            text="The page is at revision 1001.",
            cited_chunk_ids=(evidence[0].chunk_id,) if evidence else (),
            abstained=False,
            tool_trace=(
                {
                    "tool": "document_version",
                    "arguments": {"doc_id": "d1"},
                    "authorized": True,
                    "ok": True,
                    "elapsed_ms": 1.0,
                    "data": {"revid": 1001},
                },
            ),
            tool_citations=("d1",),
            authorization_summary={"calls": 1, "allowed": 1, "denied": 0},
            temporal={"status": "match", "claims": []},
            verification={"supported": True, "tool_consistent": True},
        )


def test_chat_returns_tool_trace() -> None:
    app = create_app(
        retrievers={"heading": FakeRetriever([hit()])},
        doc_meta=META,
        generator=TooledGenerator(),
    )
    with TestClient(app) as http:
        response = http.post("/api/chat", json={"message": "revision?"})

    message = response.json()["message"]
    assert message["toolCalls"][0]["tool"] == "document_version"
    assert message["toolCalls"][0]["data"]["revid"] == 1001
    assert message["authorization"]["allowed"] == 1
    assert message["temporal"]["status"] == "match"
    assert message["verification"]["supported"] is True


def test_search_passes_metadata_filter() -> None:
    http, retriever = client()
    with http:
        response = http.get(
            "/api/search",
            params=[
                ("q", "which Charizard"),
                ("types", "fire"),
                ("generation", "1"),
            ],
        )

    assert response.status_code == 200
    filters = retriever.filters[-1]
    assert filters is not None
    assert filters.types == ("fire",)
    assert filters.generations == (1,)
    assert response.json()["filters"] == {"types": ["fire"], "generations": [1]}


def test_search_rejects_unknown_metadata_type() -> None:
    with client()[0] as http:
        response = http.get(
            "/api/search", params={"q": "x", "types": "not-a-pokemon-type"}
        )

    assert response.status_code == 400


def test_chat_passes_metadata_filter_from_settings() -> None:
    http, retriever = client()
    with http:
        response = http.post(
            "/api/chat",
            json={
                "message": "which fire type",
                "settings": {
                    "dense": True,
                    "bm25": True,
                    "strategy": "heading",
                    "topK": 3,
                    "filter": {"types": ["fire"], "generation": 1},
                },
            },
        )

    assert response.status_code == 200
    filters = retriever.filters[-1]
    assert filters is not None
    assert filters.types == ("fire",)
    assert filters.generations == (1,)
