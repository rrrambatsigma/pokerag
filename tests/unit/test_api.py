"""HTTP contract tests with a fake retriever and the stub generator."""

from __future__ import annotations

from dataclasses import replace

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
    )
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
    assert payload["qdrant"] == "embedded"
    assert payload["pinned"] is True
    assert payload["dense_search"] == "exact"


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


def test_pinned_variant_ignores_ui_retrieval_settings() -> None:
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
    assert retriever.calls[-1] == ("type of Cloyster", "hybrid", 20)
    message = response.json()["message"]
    assert message["role"] == "assistant"
    assert message["settings"]["topK"] == 3
    assert len(message["citations"]) == 1


def test_ladder_off_variant_abstains_without_retrieval() -> None:
    retriever = FakeRetriever([hit()])
    app = create_app(
        retrievers={"heading": retriever},
        doc_meta=META,
        variant_name="B1",
    )
    with TestClient(app) as http:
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


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.filters: list[object] = []

    def answer(self, variant: str, question: str, filters=None):
        self.calls.append((variant, question))
        self.filters.append(filters)
        return (
            Answer(
                text=f"answer from {variant}",
                cited_chunk_ids=("c1",),
                abstained=False,
                prompt_tokens=10,
                completion_tokens=5,
            ),
            [hit()],
        )


def test_chat_passes_the_selected_variant_to_the_engine() -> None:
    engine = FakeEngine()
    retriever = FakeRetriever([hit()])
    app = create_app(
        retrievers={"fixed": retriever, "heading": retriever},
        doc_meta=META,
        variant_engine=engine,
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "What type is Cloyster?",
                "settings": {
                    "variant": "B3",
                    "dense": True,
                    "bm25": True,
                    "strategy": "fixed",
                    "topK": 5,
                    "filter": {"types": ["water"]},
                },
            },
        )

    assert response.status_code == 200
    assert engine.calls == [("B3", "What type is Cloyster?")]
    assert engine.filters[0].types == ("water",)
    assert response.json()["message"]["variant"] == "B3"
    assert response.json()["message"]["text"] == "answer from B3"


def test_b2_ignores_metadata_filter_for_the_engine() -> None:
    engine = FakeEngine()
    retriever = FakeRetriever([hit()])
    app = create_app(
        retrievers={"fixed": retriever, "heading": retriever},
        doc_meta=META,
        variant_engine=engine,
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "What type is Cloyster?",
                "settings": {
                    "variant": "B2",
                    "dense": True,
                    "bm25": True,
                    "strategy": "fixed",
                    "topK": 5,
                    "filter": {"types": ["water"]},
                },
            },
        )

    assert response.status_code == 200
    assert engine.filters[0] is None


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


class LowReranker:
    name = "low"

    def __init__(self, score: float = 0.2) -> None:
        self.score = score
        self.calls = 0

    def rerank(self, query, hits, top_k):
        self.calls += 1
        return [
            replace(item, score=self.score, rank=index + 1)
            for index, item in enumerate(list(hits)[:top_k])
        ]


def test_pinned_variant_uses_canonical_sufficiency(monkeypatch) -> None:
    from pokerag.llm import execution as execution_module

    seen: list[str] = []
    real = execution_module.evidence_sufficiency

    def spy(hits, matcher, *, question):
        seen.append(question)
        return real(hits, matcher, question=question)

    monkeypatch.setattr(execution_module, "evidence_sufficiency", spy)

    retriever = FakeRetriever([hit()])
    reranker = LowReranker()
    app = create_app(
        retrievers={"heading": retriever},
        doc_meta=META,
        reranker=reranker,
        sufficiency=True,
        retrieval_retry=True,
        variant_name="B4",
        sufficiency_threshold=0.6,
    )
    with TestClient(app) as http:
        response = http.post(
            "/api/chat",
            json={
                "message": "What type is Cloyster?",
                "settings": {
                    "dense": True,
                    "bm25": True,
                    "strategy": "heading",
                    "topK": 3,
                },
            },
        )

    assert response.status_code == 200
    assert seen == ["What type is Cloyster?"]
    retrieval = response.json()["message"]["retrieval"]
    assert retrieval["retry_triggered"] is True
    assert retrieval["sufficiency"][0]["score"] == 0.2
    assert [call[2] for call in retriever.calls] == [20, 40]


def test_chunks_rejects_snapshot_and_index_mismatch() -> None:
    http, _ = client()
    with http:
        snapshot = http.get("/api/health").json()["snapshot"]
        bad_snapshot = http.get(
            "/api/chunks", params={"ids": "c1", "snapshot": "other-snapshot"}
        )
        bad_index = http.get(
            "/api/chunks", params={"ids": "c1", "index_version": "deadbeef"}
        )
        missing = http.get(
            "/api/chunks", params={"ids": "tidak-ada", "snapshot": snapshot}
        )
    assert bad_snapshot.status_code == 409
    assert bad_index.status_code == 409
    assert missing.status_code == 200
    assert missing.json()["missing"] == ["tidak-ada"]


def test_health_separates_configured_and_available_adapters() -> None:
    with client()[0] as http:
        payload = http.get("/api/health").json()

    assert "B5" in payload["adapter_paths"]
    assert set(payload["adapters_available"]) <= set(payload["adapter_paths"])
    assert payload["adapters_loaded"] == []
