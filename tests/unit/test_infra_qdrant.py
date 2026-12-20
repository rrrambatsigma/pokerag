"""Infrastructure config and Qdrant migration helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pokerag.index.build import identity_hash
from pokerag.index.config import load_index_config
from pokerag.retrieval.config import load_retrieval_config


def load_migrate_module():
    path = ROOT / "scripts/migrate_qdrant.py"
    spec = importlib.util.spec_from_file_location("migrate_qdrant", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def make_collection(path: Path, points: int = 3, dimension: int = 4) -> QdrantClient:
    client = QdrantClient(path=str(path))
    client.create_collection(
        collection_name="chunks_heading",
        vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
    )
    client.upsert(
        collection_name="chunks_heading",
        points=[
            PointStruct(
                id=index,
                vector=[float(index + offset) for offset in range(dimension)],
                payload={"chunk_id": f"c{index}", "doc_id": f"d{index}"},
            )
            for index in range(points)
        ],
        wait=True,
    )
    return client


def test_docker_config_preserves_embedder_identity() -> None:
    serve = load_index_config(ROOT / "configs/index.serve.yaml")
    docker = load_index_config(ROOT / "configs/index.qdrant.yaml")
    assert identity_hash(serve) == identity_hash(docker)
    assert docker.qdrant.url == "http://127.0.0.1:6333"
    assert docker.embedder == serve.embedder


def test_docker_retrieval_config_matches_serve() -> None:
    serve = load_retrieval_config(ROOT / "configs/retrieval.serve.yaml")
    docker = load_retrieval_config(ROOT / "configs/retrieval.qdrant.yaml")
    assert docker.index == "configs/index.qdrant.yaml"
    assert (docker.top_dense, docker.top_bm25, docker.top_k, docker.rrf_k) == (
        serve.top_dense,
        serve.top_bm25,
        serve.top_k,
        serve.rrf_k,
    )
    assert docker.weights == serve.weights


def test_qdrant_url_env_override(monkeypatch) -> None:
    monkeypatch.setenv("POKERAG_QDRANT_URL", "http://qdrant:6333")
    cfg = load_index_config(ROOT / "configs/index.qdrant.yaml")
    assert cfg.qdrant.url == "http://qdrant:6333"
    assert cfg.qdrant.mode == "server"
    monkeypatch.delenv("POKERAG_QDRANT_URL")
    plain = load_index_config(ROOT / "configs/index.serve.yaml")
    assert identity_hash(cfg) == identity_hash(plain)


def test_migration_copy_and_compare(tmp_path: Path) -> None:
    module = load_migrate_module()
    source = make_collection(tmp_path / "source")
    target = QdrantClient(path=str(tmp_path / "target"))
    target.create_collection(
        collection_name="chunks_heading",
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    copied = module.copy_points(source, target, "chunks_heading")
    assert copied == 3

    stats = module.compare_collection(
        source, target, "chunks_heading", 3, ["c0", "c1", "c2"]
    )
    assert stats["points"] == 3
    assert stats["max_abs_diff"] <= 1e-6
    source.close()
    target.close()


def test_migration_detects_vector_drift(tmp_path: Path) -> None:
    module = load_migrate_module()
    source = make_collection(tmp_path / "source")
    target = make_collection(tmp_path / "target")
    target.upsert(
        collection_name="chunks_heading",
        points=[PointStruct(id=1, vector=[9.0, 9.0, 9.0, 9.0], payload={"chunk_id": "c1", "doc_id": "d1"})],
        wait=True,
    )

    with pytest.raises(SystemExit, match="selisih vektor"):
        module.compare_collection(source, target, "chunks_heading", 3, ["c0", "c1", "c2"])
    source.close()
    target.close()


def test_migration_detects_missing_ids(tmp_path: Path) -> None:
    module = load_migrate_module()
    source = make_collection(tmp_path / "source", points=3)
    target = make_collection(tmp_path / "target", points=2)

    with pytest.raises(SystemExit, match="id set"):
        module.compare_collection(source, target, "chunks_heading", 3, ["c0", "c1", "c2"])
    source.close()
    target.close()


def test_migration_detects_payload_drift(tmp_path: Path) -> None:
    module = load_migrate_module()
    source = make_collection(tmp_path / "source")
    target = make_collection(tmp_path / "target")
    target.set_payload(
        collection_name="chunks_heading",
        payload={"chunk_id": "wrong"},
        points=[0],
        wait=True,
    )

    with pytest.raises(SystemExit, match="payload"):
        module.compare_collection(source, target, "chunks_heading", 3, ["c0", "c1", "c2"])
    source.close()
    target.close()


def load_parity_module():
    path = ROOT / "scripts/check_qdrant_parity.py"
    spec = importlib.util.spec_from_file_location("check_qdrant_parity", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def ranked(pairs):
    return [{"chunk_id": chunk_id, "score": score} for chunk_id, score in pairs]


def test_parity_accepts_identical_ranking() -> None:
    module = load_parity_module()
    left = ranked([("c1", 0.9), ("c2", 0.8), ("c3", 0.7)])
    result = module.compare_lists(left, left, 1e-6)
    assert result["ok"] is True
    assert result["ties"] == 0


def test_parity_allows_tie_reorder_only() -> None:
    module = load_parity_module()
    left = ranked([("c1", 0.8), ("c2", 0.8), ("c3", 0.7)])
    right = ranked([("c2", 0.8), ("c1", 0.8), ("c3", 0.7)])
    result = module.compare_lists(left, right, 1e-6)
    assert result["ok"] is True
    assert result["ties"] == 1


def test_parity_rejects_substantive_reorder() -> None:
    module = load_parity_module()
    left = ranked([("c1", 0.9), ("c2", 0.8)])
    right = ranked([("c2", 0.8), ("c1", 0.9)])
    result = module.compare_lists(left, right, 1e-6)
    assert result["ok"] is False


def test_parity_rejects_score_drift() -> None:
    module = load_parity_module()
    left = ranked([("c1", 0.9)])
    right = ranked([("c1", 0.7)])
    result = module.compare_lists(left, right, 1e-6)
    assert result["ok"] is False


def test_compose_pins_qdrant_and_localhost_ports() -> None:
    import yaml

    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    services = compose["services"]
    image = services["qdrant"]["image"]
    assert image.startswith("qdrant/qdrant:v")
    assert "latest" not in image
    for name in ("qdrant", "backend", "frontend"):
        for mapping in services[name]["ports"]:
            assert mapping.startswith("127.0.0.1:")
    assert services["backend"]["gpus"] == "all"
    assert services["frontend"]["depends_on"]["backend"]["condition"] == "service_healthy"


def test_cpu_override_disables_gpu_and_selects_cpu() -> None:
    import yaml

    raw = (ROOT / "compose.cpu.yaml").read_text(encoding="utf-8")
    assert "gpus: !reset []" in raw
    override = yaml.safe_load(raw.replace("gpus: !reset []", "gpus: []"))
    backend = override["services"]["backend"]
    assert backend["gpus"] == []
    assert backend["environment"]["CUDA_VISIBLE_DEVICES"] == ""
    command = backend["command"]
    assert "--device" in command and "cpu" in command
    assert "--reranker-device" in command and "cpu" in command


def test_compose_uses_artifact_and_hf_mounts() -> None:
    import yaml

    compose = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
    volumes = compose["services"]["backend"]["volumes"]
    assert any(item.startswith("./artifacts:/app/artifacts") for item in volumes)
    assert any("HF_CACHE_DIR" in item for item in volumes)
    assert "user" in compose["services"]["backend"]


def test_env_override_ignored_for_embedded_config(monkeypatch) -> None:
    monkeypatch.setenv("POKERAG_QDRANT_URL", "http://qdrant:6333")
    cfg = load_index_config(ROOT / "configs/index.serve.yaml")
    assert cfg.qdrant.mode == "local"
    assert cfg.qdrant.url is None


def test_dense_search_mode_is_typed() -> None:
    from pokerag.retrieval.config import RetrievalConfig

    exact = RetrievalConfig.model_validate({"dense_search": {"exact": True}})
    ann = RetrievalConfig.model_validate({"dense_search": {"exact": False}})
    assert exact.dense_search.exact is True
    assert ann.dense_search.exact is False


def test_dense_retriever_forwards_exact_search() -> None:
    from qdrant_client.http.models import ScoredPoint

    from pokerag.retrieval.config import RetrievalConfig
    from pokerag.retrieval.dense import DenseRetriever

    class FakeEmbedder:
        def embed_query(self, query: str) -> list[float]:
            return [0.1, 0.2]

    class FakeClient:
        def __init__(self) -> None:
            self.calls: list[object] = []

        def query_points(self, **kwargs):
            self.calls.append(kwargs.get("search_params"))

            class Result:
                points = [
                    ScoredPoint(id=0, version=0, score=0.9, payload={"chunk_id": "c1"})
                ]

            return Result()

    cfg = RetrievalConfig.model_validate({"dense_search": {"exact": True}})
    client = FakeClient()
    retriever = DenseRetriever(
        cfg.index_config(), "heading", embedder=FakeEmbedder(), client=client
    )
    retriever.search_vector([0.1, 0.2], 5)
    assert client.calls[0].exact is True

    client_ann = FakeClient()
    retriever_ann = DenseRetriever(
        cfg.index_config(),
        "heading",
        embedder=FakeEmbedder(),
        client=client_ann,
        exact=False,
    )
    retriever_ann.search_vector([0.1, 0.2], 5)
    assert client_ann.calls[0].exact is False
