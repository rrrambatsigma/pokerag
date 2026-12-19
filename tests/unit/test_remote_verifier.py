"""Remote verifier integration tests. No API calls or real credentials."""
import io
import json
import urllib.error

import pytest

from pokerag.llm.config import RemoteVerifierRef, load_ladder
from pokerag.llm.remote_verifier import ConsoleVerifierCompletion
from pokerag.llm.trace_recorder import TraceRecorder, trace_scope
from pokerag.llm.verify import QwenVerifier
from pokerag.llm.base import Answer


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setenv("POKERAG_ALLOW_EXTERNAL_VERIFIER", "1")
    monkeypatch.setenv("POKERAG_ALLOW_PAID_VERIFIER", "1")
    monkeypatch.setenv("OPENCODE_API_KEY", "synthetic-key")
    return ConsoleVerifierCompletion(RemoteVerifierRef(), tmp_path)


def test_requires_explicit_opt_in(tmp_path, monkeypatch):
    monkeypatch.delenv("POKERAG_ALLOW_EXTERNAL_VERIFIER", raising=False)
    with pytest.raises(PermissionError):
        ConsoleVerifierCompletion(RemoteVerifierRef(), tmp_path)


def test_remote_verification_traces_and_prompt_parity(remote, monkeypatch):
    requests = []
    def fake_open(req, timeout):
        requests.append((req, timeout))
        return io.BytesIO(json.dumps({
            "model": "deepseek-v4.1-flash",
            "id": "fake-request",
            "choices": [{"message": {"content": '{"supported": true, "reason": "grounded"}'},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.00002,
                      "opencode": {"billing_source": "balance", "list_cost": 0.00002}},
        }).encode())
    monkeypatch.setattr(remote._opener, "open", fake_open)
    rec = TraceRecorder(variant="B4", canonical=False, effective_config={})
    verifier = QwenVerifier(remote, "system", "{question}|{evidence}|{answer}", max_new_tokens=2048)
    with trace_scope(rec):
        for _ in range(2):
            verdict = verifier.verify("q", Answer("a"), [])
            assert verdict.supported is True
            assert verdict.prompt_tokens == 100
            assert verdict.completion_tokens == 10
            assert verdict.call_id
    calls = rec.trace.generation_calls
    assert len(calls) == 2
    assert calls[0].kind == "verification"
    assert calls[0].model_id == "deepseek-v4.1-flash"
    assert calls[0].revision is None
    assert calls[0].provider_metadata["usage"]["cost"] == 0.00002
    assert calls[0].parsed["supported"] is True
    assert calls[0].adapter_active is False
    assert calls[0].messages == json.loads(requests[0][0].data)["messages"]
    assert requests[0][0].get_header("X-opencode-session") == requests[1][0].get_header("X-opencode-session")
    assert json.loads(requests[0][0].data)["max_tokens"] == 2048
    assert "synthetic-key" not in rec.trace.model_dump_json()


def test_http_failure_not_semantic_verdict(remote, monkeypatch):
    def fake_open(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "limit", None, None)
    monkeypatch.setattr(remote._opener, "open", fake_open)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        remote.complete([{"role": "user", "content": "test"}])


def test_baseline_unchanged_and_remote_ladder_matches():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    local = load_ladder(root/"configs/ladder.yaml")
    remote = load_ladder(root/"configs/ladder.ref02-deepseek.yaml")
    assert local.verifier.remote is None
    assert remote.verifier.remote.model_id == "deepseek-v4.1-flash"
    assert local.model_dump(exclude={"verifier":{"remote"}}) == remote.model_dump(exclude={"verifier":{"remote"}})
