"""Generator-only adapter policy, without loading a model."""

from __future__ import annotations

from contextlib import contextmanager

from pokerag.llm.base import Answer, Completion
from pokerag.llm.qwen import AdapterGate
from pokerag.llm.verify import QwenVerifier


class FakeAdapterModel:
    def __init__(self) -> None:
        self.active = True
        self.entered = 0

    @contextmanager
    def disable_adapter(self):
        self.entered += 1
        previous = self.active
        self.active = False
        try:
            yield
        finally:
            self.active = previous


def test_adapter_gate_disables_and_restores() -> None:
    model = FakeAdapterModel()
    gate = AdapterGate(model, enabled=True)

    with gate.use(True):
        assert model.active is True
    with gate.use(False):
        assert model.active is False
    assert model.active is True
    assert model.entered == 1


def test_adapter_gate_restores_after_exception() -> None:
    model = FakeAdapterModel()
    gate = AdapterGate(model, enabled=True)
    try:
        with gate.use(False):
            assert model.active is False
            raise RuntimeError("verifier failed")
    except RuntimeError:
        pass
    assert model.active is True


def test_adapter_gate_is_noop_without_adapter() -> None:
    model = FakeAdapterModel()
    gate = AdapterGate(model, enabled=False)

    with gate.use(False):
        assert model.active is True
    assert model.entered == 0


class FakeVerifierModel:
    def __init__(self) -> None:
        self.calls: list[bool] = []

    def complete(self, messages, *, max_new_tokens=None, use_adapter=True):
        self.calls.append(use_adapter)
        return Completion(
            text='{"supported": true, "reason": "ok"}',
            prompt_tokens=10,
            completion_tokens=5,
        )


def test_verifier_always_uses_base_adapter_state() -> None:
    model = FakeVerifierModel()
    verifier = QwenVerifier(model, "system", "{evidence}\n{question}\n{answer}")

    verdict = verifier.verify("q", Answer(text="a", cited_chunk_ids=(), abstained=False), [])

    assert verdict.supported is True
    assert model.calls == [False]


class FakeRepairBase:
    system_text = "system"

    def __init__(self) -> None:
        self.adapter_calls: list[bool] = []

    def generate(self, question, evidence):
        return Answer(text="wrong", cited_chunk_ids=(), abstained=False)

    def complete(self, messages, *, max_new_tokens=None, use_adapter=True):
        self.adapter_calls.append(use_adapter)
        return Completion(text='{"answer": "fixed", "citations": [1], "abstain": false}', prompt_tokens=1, completion_tokens=1)


class FakeVerifier:
    def __init__(self, verdicts):
        self.verdicts = iter(verdicts)

    def verify(self, question, answer, evidence):
        from pokerag.llm.verify import Verdict

        return Verdict(next(self.verdicts), "fake")


def test_repair_generation_uses_adapter_by_default() -> None:
    from pokerag.llm.verify import VerifyingGenerator

    base = FakeRepairBase()
    generator = VerifyingGenerator(
        base,
        FakeVerifier([False, True]),
        system_prompt="system",
        repair_template="{evidence}|{question}|{answer}|{reason}",
        max_repairs=1,
    )
    generator.generate("q", [])
    assert base.adapter_calls == [True]
