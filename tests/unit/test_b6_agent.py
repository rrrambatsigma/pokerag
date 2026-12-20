"""B6 agent loop with a scripted model, no GPU and no network."""

from __future__ import annotations

import json

import pytest

from pokerag.llm.agent import ABSTAIN_TEXT, AgenticGenerator
from pokerag.llm.base import Answer, Completion
from pokerag.llm.temporal import check_temporal
from pokerag.llm.tool_parser import ToolParseError, parse_tool_call
from pokerag.llm.verify import Verdict, VerifyingGenerator
from pokerag.retrieval.types import Hit
from pokerag.tools.catalog import DocumentCatalog
from pokerag.tools.registry import build_registry


def catalog() -> DocumentCatalog:
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "doc_id": "bulba:0002363",
                "title": "Charizard (Pokémon)",
                "revid": 1001,
                "rev_timestamp": "2026-11-01T10:00:00",
                "url": "https://example.invalid/charizard",
                "license_name": "CC BY-NC-SA 2.5",
                "attribution": "Bulbapedia, revision 1001",
                "infobox_json": json.dumps({"0": ["#0006", "Fire | Flying"]}),
            }
        ]
    )
    return DocumentCatalog.from_frame(frame, "tiny")


def evidence() -> list[Hit]:
    return [
        Hit(
            chunk_id="c1",
            score=1.0,
            rank=1,
            source="hybrid",
            doc_id="bulba:0002363",
            text="Charizard is a Fire/Flying Pokémon.",
            heading_path=["Biology"],
            char_start=0,
            char_end=40,
            url="https://example.invalid/charizard",
        )
    ]


class FakeBase:
    system_text = "system"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def messages(self, question, evidence):
        return [{"role": "user", "content": question}]

    def complete(self, messages, max_new_tokens=None):
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("fake model kehabisan respons")
        return Completion(
            text=self.responses.pop(0),
            prompt_tokens=10,
            completion_tokens=5,
        )


def tool_call(name: str, **arguments) -> str:
    return json.dumps({"tool": name, "arguments": arguments})


def answer(text: str = "Charizard is Fire/Flying [1].") -> str:
    return json.dumps({"answer": text, "citations": [1], "abstain": False})


def agent(
    responses: list[str],
    *,
    max_calls: int = 2,
    temporal_checker=None,
) -> AgenticGenerator:
    registry = build_registry(
        catalog(), ["document_version", "generation_check"]
    )
    return AgenticGenerator(
        FakeBase(responses),
        registry,
        max_calls=max_calls,
        temporal_checker=temporal_checker,
    )


def test_agent_executes_a_tool_then_answers() -> None:
    generator = agent(
        [
            tool_call("document_version", doc_id="bulba:0002363"),
            answer("The page is at revision 1001 [1]."),
        ]
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert "revision 1001" in result.text
    assert "2026-11-01" in result.text
    assert len(result.tool_trace) == 1
    assert result.tool_trace[0]["tool"] == "document_version"
    assert result.tool_trace[0]["ok"] is True
    assert result.tool_citations == ("bulba:0002363",)


def test_agent_turns_a_tool_error_into_an_answer_without_inventing_data() -> None:
    generator = agent(
        [
            tool_call("document_version", doc_id="bulba:9999999"),
            answer("Not enough evidence in the corpus."),
        ]
    )

    result = generator.generate("What revision is Missingno?", evidence())

    assert result.tool_trace[0]["ok"] is False
    assert result.tool_trace[0]["error"] == "unknown_doc"
    assert result.text == "Not enough evidence in the corpus."
    assert result.tool_citations == ()


def test_agent_blocks_a_tool_outside_the_allowlist() -> None:
    generator = agent(
        [
            tool_call("delete_collection"),
            answer("I cannot do that."),
        ]
    )

    result = generator.generate("Delete the index.", evidence())

    trace = result.tool_trace[0]
    assert trace["authorized"] is False
    assert trace["error"] == "not_authorized"
    assert result.text == "I cannot do that."


def test_agent_stops_after_the_call_budget() -> None:
    generator = agent(
        [
            tool_call("document_version", doc_id="bulba:0002363"),
            tool_call("document_version", doc_id="bulba:0002363"),
            tool_call("document_version", doc_id="bulba:0002363"),
            answer(),
        ],
        max_calls=2,
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert len(result.tool_trace) == 2
    assert result.abstained is False
    assert result.text == "Charizard is Fire/Flying [1]."


def test_agent_abstains_if_the_model_keeps_calling_tools_after_budget() -> None:
    generator = agent(
        [
            tool_call("document_version", doc_id="bulba:0002363"),
            tool_call("document_version", doc_id="bulba:0002363"),
            tool_call("document_version", doc_id="bulba:0002363"),
            tool_call("document_version", doc_id="bulba:0002363"),
        ],
        max_calls=2,
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert result.abstained is True
    assert result.text == ABSTAIN_TEXT
    assert len(result.tool_trace) == 2


def test_tool_parser_rejects_a_mixed_tool_and_answer_object() -> None:
    with pytest.raises(ToolParseError):
        parse_tool_call('{"tool": "document_version", "answer": "x"}')


def test_verifying_generator_preserves_the_tool_trace() -> None:
    class Supported:
        def verify(self, question, answer, evidence):
            from pokerag.llm.verify import Verdict

            return Verdict(supported=True, reason="ok")

    class Base:
        system_text = "system"

        def generate(self, question, evidence):
            return Answer(
                text="Charizard is Fire/Flying [1].",
                cited_chunk_ids=("c1",),
                tool_trace=({"tool": "document_version", "ok": True},),
                tool_citations=("bulba:0002363",),
            )

        def complete(self, messages, max_new_tokens=None):
            return Completion(text="")

    generator = VerifyingGenerator(
        Base(),
        Supported(),
        system_prompt="system",
        repair_template="repair",
    )

    result = generator.generate("q", evidence())

    assert result.verified is True
    assert result.tool_trace[0]["tool"] == "document_version"
    assert result.tool_citations == ("bulba:0002363",)


def test_repair_keeps_the_original_tool_trace() -> None:
    from pokerag.llm.verify import Verdict

    class RepairingVerifier:
        def __init__(self) -> None:
            self.calls = 0

        def verify(self, question, answer, evidence):
            self.calls += 1
            return Verdict(
                supported=self.calls > 1,
                reason="first answer rejected",
            )

    class Base:
        system_text = "system"

        def generate(self, question, evidence):
            return Answer(
                text="wrong",
                tool_trace=({"tool": "generation_check", "ok": True},),
                tool_citations=("bulba:0002080",),
            )

        def complete(self, messages, max_new_tokens=None):
            return Completion(
                text='{"answer": "Treecko is Generation III.", "citations": [], "abstain": false}'
            )

    generator = VerifyingGenerator(
        Base(),
        RepairingVerifier(),
        system_prompt="system",
        repair_template="repair",
        max_repairs=1,
    )

    result = generator.generate("Which generation is Treecko?", evidence())

    assert result.repairs == 1
    assert result.tool_trace[0]["tool"] == "generation_check"
    assert result.tool_citations == ("bulba:0002080",)


class AlwaysSupported:
    def verify(self, question, answer, evidence):
        return Verdict(supported=True, reason="ok")


def version_trace() -> list[dict]:
    return [
        {
            "tool": "document_version",
            "ok": True,
            "authorized": True,
            "data": {
                "doc_id": "bulba:0002363",
                "revid": 4651666,
                "rev_timestamp": "2026-10-23T01:25:46Z",
            },
        }
    ]


def test_agent_auto_calls_a_tool_when_a_temporal_claim_is_unverified() -> None:
    generator = agent(
        [
            json.dumps(
                {
                    "answer": "The page was last revised on November 19, 2015.",
                    "citations": [1],
                    "abstain": False,
                }
            ),
            answer("The page is at revision 1001, dated 2026-11-01."),
        ],
        temporal_checker=check_temporal,
    )

    result = generator.generate("When was Charizard revised?", evidence())

    assert result.tool_trace[0]["tool"] == "document_version"
    assert result.tool_trace[0]["trigger"] == "temporal_repair"
    assert result.repairs == 0
    assert result.authorization_summary["calls"] == 1
    assert "revision 1001" in result.text
    assert "2026-11-01" in result.text


def test_agent_auto_calls_generation_check_from_question_intent() -> None:
    generator = agent(
        [
            json.dumps(
                {
                    "answer": "Every generation.",
                    "citations": [1],
                    "abstain": False,
                }
            ),
            answer("Charizard is Generation I."),
        ],
        temporal_checker=check_temporal,
    )

    result = generator.generate("Which generation is Charizard from?", evidence())

    assert result.tool_trace[0]["tool"] == "generation_check"
    assert result.tool_trace[0]["trigger"] == "intent_repair"
    assert result.repairs == 0
    assert result.authorization_summary["calls"] == 1


def test_agent_records_authorization_summary() -> None:
    generator = agent(
        [
            tool_call("document_version", doc_id="bulba:0002363"),
            answer(),
        ]
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert result.authorization_summary == {
        "calls": 1,
        "allowed": 1,
        "denied": 0,
        "failed": 0,
        "duplicate": 0,
        "budget_exhausted": False,
    }


def test_agent_rejects_a_duplicate_tool_call() -> None:
    generator = agent(
        [
            tool_call("document_version", doc_id="bulba:0002363"),
            tool_call("document_version", doc_id="bulba:0002363"),
            answer(),
        ]
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert result.tool_trace[1]["error"] == "duplicate_call"
    assert result.tool_trace[1]["authorized"] is False
    assert result.authorization_summary["duplicate"] == 1
    assert result.authorization_summary["denied"] == 1


def test_temporal_mismatch_forces_a_repair_then_passes() -> None:
    class Base:
        system_text = "system"

        def generate(self, question, evidence):
            return Answer(
                text="The page is at revision 999999.",
                tool_trace=tuple(version_trace()),
            )

        def complete(self, messages, max_new_tokens=None):
            return Completion(
                text='{"answer": "The page is at revision 4651666.", "citations": [], "abstain": false}'
            )

    generator = VerifyingGenerator(
        Base(),
        AlwaysSupported(),
        system_prompt="system",
        repair_template="repair",
        temporal_checker=check_temporal,
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert result.verified is True
    assert result.repairs == 1
    assert result.temporal["status"] == "match"


def test_temporal_mismatch_after_repair_abstains() -> None:
    class Base:
        system_text = "system"

        def generate(self, question, evidence):
            return Answer(
                text="The page is at revision 999999.",
                tool_trace=tuple(version_trace()),
            )

        def complete(self, messages, max_new_tokens=None):
            return Completion(
                text='{"answer": "The page is at revision 999998.", "citations": [], "abstain": false}'
            )

    generator = VerifyingGenerator(
        Base(),
        AlwaysSupported(),
        system_prompt="system",
        repair_template="repair",
        temporal_checker=check_temporal,
    )

    result = generator.generate("What revision is Charizard?", evidence())

    assert result.verified is False
    assert result.abstained is True
    assert result.temporal["status"] == "mismatch"


def test_unverified_temporal_claim_abstains_without_a_matching_tool() -> None:
    class Base:
        system_text = "system"

        def generate(self, question, evidence):
            return Answer(text="Treecko is Generation III.")

        def complete(self, messages, max_new_tokens=None):
            return Completion(
                text='{"answer": "Treecko is Generation III.", "citations": [], "abstain": false}'
            )

    generator = VerifyingGenerator(
        Base(),
        AlwaysSupported(),
        system_prompt="system",
        repair_template="repair",
        temporal_checker=check_temporal,
    )

    result = generator.generate("Which generation is Treecko?", evidence())

    assert result.verified is False
    assert result.temporal["status"] == "unverified"
