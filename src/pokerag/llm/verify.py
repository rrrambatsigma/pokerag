"""Claim verification and bounded repair for B4.

The verifier asks the same model a different question: is the answer supported
by the evidence? When it says no, the generator gets one chance to re-read the
evidence with the verifier's reason in view. If it still fails, the system
abstains instead of shipping an unsupported answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pokerag.llm.base import Answer, Completion
from pokerag.llm.prompts import render_evidence
from pokerag.llm.qwen import QwenGenerator, parse_answer
from pokerag.llm.temporal import (
    TemporalCheck,
    VerificationReport,
    check_temporal,
    tool_consistency,
)
from pokerag.llm.tool_parser import render_tool_trace
from pokerag.retrieval.types import Hit
from pokerag.llm.trace_recorder import call_scope, current_recorder
from pokerag.llm.trace import VerificationAttemptTrace



@dataclass(frozen=True)
class Verdict:
    supported: bool
    reason: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: str | None = None
    parse_mode: str | None = None
    call_id: str | None = None
    category: str | None = None


class Verifier(Protocol):
    def verify(
        self, question: str, answer: Answer, evidence: Sequence[Hit]
    ) -> Verdict: ...


def parse_verdict(text: str, *, require_category: bool = False) -> Verdict:
    """Accept one complete JSON object, never truthiness or keyword guesses."""
    def invalid() -> Verdict:
        return Verdict(False, "invalid verifier output", parse_mode="fallback",
                       category="malformed")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate verdict field")
            result[key] = value
        return result

    # Preserve compatibility with a single complete object wrapped in prose.
    if text.count("{") != 1 or text.count("}") != 1:
        return invalid()
    try:
        payload = json.loads(text[text.index("{"):text.rindex("}") + 1],
                             object_pairs_hook=unique_pairs)
    except (ValueError, TypeError):
        return invalid()
    if not isinstance(payload, dict):
        return invalid()
    supported = payload.get("supported")
    reason = payload.get("reason")
    category = payload.get("category")
    if type(supported) is not bool or not isinstance(reason, str) or not reason.strip():
        return invalid()
    if require_category or "category" in payload:
        if not isinstance(category, str) or category not in (
            "entailed", "contradicted", "insufficient", "abstention"
        ):
            return invalid()
        if supported != (category in ("entailed", "abstention")):
            return invalid()
    return Verdict(supported, reason.strip(), parse_mode="json", category=category)


class VerificationCompletion(Protocol):
    def complete(
        self, messages: Sequence[dict[str, str]], *,
        max_new_tokens: int | None = None, use_adapter: bool = False
    ) -> Completion: ...


class QwenVerifier:
    """Shared claim verification prompts and strict parser, with injectable completion."""
    def __init__(
        self,
        model: VerificationCompletion,
        system_prompt: str,
        user_template: str,
        *,
        max_new_tokens: int = 256,
    ) -> None:
        self._model = model
        self._system = system_prompt
        self._user = user_template
        self._max_new_tokens = max_new_tokens

    def verify(
        self, question: str, answer: Answer, evidence: Sequence[Hit]
    ) -> Verdict:
        user = (
            self._user.replace("{evidence}", render_evidence(evidence))
            .replace("{question}", question)
            .replace("{answer}", answer.text)
            .replace("{abstained}", str(answer.abstained).lower())
        )
        tool_block = render_tool_trace(answer.tool_trace)
        if tool_block:
            user = user.rstrip() + "\n\n" + tool_block
        with call_scope("verification"):
            completion = self._model.complete(
                [
                    {"role": "system", "content": self._system},
                    {"role": "user", "content": user},
                ],
                max_new_tokens=self._max_new_tokens,
                use_adapter=False,
            )
        verdict = parse_verdict(completion.text, require_category="{abstained}" in self._user)
        if verdict.category == "abstention" and not answer.abstained:
            verdict = Verdict(False, "abstention label on non-abstained answer", parse_mode="fallback", category="malformed")
        recorder = current_recorder()
        if recorder is not None:
            recorder.parse(
                completion.call_id,
                verdict.parse_mode,
                {"supported": verdict.supported, "reason": verdict.reason, "category": verdict.category},
            )
        return Verdict(
            supported=verdict.supported,
            reason=verdict.reason,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            raw=completion.text,
            parse_mode=verdict.parse_mode,
            call_id=completion.call_id,
            category=verdict.category,
        )


class VerifyingGenerator:
    name = "qwen-b4"

    def __init__(
        self,
        base: QwenGenerator,
        verifier: Verifier,
        *,
        system_prompt: str,
        repair_template: str,
        max_repairs: int = 1,
        temporal_checker: Callable[[str, Sequence[dict]], TemporalCheck] | None = None,
    ) -> None:
        self._base = base
        self._verifier = verifier
        self._system = system_prompt
        self._repair = repair_template
        self._max_repairs = max_repairs
        self._temporal_checker = temporal_checker

    def verify(self, question: str, answer: Answer, evidence: Sequence[Hit]) -> Verdict:
        return self._verifier.verify(question, answer, evidence)

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer:
        answer = self._base.generate(question, evidence)
        tool_trace = answer.tool_trace
        tool_citations = answer.tool_citations
        authorization_summary = answer.authorization_summary
        prompt_tokens = answer.prompt_tokens or 0
        completion_tokens = answer.completion_tokens or 0
        repairs = 0

        def assess(candidate: Answer):
            nonlocal prompt_tokens, completion_tokens
            verdict = self._verifier.verify(question, candidate, evidence)
            prompt_tokens += verdict.prompt_tokens or 0
            completion_tokens += verdict.completion_tokens or 0
            temporal = (
                self._temporal_checker(candidate.text, candidate.tool_trace)
                if self._temporal_checker is not None
                else TemporalCheck(
                    "not_applicable", reason="temporal checking tidak aktif"
                )
            )
            consistent, tool_reason = tool_consistency(
                candidate.tool_trace, abstained=candidate.abstained
            )
            reasons: list[str] = []
            if verdict.reason:
                reasons.append(verdict.reason)
            if temporal.status not in ("not_applicable", "match"):
                reasons.append(f"temporal {temporal.status}: {temporal.reason}")
            if not consistent:
                reasons.append(tool_reason)
            supported = (
                verdict.supported
                and temporal.status in ("match", "not_applicable")
                and consistent
            )
            report = VerificationReport(
                supported=supported,
                temporal=temporal,
                tool_consistent=consistent,
                llm_supported=verdict.supported,
                reason="; ".join(reasons),
            )
            recorder = current_recorder()
            if recorder is not None:
                recorder.verification(
                    VerificationAttemptTrace(
                        attempt_id=f"ver-{repairs + 1}",
                        parent_id=None,
                        attempt=repairs + 1,
                        model_call_id=verdict.call_id,
                        candidate_answer=candidate.text,
                        candidate_call_id=getattr(candidate, "call_id", None),
                        raw_verdict=None,
                        parse_mode=verdict.parse_mode,
                        verdict={
                            "supported": verdict.supported,
                            "reason": verdict.reason,
                            "category": verdict.category,
                        },
                        temporal=temporal.as_dict(),
                        tool_consistent=consistent,
                        decision="accepted" if supported else "rejected",
                        repair_index=repairs,
                    )
                )
            return report

        report = assess(answer)
        while not report.supported and repairs < self._max_repairs:
            user = (
                self._repair.replace("{evidence}", render_evidence(evidence))
                .replace("{question}", question)
                .replace("{answer}", answer.text)
                .replace("{reason}", report.reason)
            )
            tool_block = render_tool_trace(answer.tool_trace)
            if tool_block:
                user = user.rstrip() + "\n\n" + tool_block
            with call_scope("repair"):
                completion: Completion = self._base.complete(
                    [
                        {"role": "system", "content": self._system},
                        {"role": "user", "content": user},
                    ]
                )
            prompt_tokens += completion.prompt_tokens or 0
            completion_tokens += completion.completion_tokens or 0
            repaired = parse_answer(completion.text, evidence)
            recorder = current_recorder()
            if recorder is not None:
                recorder.parse(
                    completion.call_id,
                    repaired.parse_mode,
                    {
                        "answer": repaired.text,
                        "citations": list(repaired.cited_chunk_ids),
                        "abstain": repaired.abstained,
                    },
                )
            answer = Answer(
                text=repaired.text,
                cited_chunk_ids=repaired.cited_chunk_ids,
                abstained=repaired.abstained,
                raw=repaired.raw,
                call_id=completion.call_id,
                parse_mode=repaired.parse_mode,
                tool_trace=tool_trace,
                tool_citations=tool_citations,
                authorization_summary=authorization_summary,
            )
            repairs += 1
            report = assess(answer)

        if not report.supported:
            return Answer(
                text="Not enough evidence in the corpus.",
                cited_chunk_ids=(),
                abstained=True,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                raw=answer.raw,
                verified=False,
                repairs=repairs,
                tool_trace=answer.tool_trace,
                tool_citations=answer.tool_citations,
                authorization_summary=authorization_summary,
                temporal=report.temporal.as_dict(),
                verification=report.as_dict(),
            )
        return Answer(
            text=answer.text,
            cited_chunk_ids=answer.cited_chunk_ids,
            abstained=answer.abstained,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw=answer.raw,
            verified=True,
            repairs=repairs,
            tool_trace=answer.tool_trace,
            tool_citations=answer.tool_citations,
            authorization_summary=authorization_summary,
            temporal=report.temporal.as_dict(),
            verification=report.as_dict(),
        )
