"""Claim verification and bounded repair for B4.

The verifier asks the same model a different question: is the answer supported
by the evidence? When it says no, the generator gets one chance to re-read the
evidence with the verifier's reason in view. If it still fails, the system
abstains instead of shipping an unsupported answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pokerag.llm.base import Answer, Completion
from pokerag.llm.prompts import render_evidence
from pokerag.llm.qwen import QwenGenerator, _extract_payload, parse_answer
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

SUPPORTED_FIELD = re.compile(r'"supported"\s*:\s*(true|false)', re.IGNORECASE)


@dataclass(frozen=True)
class Verdict:
    supported: bool
    reason: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: str | None = None
    parse_mode: str | None = None
    call_id: str | None = None


class Verifier(Protocol):
    def verify(
        self, question: str, answer: Answer, evidence: Sequence[Hit]
    ) -> Verdict: ...


def parse_verdict(text: str) -> Verdict:
    payload = _extract_payload(text)
    if payload is not None and "supported" in payload:
        supported = payload.get("supported")
        if isinstance(supported, str):
            supported = supported.strip().lower() == "true"
        return Verdict(
            bool(supported), str(payload.get("reason") or "").strip(), parse_mode="json"
        )

    match = SUPPORTED_FIELD.search(text)
    if match:
        return Verdict(
            match.group(1).lower() == "true", text.strip()[:200], parse_mode="fields"
        )

    lowered = text.lower()
    if "not supported" in lowered or "unsupported" in lowered:
        return Verdict(False, text.strip()[:200], parse_mode="heuristic")
    if "supported" in lowered:
        return Verdict(True, text.strip()[:200], parse_mode="heuristic")
    return Verdict(False, "unparseable verifier output", parse_mode="fallback")


class QwenVerifier:
    def __init__(
        self,
        model: QwenGenerator,
        system_prompt: str,
        user_template: str,
    ) -> None:
        self._model = model
        self._system = system_prompt
        self._user = user_template

    def verify(
        self, question: str, answer: Answer, evidence: Sequence[Hit]
    ) -> Verdict:
        user = (
            self._user.replace("{evidence}", render_evidence(evidence))
            .replace("{question}", question)
            .replace("{answer}", answer.text)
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
                max_new_tokens=256,
                use_adapter=False,
            )
        verdict = parse_verdict(completion.text)
        recorder = current_recorder()
        if recorder is not None:
            recorder.parse(
                completion.call_id,
                verdict.parse_mode,
                {"supported": verdict.supported, "reason": verdict.reason},
            )
        return Verdict(
            supported=verdict.supported,
            reason=verdict.reason,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            raw=completion.text,
            parse_mode=verdict.parse_mode,
            call_id=completion.call_id,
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
            report = assess(answer)
            repairs += 1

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
