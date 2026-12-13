"""Per-request variant switching for the demo API.

One Qwen model is loaded once. Each request names a variant (B0-B4), and this
engine assembles that variant's prompt, retrieval, reranker, planner and
verifier around the shared model. Keeping the model shared is what makes the UI
selector affordable on 6 GB.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

from pokerag.llm.base import Answer
from pokerag.llm.config import Ladder
from pokerag.llm.planner import plan_subqueries
from pokerag.llm.prompts import PromptSet, load_prompt_set, render_system
from pokerag.llm.qwen import QwenGenerator, build_messages, parse_answer
from pokerag.llm.sufficiency import TitleMatcher, evidence_sufficiency
from pokerag.llm.verify import QwenVerifier, VerifyingGenerator
from pokerag.retrieval.types import Hit

DEMO_VARIANTS = ("B0", "B1", "B2", "B3", "B4")


class RetrieverLike(Protocol):
    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        filters=None,
    ) -> list[Hit]: ...


@dataclass
class PromptGenerator:
    """A generator view with one prompt set, backed by the shared model."""

    name: str
    base: QwenGenerator
    prompt_set: PromptSet
    use_evidence: bool

    def complete(self, messages: Sequence[dict[str, str]], max_new_tokens: int | None = None):
        """Delegate for the verifier repair path, which calls ``complete``."""
        return self.base.complete(messages, max_new_tokens=max_new_tokens)

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer:
        messages = build_messages(
            self.prompt_set, question, evidence, use_evidence=self.use_evidence
        )
        completion = self.base.complete(messages)
        parsed = parse_answer(
            completion.text, evidence if self.use_evidence else []
        )
        return Answer(
            text=parsed.text,
            cited_chunk_ids=parsed.cited_chunk_ids,
            abstained=parsed.abstained,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            raw=completion.text,
        )


class VariantEngine:
    def __init__(
        self,
        *,
        ladder: Ladder,
        root: Path,
        base: QwenGenerator,
        retriever_for: Callable[[str], RetrieverLike],
        reranker,
    ) -> None:
        self._ladder = ladder
        self._root = root
        self._base = base
        self._retriever_for = retriever_for
        self._reranker = reranker
        self._prompts: dict[str, PromptSet] = {}
        self._generators: dict[str, object] = {}
        self._matcher: TitleMatcher | None = None

    def variant_names(self) -> tuple[str, ...]:
        return DEMO_VARIANTS

    def _variant(self, name: str):
        if name not in DEMO_VARIANTS:
            raise ValueError(f"variant demo tidak dikenal: {name}")
        return self._ladder.configs[name]

    def _prompt_set(self, name: str) -> PromptSet:
        if name not in self._prompts:
            variant = self._variant(name)
            self._prompts[name] = load_prompt_set(
                self._root / variant.system_prompt,
                self._root / variant.user_prompt,
                self._root / variant.fewshot if variant.fewshot else None,
            )
        return self._prompts[name]

    def _generator(self, name: str):
        if name not in self._generators:
            variant = self._variant(name)
            prompts = self._prompt_set(name)
            base = PromptGenerator(
                name=name,
                base=self._base,
                prompt_set=prompts,
                use_evidence=variant.retrieval.mode != "off",
            )
            if variant.verifier:
                if self._ladder.verifier is None:
                    raise ValueError("config memakai verifier tetapi blok verifier tidak ada")
                verifier = QwenVerifier(
                    self._base,
                    (self._root / self._ladder.verifier.system_prompt).read_text(encoding="utf-8"),
                    (self._root / self._ladder.verifier.user_prompt).read_text(encoding="utf-8"),
                )
                base = VerifyingGenerator(  # type: ignore[assignment]
                    base,
                    verifier,
                    system_prompt=render_system(prompts),
                    repair_template=(
                        self._root / self._ladder.verifier.repair_user_prompt
                    ).read_text(encoding="utf-8"),
                    max_repairs=self._ladder.verifier.max_repairs,
                )
            self._generators[name] = base
        return self._generators[name]

    def set_snapshot(self, snapshot_dir: Path) -> None:
        self._matcher = TitleMatcher.from_snapshot(snapshot_dir)

    def retrieve(self, name: str, question: str, filters=None) -> list[Hit]:
        variant = self._variant(name)
        mode = variant.retrieval.mode
        if mode == "off":
            return []
        retriever = self._retriever_for(variant.retrieval.strategy)
        subqueries = plan_subqueries(question) if variant.planner else [question]
        candidate_k = (
            self._ladder.reranker.candidates if variant.reranker and self._ladder.reranker else variant.retrieval.top_k
        )
        search_kwargs = {"filters": filters} if filters is not None else {}
        candidates: list[Hit] = []
        seen: set[str] = set()
        for subquery in subqueries:
            for hit in retriever.search(
                subquery, mode=mode, top_k=candidate_k, **search_kwargs
            ):
                if hit.chunk_id not in seen:
                    seen.add(hit.chunk_id)
                    candidates.append(hit)
        hits = (
            self._reranker.rerank(question, candidates, variant.retrieval.top_k)
            if variant.reranker and self._reranker is not None
            else candidates[: variant.retrieval.top_k]
        )
        if (
            variant.sufficiency
            and self._ladder.sufficiency is not None
            and self._reranker is not None
            and self._matcher is not None
        ):
            score, _ = evidence_sufficiency(hits, self._matcher, question=question)
            if score < self._ladder.sufficiency.threshold:
                seen_ids = {hit.chunk_id for hit in candidates}
                wider: list[Hit] = []
                for subquery in subqueries:
                    for hit in retriever.search(
                        subquery,
                        mode=mode,
                        top_k=int(candidate_k * self._ladder.sufficiency.retry_factor),
                        **search_kwargs,
                    ):
                        if hit.chunk_id not in seen_ids:
                            seen_ids.add(hit.chunk_id)
                            wider.append(hit)
                if wider:
                    hits = self._reranker.rerank(
                        question, candidates + wider, variant.retrieval.top_k
                    )
        return hits

    def answer(
        self, name: str, question: str, filters=None
    ) -> tuple[Answer, list[Hit]]:
        hits = self.retrieve(name, question, filters)
        variant = self._variant(name)
        if (
            variant.sufficiency
            and self._ladder.sufficiency is not None
            and self._reranker is not None
            and self._matcher is not None
        ):
            score, _ = evidence_sufficiency(hits, self._matcher, question=question)
            if score < self._ladder.sufficiency.threshold:
                return Answer(text="Not enough evidence in the corpus.", abstained=True), hits
        answer = self._generator(name).generate(question, hits)  # type: ignore[attr-defined]
        return answer, hits
