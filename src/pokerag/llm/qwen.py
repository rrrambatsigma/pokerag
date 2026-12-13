"""Qwen2.5-Instruct backend.

The model is pinned by revision and loaded in fp16. Generation is deterministic
for a given seed and temperature; the runner records both. The parser accepts the
JSON contract from the prompt, and falls back to bracket citations when the model
ignores the schema, which small models sometimes do.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager

from pokerag.llm.base import Answer, Completion
from pokerag.llm.config import ModelRef, SamplingRef
from pokerag.llm.prompts import PromptSet, render_system, render_user
from pokerag.retrieval.types import Hit

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
BRACKET = re.compile(r"\[(\d+)\]")
NOT_ENOUGH = (
    "not enough evidence",
    "i am not sure",
    "i don't know",
    "i do not know",
)

# Small models sometimes forget to escape quotes inside the answer string, which
# makes json.loads fail. Pull the fields out with tolerant patterns instead of
# throwing the whole answer away.
ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"(.*?)"\s*,?\s*"citations"', re.DOTALL)
CITATIONS_FIELD = re.compile(r'"citations"\s*:\s*\[(.*?)\]', re.DOTALL)
ABSTAIN_FIELD = re.compile(r'"abstain"\s*:\s*(true|false)', re.IGNORECASE)


def _extract_payload(text: str) -> dict | None:
    fenced = FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _extract_fields(text: str) -> tuple[str, list[int], bool] | None:
    match = ANSWER_FIELD.search(text)
    if not match:
        return None
    answer = match.group(1).strip()
    citations = CITATIONS_FIELD.search(text)
    numbers = [int(value) for value in re.findall(r"\d+", citations.group(1))] if citations else []
    abstain = ABSTAIN_FIELD.search(text)
    abstained = bool(abstain and abstain.group(1).lower() == "true")
    return answer, numbers, abstained


def _numbers(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    numbers: list[int] = []
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError):
            continue
        if number > 0:
            numbers.append(number)
    return numbers


def map_citations(numbers: Sequence[int], hits: Sequence[Hit]) -> tuple[str, ...]:
    chunk_ids: list[str] = []
    for number in numbers:
        if 1 <= number <= len(hits):
            chunk_id = hits[number - 1].chunk_id
            if chunk_id not in chunk_ids:
                chunk_ids.append(chunk_id)
    return tuple(chunk_ids)


def parse_answer(text: str, hits: Sequence[Hit]) -> Answer:
    cleaned = text.strip()
    payload = _extract_payload(cleaned)

    if payload is not None:
        answer = str(payload.get("answer") or "").strip()
        abstained = bool(payload.get("abstain", False))
        numbers = _numbers(payload.get("citations"))
        if abstained:
            return Answer(
                text=answer or "Not enough evidence in the corpus.",
                cited_chunk_ids=(),
                abstained=True,
                raw=text,
                parse_mode="json",
            )
        return Answer(
            text=answer or cleaned,
            cited_chunk_ids=map_citations(numbers, hits),
            abstained=False,
            raw=text,
            parse_mode="json",
        )

    fields = _extract_fields(cleaned)
    if fields is not None:
        answer, numbers, abstained = fields
        if not numbers:
            numbers = [int(match) for match in BRACKET.findall(answer)]
        abstained = abstained or (
            any(phrase in answer.lower() for phrase in NOT_ENOUGH) and not numbers
        )
        return Answer(
            text=answer,
            cited_chunk_ids=() if abstained else map_citations(numbers, hits),
            abstained=abstained,
            raw=text,
            parse_mode="fields",
        )

    numbers = [int(match) for match in BRACKET.findall(cleaned)]
    abstained = any(phrase in cleaned.lower() for phrase in NOT_ENOUGH) and not numbers
    return Answer(
        text=cleaned,
        cited_chunk_ids=() if abstained else map_citations(numbers, hits),
        abstained=abstained,
        raw=text,
        parse_mode="raw",
    )


class AdapterGate:
    """Scope a shared PEFT model's adapter without racing other requests.

    PEFT toggles adapter state on the shared model, so concurrent requests could
    otherwise verify with an adapter or generate without one. Every access takes
    the same lock; verification disables the adapter only inside that lock.
    """

    def __init__(self, model, enabled: bool) -> None:
        self._model = model
        self._enabled = enabled
        self._lock = threading.RLock()

    @contextmanager
    def use(self, adapter: bool):
        if not self._enabled:
            yield
            return
        with self._lock:
            if adapter:
                yield
            else:
                with self._model.disable_adapter():
                    yield


def build_messages(
    prompt_set: PromptSet,
    question: str,
    hits: Sequence[Hit],
    *,
    use_evidence: bool,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": render_system(prompt_set)},
        {
            "role": "user",
            "content": render_user(prompt_set, question, hits if use_evidence else []),
        },
    ]


class QwenGenerator:
    name = "qwen"

    def __init__(
        self,
        model: ModelRef,
        sampling: SamplingRef,
        prompt_set: PromptSet,
        *,
        seed: int | None = None,
        use_evidence: bool = True,
        device: str | None = None,
        load_in_4bit: bool = False,
        adapter_path: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:  # pragma: no cover - depends on local install
            raise RuntimeError("generator needs the gpu extra: uv sync --extra gpu") from error

        target = device or model.device
        if target.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA tidak tersedia; jalankan dengan --device cpu untuk uji kecil")

        self._torch = torch
        self._sampling = sampling
        self._prompt_set = prompt_set
        self._seed = seed if seed is not None else sampling.seeds[0]
        self._use_evidence = use_evidence
        self._target = target
        self._has_adapter = adapter_path is not None
        self._model_id = model.model_id
        self._revision = model.revision

        self._tokenizer = AutoTokenizer.from_pretrained(
            model.model_id, revision=model.revision
        )
        if load_in_4bit:
            if not target.startswith("cuda"):
                raise RuntimeError("4-bit quantization requires CUDA")
            from transformers import BitsAndBytesConfig

            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                model.model_id,
                revision=model.revision,
                quantization_config=quant,
                device_map={"": target},
            )
        else:
            dtype = getattr(torch, model.dtype) if model.dtype else None
            self._model = AutoModelForCausalLM.from_pretrained(
                model.model_id, revision=model.revision, dtype=dtype
            )
            self._model.to(target)
        if adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as error:  # pragma: no cover - depends on local install
                raise RuntimeError("adapter needs peft: uv sync --extra gpu") from error
            self._model = PeftModel.from_pretrained(self._model, str(adapter_path))
        self._adapter = AdapterGate(self._model, self._has_adapter)
        self._model.eval()

    @property
    def system_text(self) -> str:
        return render_system(self._prompt_set)

    @property
    def prompt_set(self) -> PromptSet:
        return self._prompt_set

    def messages(self, question: str, evidence: Sequence[Hit]) -> list[dict[str, str]]:
        """Chat messages for one question, including evidence when enabled."""
        return build_messages(
            self._prompt_set, question, evidence, use_evidence=self._use_evidence
        )

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int | None = None,
        use_adapter: bool = True,
    ) -> Completion:
        """Run one chat completion and return the raw text plus token counts."""
        prompt = self._tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._target)

        do_sample = self._sampling.temperature > 0
        self._torch.manual_seed(self._seed)
        effective_new_tokens = max_new_tokens or self._sampling.max_new_tokens
        started = time.perf_counter()
        with self._adapter.use(use_adapter):
            with self._torch.inference_mode():
                output = self._model.generate(
                    **inputs,
                    max_new_tokens=effective_new_tokens,
                    do_sample=do_sample,
                    temperature=self._sampling.temperature if do_sample else None,
                    top_p=self._sampling.top_p if do_sample else None,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

        prompt_tokens = int(inputs["input_ids"].shape[1])
        completion_tokens = int(output.shape[1]) - prompt_tokens
        raw = self._tokenizer.decode(output[0][prompt_tokens:], skip_special_tokens=True)
        call_id = None
        try:
            from pokerag.llm import trace_recorder

            recorder = trace_recorder.current_recorder()
            if recorder is not None:
                call_id = recorder.model_call(
                    kind=trace_recorder.current_kind(),
                    messages=list(messages),
                    raw_output=raw,
                    model_id=self._model_id,
                    revision=self._revision,
                    tokenizer=getattr(self._tokenizer, "name_or_path", None),
                    sampling={
                        "temperature": self._sampling.temperature,
                        "top_p": self._sampling.top_p,
                        "seed": self._seed,
                    },
                    max_new_tokens=effective_new_tokens,
                    adapter_available=self._has_adapter,
                    adapter_requested=use_adapter,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    duration_ms=(time.perf_counter() - started) * 1000,
                    parent_id=trace_recorder.current_parent(),
                )
        except Exception as error:
            try:
                from pokerag.llm import trace_recorder

                recorder = trace_recorder.current_recorder()
                if recorder is not None:
                    recorder.instrumentation_error(
                        f"model_call instrumentation failed: {type(error).__name__}"
                    )
            except Exception:
                pass
            call_id = None
        return Completion(
            text=raw,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            call_id=call_id,
        )

    def generate(self, question: str, evidence: Sequence[Hit]) -> Answer:
        messages = build_messages(
            self._prompt_set, question, evidence, use_evidence=self._use_evidence
        )
        completion = self.complete(messages)
        answer = parse_answer(completion.text, evidence if self._use_evidence else [])
        return Answer(
            text=answer.text,
            cited_chunk_ids=answer.cited_chunk_ids,
            abstained=answer.abstained,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            raw=completion.text,
        )
