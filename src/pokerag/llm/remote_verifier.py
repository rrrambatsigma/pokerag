"""Metered Console verifier transport, matching the successful C0 screening.

No automatic retries, no credential logging, no implicit network opt-in.
Transport errors fail the execution rather than masquerading as semantic rejection.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Sequence
from pathlib import Path

from pokerag.llm.base import Completion
from pokerag.llm.config import RemoteVerifierRef
from pokerag.llm import trace_recorder


def require_opt_in() -> None:
    if os.environ.get("POKERAG_ALLOW_EXTERNAL_VERIFIER") != "1":
        raise PermissionError("External verifier requires POKERAG_ALLOW_EXTERNAL_VERIFIER=1")
    if os.environ.get("POKERAG_ALLOW_PAID_VERIFIER") != "1":
        raise PermissionError("Metered verifier requires POKERAG_ALLOW_PAID_VERIFIER=1")


def api_key(root: Path) -> str:
    # Preserve the credential precedence of the successful screening.
    names = ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY")
    values = {}
    path = root / ".env"
    if path.is_file():
        for line in path.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() in names:
                values[name.strip()] = value.strip().strip('"').strip("'")
    for name in names:
        key = os.environ.get(name, "").strip() or values.get(name, "")
        if key:
            return key
    raise RuntimeError("Set OPENCODE_API_KEY (or existing OPENCODE_GO_API_KEY) in .env")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not forward credentials or corpus evidence to another endpoint.
        return None


class ConsoleVerifierCompletion:
    def __init__(self, config: RemoteVerifierRef, root: Path) -> None:
        require_opt_in()
        self._config = config
        self._key = api_key(root)
        self._session_id = "pokerag-verifier-" + uuid.uuid4().hex
        self._opener = urllib.request.build_opener(_NoRedirect())

    def complete(
        self, messages: Sequence[dict[str, str]], *,
        max_new_tokens: int | None = None, use_adapter: bool = False,
    ) -> Completion:
        require_opt_in()
        if use_adapter:
            raise ValueError("Remote verifier cannot use the local adapter")
        cfg = self._config
        limit = cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        if limit != cfg.max_new_tokens:
            raise ValueError("Unexpected verifier token budget")
        payload = dict(model=cfg.model_id, messages=list(messages),
                       temperature=cfg.temperature, top_p=cfg.top_p,
                       max_tokens=limit, stream=False)
        req = urllib.request.Request(
            cfg.endpoint, data=json.dumps(payload).encode(), method="POST",
            headers={"Authorization": "Bearer " + self._key,
                     "Content-Type": "application/json", "Accept": "application/json",
                     "User-Agent": "PokeRAG-Verifier/1.0",
                     "x-opencode-session": self._session_id},
        )
        started = time.perf_counter()
        try:
            with self._opener.open(req, timeout=cfg.timeout_seconds) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            # Response body may contain evidence; never log it or credentials.
            raise RuntimeError(f"OpenCode Console verifier HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            raise RuntimeError("OpenCode Console verifier transport/JSON failure") from None
        try:
            choice = result["choices"][0]
            message = choice["message"]
            if result.get("model") != cfg.model_id:
                raise ValueError("Unexpected provider model")
            raw = message.get("content")
            raw = raw if isinstance(raw, str) else ""
            usage = result.get("usage", {})
            if not isinstance(usage, dict):
                raise ValueError("Invalid usage metadata")
            prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
            completion_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
            for value in (prompt_tokens, completion_tokens):
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError("Invalid token count")
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise RuntimeError("Invalid OpenCode Console verifier response") from None
        # Preserve numeric provider usage, not arbitrary provider content or secrets.
        opencode = usage.get("opencode")
        opencode = opencode if isinstance(opencode, dict) else {}
        safe_usage = {k: v for k, v in usage.items()
                      if type(v) in (int, float) and k in (
                          "prompt_tokens", "completion_tokens", "input_tokens",
                          "output_tokens", "total_tokens", "cost")}
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            safe_usage["reasoning_tokens"] = details["reasoning_tokens"]
        provider = {"provider": cfg.provider, "returned_model": cfg.model_id,
                    "finish_reason": choice.get("finish_reason"),
                    "request_id": result.get("id"), "usage": safe_usage,
                    "billing_source": opencode.get("billing_source")}
        for field in ("list_cost", "allowance"):
            if type(opencode.get(field)) in (int, float):
                provider[field] = opencode[field]
        call_id = None
        recorder = trace_recorder.current_recorder()
        if recorder is not None:
            try:
                call_id = recorder.model_call(
                    kind=trace_recorder.current_kind(), messages=list(messages),
                    raw_output=raw, model_id=cfg.model_id, revision=None,
                    tokenizer=None, sampling={"temperature": cfg.temperature,
                                             "top_p": cfg.top_p, "seed": None},
                    max_new_tokens=limit, adapter_available=False, adapter_requested=False,
                    prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                    duration_ms=(time.perf_counter()-started)*1000,
                    parent_id=trace_recorder.current_parent(), provider_metadata=provider,
                )
            except Exception as exc:
                recorder.instrumentation_error(
                    f"remote model_call instrumentation failed: {type(exc).__name__}"
                )
        return Completion(text=raw, prompt_tokens=prompt_tokens,
                          completion_tokens=completion_tokens, call_id=call_id)
