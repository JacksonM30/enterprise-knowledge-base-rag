"""External reranker model clients."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from time import perf_counter
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from enterprise_rag.model_clients.providers import RERANK_PROVIDERS
from enterprise_rag.retrieval.base import RetrievalResult
from enterprise_rag.retrieval.reranker import (
    RerankCallTrace,
    Reranker,
    RerankResponse,
    reranked_result,
)


JsonTransport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class RerankerRequestError(RuntimeError):
    """Raised when a reranker request or response is invalid."""


class DashScopeReranker(Reranker):
    """Call DashScope's qwen3-rerank HTTP endpoint."""

    def __init__(
        self,
        *,
        model: str | None = None,
        instruction: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        url: str | None = None,
        timeout_seconds: float = 30.0,
        transport: JsonTransport | None = None,
    ) -> None:
        config = RERANK_PROVIDERS["dashscope"]
        key_env = api_key_env or str(config["api_key_env"])
        resolved_api_key = api_key or os.getenv(key_env)
        if not resolved_api_key:
            raise EnvironmentError(f"Missing environment variable: {key_env}")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        self._model = model or str(config["default_model"])
        self._instruction = (
            instruction
            if instruction is not None
            else str(config["default_instruction"])
        )
        self.api_key = resolved_api_key
        self.url = url or str(config["url"])
        self.timeout_seconds = timeout_seconds
        self.transport = transport or _post_json

    @property
    def provider_name(self) -> str:
        return "dashscope"

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def instruction(self) -> str:
        return self._instruction

    def _rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        *,
        top_n: int,
    ) -> list[RetrievalResult]:
        return list(
            self._rerank_with_trace(
                query,
                candidates,
                top_n=top_n,
            ).results
        )

    def _rerank_with_trace(
        self,
        query: str,
        candidates: list[RetrievalResult],
        *,
        top_n: int,
    ) -> RerankResponse:
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": [_candidate_text(candidate) for candidate in candidates],
            "top_n": top_n,
            "instruct": self.instruction,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        started_at = perf_counter()
        response = self.transport(
            self.url,
            headers,
            payload,
            self.timeout_seconds,
        )
        latency_ms = (perf_counter() - started_at) * 1000
        parsed = _parse_response(
            response,
            candidates=candidates,
            provider=self.provider_name,
            model=self.model_name,
        )
        usage = response.get("usage")
        total_tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
        request_id = response.get("id") or response.get("request_id")

        return RerankResponse(
            results=tuple(parsed),
            trace=RerankCallTrace(
                provider=self.provider_name,
                model=self.model_name,
                status="success",
                latency_ms=latency_ms,
                candidate_count=len(candidates),
                result_count=len(parsed),
                instruction=self.instruction,
                total_tokens=int(total_tokens) if total_tokens is not None else None,
                request_id=str(request_id) if request_id is not None else None,
            ),
        )


def get_reranker(provider: str = "dashscope", **overrides: Any) -> Reranker:
    """Create a reranker client from a named provider."""
    if provider == "dashscope":
        return DashScopeReranker(**overrides)
    available = ", ".join(sorted(RERANK_PROVIDERS))
    raise ValueError(f"Unknown reranker provider {provider!r}. Available: {available}")


def _candidate_text(candidate: RetrievalResult) -> str:
    title = candidate.passage.title.strip()
    text = candidate.passage.text.strip()
    if title:
        return f"Title: {title}\n\n{text}"
    return text


def _parse_response(
    response: dict[str, Any],
    *,
    candidates: list[RetrievalResult],
    provider: str,
    model: str,
) -> list[RetrievalResult]:
    if response.get("code"):
        message = response.get("message") or "Unknown reranker API error"
        raise RerankerRequestError(f"{response['code']}: {message}")

    raw_results = response.get("results")
    if not isinstance(raw_results, list):
        raise RerankerRequestError("Reranker response is missing a results list")

    seen_indexes: set[int] = set()
    parsed: list[RetrievalResult] = []
    for rank, item in enumerate(raw_results, start=1):
        if not isinstance(item, dict):
            raise RerankerRequestError("Reranker result must be an object")
        try:
            candidate_index = int(item["index"])
            score = float(item["relevance_score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RerankerRequestError(
                "Reranker result requires numeric index and relevance_score"
            ) from exc
        if candidate_index < 0 or candidate_index >= len(candidates):
            raise RerankerRequestError(
                f"Reranker result index {candidate_index} is out of range"
            )
        if candidate_index in seen_indexes:
            raise RerankerRequestError(
                f"Reranker returned duplicate index {candidate_index}"
            )
        if not 0.0 <= score <= 1.0:
            raise RerankerRequestError(
                f"Reranker relevance_score {score} is outside [0, 1]"
            )
        seen_indexes.add(candidate_index)
        parsed.append(
            reranked_result(
                candidates[candidate_index],
                rank=rank,
                score=score,
                provider=provider,
                model=model,
                candidate_index=candidate_index,
            )
        )
    return parsed


def _post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RerankerRequestError(
            f"Reranker HTTP {exc.code}: {body or exc.reason}"
        ) from exc
    except URLError as exc:
        raise RerankerRequestError(f"Reranker request failed: {exc.reason}") from exc

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RerankerRequestError("Reranker response is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise RerankerRequestError("Reranker response must be a JSON object")
    return parsed
