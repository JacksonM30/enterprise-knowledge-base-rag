"""GLM-5.2 streaming transport for answer evaluation."""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from typing import Any, Protocol


class JudgeTransport(Protocol):
    """Minimal transport boundary used by the pinned evaluator adaptation."""

    def complete(
        self,
        prompt: str,
        *,
        stage: str,
        question_id: str,
        attempt: int,
    ) -> str: ...


@dataclass(frozen=True)
class GLM52Config:
    model: str = "glm-5.2"
    api_key_env: str = "DASHSCOPE_API_KEY"
    base_url_env: str = "GLM52_BASE_URL"


class GLM52Judge:
    """Call GLM-5.2 and retain only final content, never reasoning content."""

    def __init__(
        self,
        *,
        config: GLM52Config = GLM52Config(),
        client: Any | None = None,
    ) -> None:
        self.config = config
        self._client = client or self._build_client(config)
        self._traces: list[dict[str, Any]] = []
        self._trace_lock = threading.Lock()

    @property
    def traces(self) -> list[dict[str, Any]]:
        with self._trace_lock:
            return [dict(trace) for trace in self._traces]

    def complete(
        self,
        prompt: str,
        *,
        stage: str,
        question_id: str,
        attempt: int,
    ) -> str:
        trace: dict[str, Any] = {
            "stage": stage,
            "question_id": question_id,
            "attempt": attempt,
            "model": self.config.model,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "response": None,
            "request_id": None,
            "usage": None,
            "error": None,
        }
        content_parts: list[str] = []

        try:
            stream = self._client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
            )
            for chunk in stream:
                request_id = getattr(chunk, "id", None)
                if request_id:
                    trace["request_id"] = request_id

                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    trace["usage"] = _serializable_usage(usage)

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                final_content = getattr(delta, "content", None)
                if isinstance(final_content, str):
                    content_parts.append(final_content)
                # reasoning_content is intentionally never read or persisted.

            response = "".join(content_parts).strip()
            if not response:
                raise ValueError("GLM-5.2 returned empty final content")
            trace["response"] = response
            return response
        except Exception as exc:
            trace["error"] = {
                "type": exc.__class__.__name__,
                "message": str(exc),
            }
            raise
        finally:
            with self._trace_lock:
                self._traces.append(trace)

    @staticmethod
    def _build_client(config: GLM52Config) -> Any:
        api_key = os.environ.get(config.api_key_env)
        base_url = os.environ.get(config.base_url_env)
        if not api_key:
            raise RuntimeError(f"Missing required environment variable: {config.api_key_env}")
        if not base_url:
            raise RuntimeError(
                f"Missing required environment variable: {config.base_url_env}"
            )

        from openai import OpenAI

        return OpenAI(api_key=api_key, base_url=base_url)


def _serializable_usage(usage: Any) -> dict[str, Any]:
    if hasattr(usage, "model_dump"):
        dumped = usage.model_dump()
        if isinstance(dumped, dict):
            return dumped
    if isinstance(usage, dict):
        return dict(usage)
    return {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if (value := getattr(usage, key, None)) is not None
    }
