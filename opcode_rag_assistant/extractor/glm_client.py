from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


class GLMError(RuntimeError):
    """Base error for OpenAI-compatible model API failures."""


class MissingAPIKeyError(GLMError):
    """Raised when no model API credential is configured."""


class GLMResponseError(GLMError):
    """Raised when a model returns an invalid or unusable response."""


@dataclass(frozen=True, slots=True)
class GLMConfig:
    provider: str = "zhipu"
    api_key_env: str = "ZHIPUAI_API_KEY"
    base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    model: str = "glm-5.2"
    timeout_seconds: int = 90
    max_retries: int = 3
    temperature: float = 0.2
    max_tokens: int = 4096
    thinking: str | None = "disabled"
    response_format: str | None = "json_object"
    generated_by: str | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)


Transport = Callable[[str, dict[str, str], dict[str, Any], int], dict[str, Any]]


class GLMClient:
    """OpenAI-compatible JSON chat and embedding client.

    The historical class name is kept for API compatibility. ``base_url`` can
    point to Zhipu, DeepSeek, or an OpenAI-compatible relay.
    """

    def __init__(
        self,
        config: GLMConfig | None = None,
        api_key: str | None = None,
        transport: Transport | None = None,
    ) -> None:
        self.config = config or GLMConfig()
        self.api_key = api_key or os.environ.get(self.config.api_key_env, "")
        self._transport = transport or self._http_post

    def require_api_key(self) -> None:
        if not self.api_key.strip():
            raise MissingAPIKeyError(
                f"Model API key is required. Set environment variable "
                f"{self.config.api_key_env}; never store it in config.yaml."
            )

    @property
    def attribution(self) -> str:
        if self.config.generated_by and self.config.generated_by.strip():
            return self.config.generated_by.strip()
        normalized = self.config.model.casefold().replace("-", "")
        if normalized == "glm5.2":
            return "GLM5.2"
        return self.config.model

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        self.require_api_key()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.thinking:
            payload["thinking"] = {"type": self.config.thinking}
        if self.config.response_format:
            payload["response_format"] = {
                "type": self.config.response_format
            }
        response = self._request_with_retry(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            payload,
        )
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GLMResponseError("GLM response has no message content") from exc
        if isinstance(content, dict):
            return content
        if not isinstance(content, str):
            raise GLMResponseError("GLM message content is not text or JSON")
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.removeprefix("```json").removeprefix("```")
            cleaned = cleaned.removesuffix("```").strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise GLMResponseError("GLM did not return valid JSON") from exc
        if not isinstance(parsed, dict):
            raise GLMResponseError("GLM JSON response must be an object")
        return parsed

    def embed(
        self,
        texts: list[str],
        model: str = "embedding-3",
        dimensions: int = 1024,
        send_dimensions: bool = True,
    ) -> list[list[float]]:
        self.require_api_key()
        if not texts:
            return []
        payload: dict[str, Any] = {
            "model": model,
            "input": texts,
        }
        if send_dimensions:
            payload["dimensions"] = dimensions
        response = self._request_with_retry(
            f"{self.config.base_url.rstrip('/')}/embeddings",
            payload,
        )
        try:
            items = sorted(response["data"], key=lambda item: item["index"])
            embeddings = [item["embedding"] for item in items]
        except (KeyError, TypeError) as exc:
            raise GLMResponseError("Embedding response has invalid data") from exc
        if len(embeddings) != len(texts):
            raise GLMResponseError(
                f"Embedding response count mismatch: {len(embeddings)} != {len(texts)}"
            )
        for vector in embeddings:
            if len(vector) != dimensions:
                raise GLMResponseError(
                    f"Embedding dimension mismatch: {len(vector)} != {dimensions}"
                )
        return embeddings

    def _request_with_retry(
        self, url: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "opcode-rag-assistant/0.2",
        }
        headers.update(self.config.extra_headers)
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return self._transport(
                    url,
                    headers,
                    payload,
                    self.config.timeout_seconds,
                )
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise GLMError(f"Model API HTTP error {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < self.config.max_retries:
                time.sleep(min(2**attempt, 4))
        raise GLMError(
            f"Model API request failed after "
            f"{self.config.max_retries + 1} attempts"
        ) from last_error

    @staticmethod
    def _http_post(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: int,
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            url=url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            # Consume the body without surfacing credentials or request headers.
            exc.read()
            raise
        parsed = json.loads(body)
        if not isinstance(parsed, dict):
            raise GLMResponseError("GLM HTTP response must be a JSON object")
        if "error" in parsed:
            error = parsed["error"]
            message = error.get("message", "unknown API error")
            raise GLMError(f"Model API error: {message}")
        return parsed


# Generic names for new integrations; legacy GLM names remain compatible.
OpenAICompatibleConfig = GLMConfig
OpenAICompatibleClient = GLMClient
ModelAPIError = GLMError
ModelResponseError = GLMResponseError
