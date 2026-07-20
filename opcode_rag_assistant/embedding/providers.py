from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from opcode_rag_assistant.extractor.glm_client import GLMClient


class EmbeddingProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenAICompatibleEmbeddingProvider:
    def __init__(
        self,
        client: GLMClient,
        provider_name: str = "openai_compatible",
        model: str = "embedding-3",
        dimensions: int = 1024,
        batch_size: int = 64,
        send_dimensions: bool = True,
    ) -> None:
        self.client = client
        self.provider_name = provider_name
        self._model = model
        self._dimensions = dimensions
        self.batch_size = min(max(batch_size, 1), 64)
        self.send_dimensions = send_dimensions

    @property
    def model_id(self) -> str:
        return f"{self.provider_name}:{self._model}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(
                self.client.embed(
                    texts[start : start + self.batch_size],
                    model=self._model,
                    dimensions=self._dimensions,
                    send_dimensions=self.send_dimensions,
                )
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LocalBGEEmbeddingProvider:
    def __init__(
        self,
        model: str = "BAAI/bge-large-zh-v1.5",
        batch_size: int = 16,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "local_bge requires sentence-transformers. Install the "
                "'local-embedding' dependency group first."
            ) from exc
        self._model_name = model
        self._encoder = SentenceTransformer(model)
        self.batch_size = max(batch_size, 1)
        dimension = self._encoder.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError("Unable to determine BGE embedding dimension")
        self._dimensions = int(dimension)

    @property
    def model_id(self) -> str:
        return f"sentence-transformers:{self._model_name}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._encoder.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashTestEmbeddingProvider:
    """Dependency-free deterministic embeddings for tests only.

    This provider validates the complete indexing/query pipeline but is not a
    semantic model and must not be used for production retrieval quality.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    @property
    def model_id(self) -> str:
        return "test:hash-character-ngram"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        normalized = re.sub(r"\s+", "", text.lower())
        tokens = list(normalized)
        tokens.extend(
            normalized[index : index + 2]
            for index in range(max(0, len(normalized) - 1))
        )
        vector = [0.0] * self._dimensions
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            number = int.from_bytes(digest, "big")
            index = number % self._dimensions
            sign = 1.0 if number & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
