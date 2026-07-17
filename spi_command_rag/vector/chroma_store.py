from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class SearchHit:
    command_id: str
    document: str
    metadata: dict[str, Any]
    distance: float


class ChromaCommandStore:
    def __init__(
        self,
        persist_path: str | Path,
        collection_name: str,
        embedding_model: str,
        dimensions: int,
    ) -> None:
        try:
            import chromadb
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "ChromaDB is required. Install dependencies with "
                "`python -m pip install -r requirements.txt`."
            ) from exc
        path = Path(persist_path)
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path.resolve()))
        metadata = {
            "embedding_model": embedding_model,
            "embedding_dimensions": dimensions,
            "hnsw:space": "cosine",
        }
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata=metadata,
                configuration={"hnsw": {"space": "cosine"}},
            )
        except TypeError:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata=metadata,
            )
        actual = self.collection.metadata or {}
        if actual.get("embedding_model") not in (None, embedding_model):
            raise ValueError(
                "Collection embedding model mismatch. Create a new collection "
                "or rebuild the index."
            )
        actual_dimensions = actual.get("embedding_dimensions")
        if actual_dimensions not in (None, dimensions):
            raise ValueError(
                "Collection embedding dimension mismatch. Create a new "
                "collection or rebuild the index."
            )

    def existing_metadata(self) -> dict[str, dict[str, Any]]:
        result = self.collection.get(include=["metadatas"])
        ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        return {
            command_id: metadata or {}
            for command_id, metadata in zip(ids, metadatas)
        }

    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        if not ids:
            return
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def delete(self, ids: list[str]) -> None:
        if ids:
            self.collection.delete(ids=ids)

    def query(
        self,
        embedding: list[float],
        top_k: int,
        chip_name: str | None = None,
    ) -> list[SearchHit]:
        query_arguments: dict[str, Any] = {
            "query_embeddings": [embedding],
            "n_results": max(top_k, 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if chip_name:
            query_arguments["where"] = {"chip_name": chip_name}
        result = self.collection.query(
            **query_arguments
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            SearchHit(
                command_id=command_id,
                document=document or "",
                metadata=metadata or {},
                distance=float(distance),
            )
            for command_id, document, metadata, distance in zip(
                ids, documents, metadatas, distances
            )
        ]
