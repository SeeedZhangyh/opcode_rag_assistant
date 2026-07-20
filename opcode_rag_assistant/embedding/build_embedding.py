from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from opcode_rag_assistant.database.command_schema import (
    CommandKnowledge,
    CommandKnowledgeDatabase,
    Parameter,
)
from opcode_rag_assistant.embedding.providers import (
    EmbeddingProvider,
    HashTestEmbeddingProvider,
    LocalBGEEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from opcode_rag_assistant.extractor.glm_client import GLMClient
from opcode_rag_assistant.vector.chroma_store import ChromaCommandStore


class CommandStore(Protocol):
    def existing_metadata(self) -> dict[str, dict[str, Any]]: ...
    def upsert(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None: ...
    def delete(self, ids: list[str]) -> None: ...


@dataclass(frozen=True, slots=True)
class IndexBuildSummary:
    total: int
    upserted: int
    unchanged: int
    deleted: int
    embedding_model: str
    dimensions: int
    manifest_path: str


def _parameter_names(
    command: CommandKnowledge, direction: str
) -> list[str]:
    return [
        item.name if isinstance(item, Parameter) else str(item.get("name", ""))
        for item in command.parameters.get(direction, [])
        if (item.name if isinstance(item, Parameter) else item.get("name"))
    ]


def build_embedding_text(command: CommandKnowledge) -> str:
    description = command.description_cn or command.description_en
    lines = [
        f"Command: {command.command_name}",
        f"中文: {command.command_name_cn}",
        f"Opcode: {command.opcode}",
        f"芯片: {command.chip_name}",
        f"分类: {command.category}",
        f"功能: {description}",
        f"输入参数: {', '.join(_parameter_names(command, 'input')) or '无'}",
        f"输出参数: {', '.join(_parameter_names(command, 'output')) or '无'}",
        f"关键词: {', '.join(command.keywords)}",
    ]
    return "\n".join(lines)


def create_embedding_provider(
    provider_name: str,
    config: dict[str, Any],
    api_client: GLMClient | None = None,
) -> EmbeddingProvider:
    if provider_name in {"zhipu", "openai_compatible"}:
        if api_client is None:
            api_client = GLMClient()
        return OpenAICompatibleEmbeddingProvider(
            client=api_client,
            provider_name=provider_name,
            model=str(config.get("model", "embedding-3")),
            dimensions=int(config.get("dimensions", 1024)),
            batch_size=int(config.get("batch_size", 64)),
            send_dimensions=bool(config.get("send_dimensions", True)),
        )
    if provider_name == "local_bge":
        return LocalBGEEmbeddingProvider(
            model=str(config.get("model", "BAAI/bge-large-zh-v1.5")),
            batch_size=int(config.get("batch_size", 16)),
        )
    if provider_name == "hash_test":
        if not bool(config.get("allow_test_provider", False)):
            raise ValueError(
                "hash_test is non-semantic and requires allow_test_provider: true"
            )
        return HashTestEmbeddingProvider(
            dimensions=int(config.get("dimensions", 256))
        )
    raise ValueError(f"Unsupported embedding provider: {provider_name}")


class EmbeddingIndexBuilder:
    def __init__(
        self,
        knowledge_path: str | Path,
        manifest_path: str | Path,
        provider: EmbeddingProvider,
        store: CommandStore,
        scope_chip: str | None = None,
    ) -> None:
        self.knowledge_path = Path(knowledge_path)
        self.manifest_path = Path(manifest_path)
        self.provider = provider
        self.store = store
        self.scope_chip = scope_chip.upper() if scope_chip else None

    def build(self) -> IndexBuildSummary:
        database = CommandKnowledgeDatabase.load(self.knowledge_path)
        records = [self._record(command) for command in database.commands]
        current_ids = {record["command_id"] for record in records}
        existing = self.store.existing_metadata()
        changed = [
            record
            for record in records
            if existing.get(record["command_id"], {}).get("content_hash")
            != record["content_hash"]
        ]
        stale_candidates = set(existing) - current_ids
        if self.scope_chip:
            stale = sorted(
                command_id
                for command_id in stale_candidates
                if str(
                    existing.get(command_id, {}).get("chip_name", "")
                ).upper()
                == self.scope_chip
            )
        else:
            stale = sorted(stale_candidates)

        if changed:
            embeddings = self.provider.embed_documents(
                [record["embedding_text"] for record in changed]
            )
            self.store.upsert(
                ids=[record["command_id"] for record in changed],
                documents=[record["embedding_text"] for record in changed],
                metadatas=[record["metadata"] for record in changed],
                embeddings=embeddings,
            )
        self.store.delete(stale)
        self._save_manifest(records)
        return IndexBuildSummary(
            total=len(records),
            upserted=len(changed),
            unchanged=len(records) - len(changed),
            deleted=len(stale),
            embedding_model=self.provider.model_id,
            dimensions=self.provider.dimensions,
            manifest_path=str(self.manifest_path.resolve()),
        )

    def _record(self, command: CommandKnowledge) -> dict[str, Any]:
        text = build_embedding_text(command)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        reference = command.document_reference
        metadata = {
            "command": command.command_name,
            "command_name_cn": command.command_name_cn,
            "opcode": command.opcode,
            "chip_name": command.chip_name,
            "category": command.category,
            "page": int(reference.detail_page_start or reference.index_page),
            "section": reference.detail_section,
            "content_hash": content_hash,
            "embedding_model": self.provider.model_id,
            "embedding_dimensions": self.provider.dimensions,
        }
        return {
            "command_id": command.command_id,
            "embedding_text": text,
            "content_hash": content_hash,
            "metadata": metadata,
        }

    def _save_manifest(self, records: list[dict[str, Any]]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "embedding_model": self.provider.model_id,
            "dimensions": self.provider.dimensions,
            "records": records,
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.manifest_path.parent,
            prefix=f".{self.manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(serialized)
            temp_name = handle.name
        os.replace(temp_name, self.manifest_path)


def create_chroma_store(
    persist_path: str | Path,
    collection_name: str,
    provider: EmbeddingProvider,
) -> ChromaCommandStore:
    return ChromaCommandStore(
        persist_path=persist_path,
        collection_name=collection_name,
        embedding_model=provider.model_id,
        dimensions=provider.dimensions,
    )
