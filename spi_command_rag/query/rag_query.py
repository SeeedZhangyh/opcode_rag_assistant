from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from spi_command_rag.database.command_schema import (
    CommandKnowledge,
    CommandKnowledgeDatabase,
    DocumentReference,
    Parameter,
)
from spi_command_rag.embedding.providers import EmbeddingProvider
from spi_command_rag.extractor.glm_client import GLMClient, GLMResponseError
from spi_command_rag.vector.chroma_store import SearchHit


class SearchStore(Protocol):
    def query(self, embedding: list[float], top_k: int) -> list[SearchHit]: ...


@dataclass(frozen=True, slots=True)
class QueryResult:
    question: str
    answer: str
    selected_command_id: str | None
    candidates: list[SearchHit]


ANSWER_SYSTEM_PROMPT = """你是芯片 SPI 专家。你的任务只是在候选命令中选择最能回答用户问题的一条。
不得创建候选列表中不存在的 Command 或 Opcode。
如果候选证据不足，answer_found 必须为 false。
只输出 JSON，不要输出解释。"""


class RAGQueryEngine:
    def __init__(
        self,
        knowledge_path: str | Path,
        embedding_provider: EmbeddingProvider,
        store: SearchStore,
        glm_client: GLMClient,
        top_k: int = 5,
        max_distance: float | None = None,
    ) -> None:
        self.database = CommandKnowledgeDatabase.load(knowledge_path)
        self.by_id = {
            command.command_id: command for command in self.database.commands
        }
        self.embedding_provider = embedding_provider
        self.store = store
        self.glm_client = glm_client
        self.top_k = max(top_k, 1)
        self.max_distance = max_distance

    def ask(self, question: str) -> QueryResult:
        question = " ".join(question.split())
        if not question:
            raise ValueError("Question cannot be empty")
        embedding = self.embedding_provider.embed_query(question)
        hits = self.store.query(embedding, self.top_k)
        hits = self._lexical_rerank(question, hits)
        if not hits or (
            self.max_distance is not None
            and hits[0].distance > self.max_distance
        ):
            return QueryResult(
                question=question,
                answer="知识库没有找到可靠答案。",
                selected_command_id=None,
                candidates=hits,
            )

        candidates = [
            self.by_id[hit.command_id]
            for hit in hits
            if hit.command_id in self.by_id
        ]
        if not candidates:
            return QueryResult(
                question=question,
                answer="知识库没有找到可靠答案。",
                selected_command_id=None,
                candidates=hits,
            )
        selection = self._select_with_glm(question, candidates)
        if not selection.get("answer_found"):
            return QueryResult(
                question=question,
                answer="知识库没有找到可靠答案。",
                selected_command_id=None,
                candidates=hits,
            )
        command_id = selection.get("command_id")
        command = next(
            (item for item in candidates if item.command_id == command_id),
            None,
        )
        if command is None:
            raise GLMResponseError(
                f"GLM selected a command outside retrieved candidates: {command_id!r}"
            )
        if selection.get("command_name") != command.command_name:
            raise GLMResponseError("GLM attempted to change selected Command name")
        if selection.get("opcode") != command.opcode:
            raise GLMResponseError("GLM attempted to change selected Opcode")
        return QueryResult(
            question=question,
            answer=self._format_answer(command),
            selected_command_id=command.command_id,
            candidates=hits,
        )

    def _select_with_glm(
        self, question: str, candidates: list[CommandKnowledge]
    ) -> dict:
        candidate_payload = [
            {
                "command_id": command.command_id,
                "command_name": command.command_name,
                "command_name_cn": command.command_name_cn,
                "opcode": command.opcode,
                "category": command.category,
                "description_en": command.description_en,
                "description_cn": command.description_cn,
                "keywords": command.keywords,
                "input_parameters": self._parameter_names(command, "input"),
                "output_parameters": self._parameter_names(command, "output"),
            }
            for command in candidates
        ]
        expected = {
            "answer_found": True,
            "command_id": "必须来自 candidates",
            "command_name": "必须逐字复制",
            "opcode": "必须逐字复制",
        }
        prompt = (
            f"question={json.dumps(question, ensure_ascii=False)}\n"
            f"candidates={json.dumps(candidate_payload, ensure_ascii=False)}\n"
            f"output_schema={json.dumps(expected, ensure_ascii=False)}"
        )
        return self.glm_client.complete_json(ANSWER_SYSTEM_PROMPT, prompt)

    @staticmethod
    def _parameter_names(
        command: CommandKnowledge, direction: str
    ) -> list[str]:
        return [
            item.name if isinstance(item, Parameter) else str(item.get("name", ""))
            for item in command.parameters.get(direction, [])
        ]

    @staticmethod
    def _format_answer(command: CommandKnowledge) -> str:
        description = (
            command.description_cn
            or command.description_en
            or "知识库未提供功能描述"
        )
        inputs = RAGQueryEngine._parameter_names(command, "input")
        outputs = RAGQueryEngine._parameter_names(command, "output")
        parameter_parts = []
        if inputs:
            parameter_parts.append(f"输入: {', '.join(inputs)}")
        if outputs:
            parameter_parts.append(f"输出: {', '.join(outputs)}")
        parameters = "；".join(parameter_parts) or "无"
        reference = command.document_reference
        if isinstance(reference, DocumentReference):
            if reference.detail_section:
                section = reference.detail_section
                pages = (
                    str(reference.detail_page_start)
                    if reference.detail_page_start == reference.detail_page_end
                    else f"{reference.detail_page_start}-{reference.detail_page_end}"
                )
                pdf_reference = f"Section {section}, Page {pages}"
            else:
                pdf_reference = f"Command Index, Page {reference.index_page}"
        else:
            pdf_reference = "知识库未提供"
        return (
            f"Command:\n{command.command_name}\n\n"
            f"Opcode:\n{command.opcode}\n\n"
            f"功能:\n{description}\n\n"
            f"参数:\n{parameters}\n\n"
            f"PDF章节:\n{pdf_reference}"
        )

    @staticmethod
    def _lexical_rerank(
        question: str, hits: list[SearchHit]
    ) -> list[SearchHit]:
        normalized = re.sub(r"\s+", "", question).lower()

        def score(hit: SearchHit) -> tuple[int, float]:
            metadata = hit.metadata
            terms = [
                str(metadata.get("command", "")),
                str(metadata.get("command_name_cn", "")),
                str(metadata.get("opcode", "")),
            ]
            exact = any(
                term and re.sub(r"\s+", "", term).lower() in normalized
                for term in terms
            )
            return (0 if exact else 1, hit.distance)

        return sorted(hits, key=score)
