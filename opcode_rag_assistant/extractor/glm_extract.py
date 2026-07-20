from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from opcode_rag_assistant.database.command_schema import (
    CommandKnowledge,
    CommandKnowledgeDatabase,
    DocumentReference,
    Parameter,
)
from opcode_rag_assistant.extractor.glm_client import (
    GLMClient,
    GLMResponseError,
)


SYSTEM_PROMPT = """你是严谨的嵌入式芯片与 SPI 命令专家。
你只能根据提供的 PDF 原文生成结构化知识，不得使用常识补写原文没有的信息。
必须保留英文 Command 名称和 Opcode，二者逐字返回，不得改写。
中文名称应简洁准确；关键词用于中文语义检索，避免同义词堆砌。
输入/输出参数必须能在原文或表格中找到依据。
无法确认的字段使用空字符串或空数组。只输出 JSON。"""


@dataclass(frozen=True, slots=True)
class EnrichmentSummary:
    processed: int
    skipped: int
    failed: int
    knowledge_path: str


class CommandEnricher:
    def __init__(
        self,
        client: GLMClient,
        knowledge_path: str | Path,
        raw_document_path: str | Path,
    ) -> None:
        self.client = client
        self.generated_by = str(
            getattr(client, "attribution", "GLM5.2")
        )
        self.knowledge_path = Path(knowledge_path)
        self.raw_document_path = Path(raw_document_path)
        self.database = CommandKnowledgeDatabase.load(self.knowledge_path)
        self.raw_document = json.loads(
            self.raw_document_path.read_text(encoding="utf-8")
        )
        self._pages = {
            int(item["page"]): item.get("content", "")
            for item in self.raw_document.get("documents", [])
        }

    def enrich_all(
        self,
        command_names: Iterable[str] | None = None,
        limit: int | None = None,
        force: bool = False,
        continue_on_error: bool = False,
    ) -> EnrichmentSummary:
        selected = set(command_names or [])
        processed = skipped = failed = 0
        for command in self.database.commands:
            if selected and command.command_name not in selected:
                continue
            if command.generated_by and not force:
                skipped += 1
                continue
            if limit is not None and processed >= limit:
                break
            try:
                self.enrich_one(command)
            except Exception:
                failed += 1
                if not continue_on_error:
                    raise
                continue
            processed += 1
            self.database.phase = "phase2_ai_enrichment"
            self.database.save(self.knowledge_path, merge=False)
        return EnrichmentSummary(
            processed=processed,
            skipped=skipped,
            failed=failed,
            knowledge_path=str(self.knowledge_path.resolve()),
        )

    def enrich_one(self, command: CommandKnowledge) -> None:
        evidence_pages = self._evidence_pages(command)
        prompt = self._build_prompt(command, evidence_pages)
        result = self.client.complete_json(SYSTEM_PROMPT, prompt)
        self._validate_identity(command, result)
        self._apply_generated_fields(command, result, evidence_pages)
        command.validate()

    def _evidence_pages(self, command: CommandKnowledge) -> dict[int, str]:
        reference = command.document_reference
        page_numbers: list[int] = []
        if isinstance(reference, DocumentReference):
            if reference.detail_page_start:
                page_numbers.extend(
                    range(
                        reference.detail_page_start,
                        reference.detail_page_end + 1,
                    )
                )
            page_numbers.append(reference.index_page)
        for page, content in self._pages.items():
            if command.command_name in content:
                page_numbers.append(page)
        unique = []
        for page in page_numbers:
            if page not in unique and page in self._pages:
                unique.append(page)
        return {
            page: self._trim_context(self._pages[page], command.command_name)
            for page in unique[:5]
        }

    @staticmethod
    def _trim_context(text: str, command_name: str, max_chars: int = 7000) -> str:
        if len(text) <= max_chars:
            return text
        position = text.find(command_name)
        if position < 0:
            return text[:max_chars]
        start = max(0, position - max_chars // 3)
        return text[start : start + max_chars]

    @staticmethod
    def _build_prompt(
        command: CommandKnowledge,
        evidence_pages: dict[int, str],
    ) -> str:
        source = {
            "chip_name": command.chip_name,
            "vendor": command.vendor,
            "command_id": command.command_id,
            "command_name": command.command_name,
            "opcode": command.opcode,
            "category": command.category,
            "description_en": command.description_en,
            "parameters": {
                direction: [
                    {
                        "name": item.name if isinstance(item, Parameter) else item["name"],
                        "raw": item.raw if isinstance(item, Parameter) else item["raw"],
                    }
                    for item in command.parameters.get(direction, [])
                ]
                for direction in ("input", "output")
            },
            "document_reference": (
                command.document_reference.__dict__
                if hasattr(command.document_reference, "__dict__")
                else {
                    field: getattr(command.document_reference, field)
                    for field in (
                        "index_page",
                        "detail_section",
                        "detail_page_start",
                        "detail_page_end",
                        "page_numbering",
                        "pdf_file",
                    )
                }
            ),
            "pdf_evidence": [
                {"page": page, "content": content}
                for page, content in evidence_pages.items()
            ],
        }
        expected = {
            "command_id": command.command_id,
            "command_name": command.command_name,
            "opcode": command.opcode,
            "command_name_cn": "准确、简洁的中文名称",
            "description_cn": "严格依据英文原文的中文功能描述",
            "keywords": ["3至8个中文检索关键词"],
            "input_parameters": [{"name": "参数名", "raw": "原文表达"}],
            "output_parameters": [{"name": "参数名", "raw": "原文表达"}],
            "detail_section": "原文中的章节号；无法确认则为空",
            "detail_page_start": 0,
            "detail_page_end": 0,
            "related_commands": [],
            "related_concepts": [],
        }
        return (
            "根据 source 生成 expected_output 结构。Opcode 不得修改。"
            "页码使用 PDF 1-based；章节和页码只能从 pdf_evidence 中选择。\n"
            f"source={json.dumps(source, ensure_ascii=False)}\n"
            f"expected_output={json.dumps(expected, ensure_ascii=False)}"
        )

    @staticmethod
    def _validate_identity(
        command: CommandKnowledge, result: dict[str, Any]
    ) -> None:
        checks = {
            "command_id": command.command_id,
            "command_name": command.command_name,
            "opcode": command.opcode,
        }
        for field, expected in checks.items():
            if result.get(field) != expected:
                raise GLMResponseError(
                    f"AI model attempted to change {field}: "
                    f"{result.get(field)!r} != {expected!r}"
                )

    def _apply_generated_fields(
        self,
        command: CommandKnowledge,
        result: dict[str, Any],
        evidence_pages: dict[int, str],
    ) -> None:
        command.command_name_cn = self._clean_text(result.get("command_name_cn"))
        command.description_cn = self._clean_text(result.get("description_cn"))
        forbidden_keywords = {
            command.vendor.casefold(),
            command.chip_name.casefold(),
            command.command_name.casefold(),
            command.opcode.casefold(),
        }
        command.keywords = [
            keyword
            for keyword in self._clean_string_list(
                result.get("keywords"), limit=12
            )
            if keyword.casefold() not in forbidden_keywords
        ]
        command.parameters["input"], input_added = self._merge_parameters(
            command.parameters.get("input", []),
            result.get("input_parameters"),
            self.generated_by,
        )
        command.parameters["output"], output_added = self._merge_parameters(
            command.parameters.get("output", []),
            result.get("output_parameters"),
            self.generated_by,
        )
        known_commands = {
            item.command_name for item in self.database.commands
        }
        command.relations = {
            "related_commands": [
                name
                for name in self._clean_string_list(
                    result.get("related_commands"), limit=20
                )
                if name in known_commands
            ],
            "related_concepts": self._clean_string_list(
                result.get("related_concepts"), limit=20
            ),
        }
        reference_added = self._apply_reference_if_grounded(
            command, result, evidence_pages
        )
        command.generated_by = self.generated_by
        for field in (
            "command_name_cn",
            "description_cn",
            "keywords",
            "relations",
        ):
            command.field_provenance[field] = self.generated_by
        if input_added:
            command.field_provenance["parameters.input"] = self.generated_by
        if output_added:
            command.field_provenance["parameters.output"] = self.generated_by
        if reference_added:
            command.field_provenance[
                "document_reference.detail"
            ] = self.generated_by

    @staticmethod
    def _clean_text(value: Any) -> str:
        return " ".join(value.split()) if isinstance(value, str) else ""

    @classmethod
    def _clean_string_list(cls, value: Any, limit: int) -> list[str]:
        if not isinstance(value, list):
            return []
        cleaned: list[str] = []
        for item in value:
            text = cls._clean_text(item)
            if text and text not in cleaned:
                cleaned.append(text)
        return cleaned[:limit]

    @classmethod
    def _merge_parameters(
        cls,
        existing: list[Parameter | dict[str, str]],
        generated: Any,
        generated_by: str,
    ) -> tuple[list[Parameter], bool]:
        merged: list[Parameter] = [
            item if isinstance(item, Parameter) else Parameter.from_dict(item)
            for item in existing
        ]
        existing_names = {item.name for item in merged}
        added = False
        if not isinstance(generated, list):
            return merged, added
        for item in generated:
            if not isinstance(item, dict):
                continue
            name = cls._clean_text(item.get("name"))
            raw = cls._clean_text(item.get("raw"))
            if not name or name in existing_names:
                continue
            merged.append(
                Parameter(
                    name=name,
                    raw=raw or name,
                    generated_by=generated_by,
                )
            )
            existing_names.add(name)
            added = True
        return merged, added

    def _apply_reference_if_grounded(
        self,
        command: CommandKnowledge,
        result: dict[str, Any],
        evidence_pages: dict[int, str],
    ) -> bool:
        section = self._clean_text(result.get("detail_section"))
        try:
            page_start = int(result.get("detail_page_start") or 0)
            page_end = int(result.get("detail_page_end") or page_start)
        except (TypeError, ValueError):
            return False
        if not section or not re.fullmatch(r"\d+(?:\.\d+)+", section):
            return False
        if page_start not in evidence_pages or page_end not in evidence_pages:
            return False
        evidence = "\n".join(
            evidence_pages[page] for page in range(page_start, page_end + 1)
            if page in evidence_pages
        )
        if section not in evidence or command.command_name not in evidence:
            return False
        reference = command.document_reference
        if isinstance(reference, DocumentReference):
            # Phase 1 deterministic references are immutable. GLM may only
            # fill a previously empty reference when the raw page grounds it.
            if reference.detail_section:
                return False
            reference.detail_section = section
            reference.detail_page_start = page_start
            reference.detail_page_end = page_end
            return True
        return False
