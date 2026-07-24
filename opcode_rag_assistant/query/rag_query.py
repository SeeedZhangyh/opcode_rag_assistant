from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from opcode_rag_assistant.database.command_schema import (
    CommandKnowledge,
    CommandKnowledgeDatabase,
    DocumentReference,
    Parameter,
)
from opcode_rag_assistant.embedding.providers import EmbeddingProvider
from opcode_rag_assistant.extractor.glm_client import (
    GLMClient,
    GLMResponseError,
)
from opcode_rag_assistant.vector.chroma_store import SearchHit


class SearchStore(Protocol):
    def query(
        self,
        embedding: list[float],
        top_k: int,
        chip_name: str | None = None,
    ) -> list[SearchHit]: ...


@dataclass(frozen=True, slots=True)
class QueryResult:
    question: str
    answer: str
    selected_command_id: str | None
    candidates: list[SearchHit]
    clarification_chips: tuple[str, ...] = ()
    clarification_command_ids: tuple[str, ...] = ()


ANSWER_SYSTEM_PROMPT = """你是芯片 SPI 专家。你的任务只是在候选命令中选择最能回答用户问题的一条。
不得创建候选列表中不存在的 Command 或 Opcode。
必须严格区分“执行/进入某个工作模式”和“配置该模式的参数”。例如，用户要求进入或启动 Tx
模式时，只能选择真正激活 Tx 的命令，不能选择仅配置发射功率、斜坡时间或其他 Tx 参数的命令。
如果候选证据不足，answer_found 必须为 false。
只输出 JSON，不要输出解释。"""

SEARCH_REWRITE_SYSTEM_PROMPT = """你是芯片命令检索分析器。
请理解用户真正想完成的芯片操作，并将口语、缩写和中英文混合表达改写为适合检索 Programming Guide 的短语。
只做语义归一化和同义表达扩展，不得猜测用户没有提供的 Command、Opcode、寄存器值或芯片型号。
必须保留“进入/启动工作模式”和“配置模式参数”的区别，不得把“进入 Tx 模式”改写为
“设置 Tx 功率或发射参数”。
例如：“一直发 cw”可以归一化为“连续波发射 CW”，“读 fifo”可以归一化为“读取接收缓冲区 RX FIFO”。
只输出 JSON，不要回答用户问题。"""

ProgressCallback = Callable[[str], None]


class RAGQueryEngine:
    def __init__(
        self,
        knowledge_path: str | Path | Iterable[str | Path],
        embedding_provider: EmbeddingProvider,
        store: SearchStore,
        glm_client: GLMClient,
        top_k: int = 5,
        max_distance: float | None = None,
        ambiguity_distance_margin: float = 0.06,
    ) -> None:
        knowledge_paths = (
            [Path(knowledge_path)]
            if isinstance(knowledge_path, (str, Path))
            else [Path(path) for path in knowledge_path]
        )
        if not knowledge_paths:
            raise FileNotFoundError("No chip knowledge databases were found")
        commands_by_id: dict[str, CommandKnowledge] = {}
        for path in knowledge_paths:
            database = CommandKnowledgeDatabase.load(path)
            for command in database.commands:
                commands_by_id[command.command_id] = command
        self.database = CommandKnowledgeDatabase(
            commands=list(commands_by_id.values()),
            phase="multi_chip_query",
        )
        self.by_id = {
            command.command_id: command for command in self.database.commands
        }
        self.embedding_provider = embedding_provider
        self.store = store
        self.glm_client = glm_client
        self.top_k = max(top_k, 1)
        self.max_distance = max_distance
        self.ambiguity_distance_margin = max(
            float(ambiguity_distance_margin),
            0.0,
        )

    def ask(
        self,
        question: str,
        progress: ProgressCallback | None = None,
        previous_result: QueryResult | None = None,
    ) -> QueryResult:
        question = " ".join(question.split())
        if not question:
            raise ValueError("Question cannot be empty")
        self._notify(progress, "正在理解你的问题")
        clarified_command = self._command_from_previous_clarification(
            question,
            previous_result,
        )
        if clarified_command is not None:
            self._notify(progress, "已从上一轮候选中确认对应芯片命令")
            return QueryResult(
                question=question,
                answer=self._format_answer(clarified_command),
                selected_command_id=clarified_command.command_id,
                candidates=(
                    previous_result.candidates
                    if previous_result is not None
                    else []
                ),
            )
        resolved_question = self._resolve_chip_follow_up(
            question,
            previous_result,
        )
        if resolved_question != question:
            question = resolved_question
            self._notify(progress, "已识别你选择的芯片，正在继续上一问题")

        basic_answer = self._answer_basic_question(question)
        if basic_answer is not None:
            self._notify(progress, "正在读取知识库概况")
            return QueryResult(
                question=question,
                answer=basic_answer,
                selected_command_id=None,
                candidates=[],
            )

        chip_opcode_conflict = self._bare_chip_opcode_conflict(question)
        if chip_opcode_conflict is not None:
            chip, opcode = chip_opcode_conflict
            self._notify(progress, "检测到型号与 Opcode 可能重合，正在请求确认")
            return QueryResult(
                question=question,
                answer=(
                    f"“{chip.removeprefix('LR')}”既可能表示芯片 {chip}，"
                    f"也可能表示 Opcode {opcode}。"
                    f"如果指 Opcode，请输入“{opcode}”；"
                    f"如果指芯片，请补充完整意图，例如“{chip} 的校准命令”。"
                ),
                selected_command_id=None,
                candidates=[],
            )

        requested_chips = self._requested_chip_names(question)
        unsupported = [
            chip for chip in requested_chips if chip not in self.supported_chips
        ]
        if unsupported:
            self._notify(progress, "正在核对已学习的芯片手册")
            return QueryResult(
                question=question,
                answer=self._unsupported_chip_answer(unsupported[0]),
                selected_command_id=None,
                candidates=[],
            )
        chip_filter = set(requested_chips)

        exact_commands = self._find_exact_commands(question, chip_filter)
        if not exact_commands:
            exact_commands = self._find_operation_intent_commands(
                question,
                chip_filter,
            )
        if exact_commands:
            self._notify(progress, "已识别精确信息，正在匹配命令")
            return QueryResult(
                question=question,
                answer=self._format_exact_matches(exact_commands),
                selected_command_id=(
                    exact_commands[0].command_id
                    if len(exact_commands) == 1
                    else None
                ),
                candidates=[],
                clarification_chips=(
                    tuple(
                        sorted(
                            {
                                command.chip_name.upper()
                                for command in exact_commands
                            }
                        )
                    )
                    if len(exact_commands) > 1
                    else ()
                ),
                clarification_command_ids=(
                    tuple(
                        command.command_id
                        for command in exact_commands
                    )
                    if len(exact_commands) > 1
                    else ()
                ),
            )
        if len(chip_filter) > 1:
            self._notify(progress, "检测到多个芯片，正在准备澄清")
            return QueryResult(
                question=question,
                answer=(
                    "你在问题里提到了多个芯片："
                    + "、".join(sorted(chip_filter))
                    + "。请先指定其中一个，我会按对应手册精确检索。"
                ),
                selected_command_id=None,
                candidates=[],
                clarification_chips=tuple(sorted(chip_filter)),
            )

        self._notify(progress, "正在提炼检索关键词")
        search_query = self._rewrite_for_search(question)
        selected_chip = next(iter(chip_filter), None)
        scope = selected_chip or "全部已学习芯片"
        self._notify(progress, f"正在检索 {scope} 命令知识库")
        embedding = self.embedding_provider.embed_query(search_query)
        hits = self.store.query(
            embedding,
            self.top_k,
            chip_name=selected_chip,
        )
        hits = self._lexical_rerank(question, hits)
        hits = hits[: self.top_k]
        if not hits or (
            self.max_distance is not None
            and hits[0].distance > self.max_distance
        ):
            self._notify(progress, "没有发现可靠匹配，正在整理建议")
            return QueryResult(
                question=question,
                answer=self._not_found_answer(),
                selected_command_id=None,
                candidates=hits,
            )

        if selected_chip is None:
            ambiguous_commands = self._semantic_ambiguity_candidates(hits)
            if len(ambiguous_commands) > 1:
                self._notify(
                    progress,
                    "检测到多个芯片匹配，正在准备澄清",
                )
                return QueryResult(
                    question=question,
                    answer=self._format_semantic_ambiguity(
                        ambiguous_commands
                    ),
                    selected_command_id=None,
                    candidates=hits,
                    clarification_chips=tuple(
                        sorted(
                            {
                                command.chip_name.upper()
                                for command in ambiguous_commands
                            }
                        )
                    ),
                    clarification_command_ids=tuple(
                        command.command_id
                        for command in ambiguous_commands
                    ),
                )

        candidates = [
            self.by_id[hit.command_id]
            for hit in hits
            if hit.command_id in self.by_id
        ]
        if not candidates:
            self._notify(progress, "候选缺少知识记录，正在整理建议")
            return QueryResult(
                question=question,
                answer=self._not_found_answer(),
                selected_command_id=None,
                candidates=hits,
            )
        self._notify(
            progress,
            "已找到候选命令，正在核对手册依据",
        )
        selection = self._select_with_glm(question, candidates)
        if not selection.get("answer_found"):
            self._notify(progress, "候选依据不足，正在整理建议")
            return QueryResult(
                question=question,
                answer=self._not_found_answer(),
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
                f"AI model selected a command outside retrieved candidates: "
                f"{command_id!r}"
            )
        if selection.get("command_name") != command.command_name:
            raise GLMResponseError(
                "AI model attempted to change selected Command name"
            )
        if selection.get("opcode") != command.opcode:
            raise GLMResponseError(
                "AI model attempted to change selected Opcode"
            )
        self._notify(progress, "命令已确认，正在整理回答")
        return QueryResult(
            question=question,
            answer=self._format_answer(command),
            selected_command_id=command.command_id,
            candidates=hits,
        )

    @staticmethod
    def _notify(
        progress: ProgressCallback | None, message: str
    ) -> None:
        if progress is not None:
            progress(message)

    def _rewrite_for_search(self, question: str) -> str:
        expected = {
            "normalized_query": "忠实保留用户意图的简短检索表达",
            "keywords": ["2 到 6 个中英文检索词或缩写"],
        }
        prompt = (
            f"question={json.dumps(question, ensure_ascii=False)}\n"
            f"output_schema={json.dumps(expected, ensure_ascii=False)}"
        )
        try:
            result = self.glm_client.complete_json(
                SEARCH_REWRITE_SYSTEM_PROMPT,
                prompt,
            )
        except (RuntimeError, ValueError):
            return question

        normalized = result.get("normalized_query")
        normalized = (
            " ".join(normalized.split())[:240]
            if isinstance(normalized, str)
            else ""
        )
        raw_keywords = result.get("keywords")
        keywords = (
            [
                " ".join(keyword.split())[:80]
                for keyword in raw_keywords[:8]
                if isinstance(keyword, str) and keyword.strip()
            ]
            if isinstance(raw_keywords, list)
            else []
        )
        parts = [question]
        if normalized and normalized.casefold() != question.casefold():
            parts.append(f"归一化意图: {normalized}")
        if keywords:
            parts.append("检索关键词: " + " ".join(keywords))
        return "\n".join(parts)

    def _semantic_ambiguity_candidates(
        self, hits: list[SearchHit]
    ) -> list[CommandKnowledge]:
        if not hits:
            return []
        distance_limit = (
            hits[0].distance + self.ambiguity_distance_margin
        )
        by_chip: dict[str, CommandKnowledge] = {}
        for hit in hits:
            if hit.distance > distance_limit:
                continue
            command = self.by_id.get(hit.command_id)
            if command is None:
                continue
            by_chip.setdefault(command.chip_name.upper(), command)
        return [by_chip[chip] for chip in sorted(by_chip)]

    @staticmethod
    def _format_semantic_ambiguity(
        commands: list[CommandKnowledge],
    ) -> str:
        entries = [
            f"- {command.chip_name}: {command.command_name} "
            f"({command.opcode})"
            for command in commands
        ]
        return (
            "这个问题在多个芯片手册中都有相近命令。"
            "请在问题里带上芯片型号，我就能按对应手册精确回答：\n"
            + "\n".join(entries)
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
        answer = (
            f"芯片:\n{command.chip_name}\n\n"
            f"Command:\n{command.command_name}\n\n"
            f"Opcode:\n{command.opcode}\n\n"
            f"功能:\n{description}\n\n"
            f"参数:\n{parameters}\n\n"
            f"PDF章节:\n{pdf_reference}"
        )
        related = command.relations.get("related_commands", [])
        if related:
            answer += (
                "\n\n小提示：还可以继续问我相关命令 "
                + "、".join(related[:3])
                + "。"
            )
        else:
            concepts = command.relations.get("related_concepts", [])
            if concepts:
                answer += (
                    "\n\n小提示：这条命令还涉及 "
                    + "、".join(concepts[:3])
                    + "，也可以继续问我。"
                )
            else:
                answer += (
                    f"\n\n小提示：以上内容来自 {command.chip_name} "
                    "本地知识库；手册没有依据的内容我不会猜测。"
                )
        return answer

    @property
    def supported_chips(self) -> list[str]:
        return sorted(
            {command.chip_name.upper() for command in self.database.commands}
        )

    def _answer_basic_question(self, question: str) -> str | None:
        normalized = re.sub(r"\s+", "", question).casefold()
        requested_chips = self._requested_chip_names(question)
        if re.fullmatch(
            r"(?:你好+呀?|您好呀?|嗨+|hi|hello|在吗)[!！?？。,.，]*",
            normalized,
        ):
            return (
                "你好呀，我在呢！我是 Opcode RAG Assistant。"
                "你可以直接告诉我芯片功能、Command 或 Opcode，"
                "我来帮你查手册。"
            )
        if normalized in {"谢谢", "感谢", "thankyou", "thanks"}:
            return "不客气！能帮你把芯片命令查清楚，我也很开心。"
        if normalized in {"你是谁", "介绍一下自己", "自我介绍"}:
            return (
                "我是 Opcode RAG Assistant，一个基于芯片手册知识库和 "
                "可配置 AI 模型的命令查询助手。我的回答会尽量附上芯片、"
                "Opcode、参数和 PDF 位置。"
            )
        capabilities = (
            "能做什么",
            "能做些什么",
            "可以做什么",
            "可以做些什么",
            "会做什么",
            "怎么用",
            "使用帮助",
            "help",
        )
        if any(term in normalized for term in capabilities):
            return (
                "当然可以！我是 Opcode RAG Assistant，主要能帮你：\n"
                "1. 根据中文功能查 Command 和 Opcode；\n"
                "2. 根据 Opcode 反查命令；\n"
                "3. 解释 Command 的功能、参数和 PDF 位置；\n"
                "4. 告诉你当前支持的芯片和已学习的命令数量。\n\n"
                "试试问我：“LR1110 的 0x020E 是什么命令？”"
            )

        support_words = any(
            term in normalized
            for term in (
                "支持",
                "查询",
                "能查",
                "可以查",
                "学过",
                "学习了",
                "收录",
                "覆盖",
            )
        )
        chip_scope_words = any(
            term in normalized
            for term in ("芯片", "型号", "产品", "手册", "知识库")
        )
        scope_question_words = any(
            term in normalized
            for term in (
                "哪些",
                "那些",
                "什么",
                "哪种",
                "那种",
                "几种",
                "哪款",
                "那款",
                "几款",
                "几个",
                "范围",
                "目前",
                "现在",
            )
        )
        support_intent = (
            any(
                term in normalized
                for term in (
                    "有哪些芯片",
                    "哪些芯片",
                    "那些芯片",
                    "什么芯片",
                    "支持芯片",
                    "支持的芯片",
                    "哪些型号",
                    "芯片型号",
                )
            )
            or (bool(requested_chips) and support_words)
            or (chip_scope_words and support_words and scope_question_words)
        )
        count_intent = any(
            term in normalized
            for term in (
                "多少条",
                "多少个",
                "多少命令",
                "命令数量",
                "命令总数",
                "统计",
            )
        )
        if not support_intent and not count_intent:
            return None

        counts = Counter(
            command.chip_name.upper() for command in self.database.commands
        )
        unsupported = [
            chip for chip in requested_chips if chip not in counts
        ]
        if unsupported:
            return self._unsupported_chip_answer(unsupported[0])
        if requested_chips:
            chip = requested_chips[0]
            return (
                f"支持的！我目前已经学习了 {chip} 的 "
                f"{counts[chip]} 条命令，可以查询功能、Command、Opcode、"
                "参数和 PDF 位置。"
            )
        summary = "，".join(
            f"{chip}（{counts[chip]} 条命令）" for chip in sorted(counts)
        )
        return f"我目前支持：{summary}。后续导入新芯片手册后会自动加入这里。"

    def _command_from_previous_clarification(
        self,
        question: str,
        previous_result: QueryResult | None,
    ) -> CommandKnowledge | None:
        if previous_result is None:
            return None
        command_ids = tuple(
            getattr(previous_result, "clarification_command_ids", ())
        )
        if not command_ids:
            return None
        requested_chips = self._requested_chip_names(question)
        if (
            len(requested_chips) != 1
            or not self._is_chip_selection_only(
                question,
                requested_chips[0],
            )
        ):
            return None
        matching_commands = [
            command
            for command_id in command_ids
            if (command := self.by_id.get(command_id)) is not None
            and command.chip_name.upper() == requested_chips[0]
        ]
        return matching_commands[0] if len(matching_commands) == 1 else None

    def _resolve_chip_follow_up(
        self,
        question: str,
        previous_result: QueryResult | None,
    ) -> str:
        if previous_result is None:
            return question
        pending_chips = tuple(
            getattr(previous_result, "clarification_chips", ())
        )
        if not pending_chips:
            return question
        requested_chips = self._requested_chip_names(question)
        if (
            len(requested_chips) != 1
            or requested_chips[0] not in pending_chips
            or not self._is_chip_selection_only(
                question,
                requested_chips[0],
            )
        ):
            return question
        return f"{requested_chips[0]} {previous_result.question}"

    @staticmethod
    def _is_chip_selection_only(question: str, chip: str) -> bool:
        if len(question) > 32:
            return False
        digits = "".join(re.findall(r"\d+", chip))
        if not digits:
            return False
        remainder = re.sub(
            rf"(?i)(?<![a-z0-9])(?:lr|lora|sx)?\s*[-_]?\s*"
            rf"{re.escape(digits)}(?![a-z0-9])",
            "",
            question,
        )
        remainder = re.sub(r"[\s,，。！？?、:：;；_\-]+", "", remainder)
        filler_phrases = (
            "我说的是",
            "指的是",
            "说的是",
            "选择",
            "就是",
            "芯片型号",
            "芯片",
            "型号",
            "这款",
            "那款",
            "这个",
            "那个",
            "请查",
            "查询",
            "选",
            "在",
            "中",
            "里",
            "上",
            "的",
        )
        for phrase in filler_phrases:
            remainder = remainder.replace(phrase, "")
        return not remainder

    def _bare_chip_opcode_conflict(
        self,
        question: str,
    ) -> tuple[str, str] | None:
        if re.search(r"(?i)(?:lr|lora|sx)\s*[-_]?\s*\d+", question):
            return None
        normalized = re.sub(r"\s+", "", question).casefold()
        reverse_lookup_terms = (
            "什么命令",
            "哪个命令",
            "哪条命令",
            "什么指令",
            "哪个指令",
            "opcode",
            "操作码",
        )
        if not any(term in normalized for term in reverse_lookup_terms):
            return None
        for chip in self.supported_chips:
            digits = "".join(re.findall(r"\d+", chip))
            if len(digits) != 4:
                continue
            if not re.search(
                rf"(?i)(?<![a-z0-9]){re.escape(digits)}"
                rf"(?![a-z0-9])",
                question,
            ):
                continue
            opcode = f"0x{digits.upper()}"
            if any(
                command.opcode.upper() == opcode.upper()
                for command in self.database.commands
            ):
                return chip, opcode
        return None

    def _requested_chip_names(self, question: str) -> list[str]:
        supported_aliases: dict[str, str] = {}
        digit_aliases: dict[str, str] = {}
        for chip in self.supported_chips:
            normalized = re.sub(r"[^a-z0-9]", "", chip.casefold())
            supported_aliases[normalized] = chip
            digits = "".join(re.findall(r"\d+", normalized))
            if digits:
                supported_aliases[f"lora{digits}"] = chip
                digit_aliases[digits] = chip

        normalized_question = re.sub(
            r"[^a-z0-9]", "", question.casefold()
        )
        found: list[str] = []
        for alias, chip in supported_aliases.items():
            if alias and alias in normalized_question and chip not in found:
                found.append(chip)

        for digits, chip in digit_aliases.items():
            if re.search(
                rf"(?i)(?<![a-z0-9]){re.escape(digits)}"
                rf"(?![a-z0-9])",
                question,
            ) and chip not in found:
                found.append(chip)

        for match in re.finditer(
            r"(?i)(?<![a-z0-9])(?P<prefix>lr|lora|sx)\s*[-_]?\s*"
            r"(?P<digits>\d{3,5})"
            r"(?![a-z0-9])",
            question,
        ):
            prefix = match.group("prefix").casefold()
            family = "SX" if prefix == "sx" else "LR"
            chip = f"{family}{match.group('digits')}"
            if chip not in found:
                found.append(chip)
        return found

    def _find_exact_commands(
        self, question: str, chip_filter: set[str]
    ) -> list[CommandKnowledge]:
        opcodes = {
            opcode.upper()
            for opcode in re.findall(
                r"(?i)(?<![0-9a-f])0x[0-9a-f]{2}(?:[0-9a-f]{2})?"
                r"(?![0-9a-f])",
                question,
            )
        }
        commands = [
            command
            for command in self.database.commands
            if not chip_filter or command.chip_name.upper() in chip_filter
        ]
        if opcodes:
            return sorted(
                [
                    command
                    for command in commands
                    if command.opcode.upper() in opcodes
                ],
                key=lambda item: (item.chip_name, item.command_name),
            )

        lowered = question.casefold()
        exact_names = [
            command
            for command in commands
            if command.command_name.casefold() in lowered
        ]
        if not exact_names:
            return []
        longest = max(len(command.command_name) for command in exact_names)
        return sorted(
            [
                command
                for command in exact_names
                if len(command.command_name) == longest
            ],
            key=lambda item: (item.chip_name, item.command_name),
        )

    def _find_operation_intent_commands(
        self,
        question: str,
        chip_filter: set[str],
    ) -> list[CommandKnowledge]:
        """Resolve explicit mode transitions before semantic retrieval.

        Commands such as SetTx and SetTxParams are intentionally close in
        natural-language and embedding space, but they are not interchangeable.
        An explicit request to enter Tx mode must select the command that
        activates Tx, never the command that only configures PA parameters.
        """
        if not self._is_tx_mode_activation_question(question):
            return []
        return sorted(
            [
                command
                for command in self.database.commands
                if command.command_name.casefold() == "settx"
                and (
                    not chip_filter
                    or command.chip_name.upper() in chip_filter
                )
            ],
            key=lambda item: (item.chip_name, item.command_name),
        )

    @staticmethod
    def _is_tx_mode_activation_question(question: str) -> bool:
        normalized = re.sub(r"\s+", "", question).casefold()
        parameter_terms = (
            "发射功率",
            "发送功率",
            "发射参数",
            "发送参数",
            "tx参数",
            "tx功率",
            "txpower",
            "ramp",
            "斜坡",
            "pa参数",
        )
        if any(term in normalized for term in parameter_terms):
            return False

        targets = ("发射模式", "发送模式", "tx模式", "txmode")
        transition_terms = (
            "设置",
            "设置为",
            "设为",
            "置为",
            "置于",
            "进入",
            "切换到",
            "切换为",
            "启动",
            "开启",
            "开始",
        )
        if any(target in normalized for target in targets) and any(
            term in normalized for term in transition_terms
        ):
            return True

        if re.search(
            r"(?:设置|设|置).{0,12}(?:为|成|到|于)"
            r"(?:发射|发送|tx)(?:模式)?",
            normalized,
        ):
            return True

        if re.search(
            r"(?:进入|切换到|切换为|启动|开启|开始).{0,12}"
            r"(?:发射|发送|tx)(?:模式)?",
            normalized,
        ):
            return True

        return bool(
            re.search(
                r"\b(?:enter|switch(?:to)?|set(?:to)?|put(?:into)?|start)"
                r"(?:the)?(?:radio)?(?:in|to)?tx(?:mode)?\b",
                normalized,
            )
        )

    def _format_exact_matches(
        self, commands: list[CommandKnowledge]
    ) -> str:
        if len(commands) == 1:
            return self._format_answer(commands[0])
        header = (
            "我找到了多个芯片中的匹配命令，请在问题中带上芯片型号，"
            "我就能进一步精确回答："
        )
        entries = [
            f"- {command.chip_name}: {command.command_name} "
            f"({command.opcode})"
            for command in commands
        ]
        return header + "\n" + "\n".join(entries)

    def _unsupported_chip_answer(self, chip: str) -> str:
        supported = "、".join(self.supported_chips)
        return (
            f"我目前还没有学习到 {chip} 的命令手册呢。"
            f"现在可以查询的芯片是：{supported}。"
            "导入并完成该芯片的知识提取与索引后，我就能回答啦。"
        )

    @staticmethod
    def _not_found_answer() -> str:
        return (
            "这条我暂时还没有从已学习的芯片手册中找到可靠答案呢。"
            "你可以换一种说法，或带上芯片型号、Command 名称、"
            "Opcode 后再试试。"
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
