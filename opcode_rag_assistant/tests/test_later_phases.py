from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from opcode_rag_assistant.database.command_schema import (
    CommandKnowledgeDatabase,
    Parameter,
)
from opcode_rag_assistant.embedding.build_embedding import (
    EmbeddingIndexBuilder,
    build_embedding_text,
)
from opcode_rag_assistant.embedding.providers import HashTestEmbeddingProvider
from opcode_rag_assistant.extractor.glm_client import GLMResponseError
from opcode_rag_assistant.extractor.glm_extract import CommandEnricher
from opcode_rag_assistant.query.rag_query import RAGQueryEngine
from opcode_rag_assistant.vector.chroma_store import SearchHit


PROJECT_DIR = Path(__file__).resolve().parents[1]
LR1110_ROOT = PROJECT_DIR / "data" / "chips" / "lr1110"
KNOWLEDGE_PATH = LR1110_ROOT / "knowledge" / "commands.json"
PHASE1_KNOWLEDGE_PATH = (
    LR1110_ROOT
    / "knowledge"
    / "backups"
    / "commands_before_glm.json"
)
RAW_PATH = LR1110_ROOT / "raw" / "extracted.json"


class FakeGLM:
    def __init__(
        self,
        response: dict[str, Any],
        attribution: str | None = None,
    ) -> None:
        self.response = response
        self.calls = 0
        if attribution is not None:
            self.attribution = attribution

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.calls += 1
        return dict(self.response)


class SequenceGLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = iter(responses)
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.calls += 1
        return dict(next(self.responses))


class RecordingProvider:
    model_id = "recording-test"
    dimensions = 8

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.0] * self.dimensions


class FakeStore:
    def __init__(self) -> None:
        self.metadata: dict[str, dict[str, Any]] = {}
        self.documents: dict[str, str] = {}
        self.vectors: dict[str, list[float]] = {}
        self.hits: list[SearchHit] = []

    def existing_metadata(self) -> dict[str, dict[str, Any]]:
        return dict(self.metadata)

    def upsert(self, ids, documents, metadatas, embeddings) -> None:
        for command_id, document, metadata, vector in zip(
            ids, documents, metadatas, embeddings
        ):
            self.metadata[command_id] = metadata
            self.documents[command_id] = document
            self.vectors[command_id] = vector

    def delete(self, ids) -> None:
        for command_id in ids:
            self.metadata.pop(command_id, None)
            self.documents.pop(command_id, None)
            self.vectors.pop(command_id, None)

    def query(
        self, embedding, top_k, chip_name=None
    ) -> list[SearchHit]:
        hits = self.hits
        if chip_name:
            hits = [
                hit
                for hit in hits
                if str(hit.metadata.get("chip_name", "")).upper()
                == chip_name.upper()
            ]
        return hits[:top_k]


@unittest.skipUnless(
    KNOWLEDGE_PATH.is_file() and RAW_PATH.is_file(),
    "Phase 1 artifacts are required",
)
class LaterPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source_path = (
            PHASE1_KNOWLEDGE_PATH
            if PHASE1_KNOWLEDGE_PATH.is_file()
            else KNOWLEDGE_PATH
        )
        cls.source_db = CommandKnowledgeDatabase.load(source_path)
        cls.by_name = {
            command.command_name: command for command in cls.source_db.commands
        }

    def _temporary_database(self, names: list[str], directory: Path) -> Path:
        commands = [
            type(self.by_name[name]).from_dict(self.by_name[name].to_dict())
            for name in names
        ]
        path = directory / "commands.json"
        CommandKnowledgeDatabase(commands=commands).save(path, merge=False)
        return path

    def test_glm_enrichment_marks_generated_fields_and_preserves_opcode(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            knowledge = self._temporary_database(["ReadBuffer8"], directory)
            fake = FakeGLM(
                {
                    "command_id": "LR1110_CMD_010A",
                    "command_name": "ReadBuffer8",
                    "opcode": "0x010A",
                    "command_name_cn": "读取接收缓存",
                    "description_cn": "从无线电接收缓存指定偏移读取数据。",
                    "keywords": ["读取RX缓存", "读取FIFO", "读取接收数据"],
                    "input_parameters": [
                        {"name": "Offset", "raw": "Offset(7:0)"},
                        {"name": "Len", "raw": "Len(7:0)"},
                    ],
                    "output_parameters": [
                        {"name": "Data", "raw": "Data1...DataN"}
                    ],
                    "detail_section": "3.6.5",
                    "detail_page_start": 29,
                    "detail_page_end": 29,
                    "related_commands": ["ClearRxBuffer"],
                    "related_concepts": ["RX buffer"],
                }
            )
            enricher = CommandEnricher(fake, knowledge, RAW_PATH)
            summary = enricher.enrich_all()
            enriched = CommandKnowledgeDatabase.load(knowledge).commands[0]
            self.assertEqual(summary.processed, 1)
            self.assertEqual(enriched.opcode, "0x010A")
            self.assertEqual(enriched.command_name_cn, "读取接收缓存")
            self.assertEqual(enriched.generated_by, "GLM5.2")
            self.assertEqual(
                enriched.field_provenance["parameters.input"], "pdf_parser"
            )
            self.assertNotIn(
                "document_reference.detail", enriched.field_provenance
            )
            output = enriched.parameters["output"][0]
            self.assertIsInstance(output, Parameter)
            self.assertEqual(output.generated_by, "GLM5.2")

    def test_glm_cannot_modify_opcode(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            knowledge = self._temporary_database(["ReadBuffer8"], directory)
            fake = FakeGLM(
                {
                    "command_id": "LR1110_CMD_010A",
                    "command_name": "ReadBuffer8",
                    "opcode": "0xFFFF",
                }
            )
            enricher = CommandEnricher(fake, knowledge, RAW_PATH)
            with self.assertRaises(GLMResponseError):
                enricher.enrich_all()
            unchanged = CommandKnowledgeDatabase.load(knowledge).commands[0]
            self.assertEqual(unchanged.opcode, "0x010A")
            self.assertIsNone(unchanged.generated_by)

    def test_enrichment_records_the_configured_model_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            knowledge = self._temporary_database(["ReadBuffer8"], directory)
            fake = FakeGLM(
                {
                    "command_id": "LR1110_CMD_010A",
                    "command_name": "ReadBuffer8",
                    "opcode": "0x010A",
                    "command_name_cn": "读取接收缓存",
                    "description_cn": "读取无线电接收缓存。",
                    "keywords": ["读取RX缓存"],
                    "input_parameters": [],
                    "output_parameters": [],
                    "related_commands": [],
                    "related_concepts": [],
                },
                attribution="deepseek-v4-flash",
            )

            CommandEnricher(fake, knowledge, RAW_PATH).enrich_all()
            enriched = CommandKnowledgeDatabase.load(knowledge).commands[0]

            self.assertEqual(enriched.generated_by, "deepseek-v4-flash")
            self.assertEqual(
                enriched.field_provenance["command_name_cn"],
                "deepseek-v4-flash",
            )

    def test_command_only_embedding_and_incremental_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            knowledge = self._temporary_database(
                ["ReadBuffer8", "CryptoSetKey", "ClearRxBuffer"],
                directory,
            )
            manifest = directory / "command_embedding.json"
            provider = HashTestEmbeddingProvider(dimensions=64)
            store = FakeStore()
            builder = EmbeddingIndexBuilder(
                knowledge_path=knowledge,
                manifest_path=manifest,
                provider=provider,
                store=store,
            )
            first = builder.build()
            second = builder.build()
            self.assertEqual(first.total, 3)
            self.assertEqual(first.upserted, 3)
            self.assertEqual(second.upserted, 0)
            self.assertEqual(second.unchanged, 3)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            text = payload["records"][0]["embedding_text"]
            self.assertIn("Command:", text)
            self.assertIn("Opcode:", text)
            self.assertNotIn("User Manual Rev", text)

    def test_chip_scoped_index_does_not_delete_other_chip(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            knowledge = self._temporary_database(["ReadBuffer8"], directory)
            store = FakeStore()
            store.metadata["LR2021_CMD_010A"] = {
                "chip_name": "LR2021",
                "content_hash": "other-chip",
            }
            builder = EmbeddingIndexBuilder(
                knowledge_path=knowledge,
                manifest_path=directory / "manifest.json",
                provider=HashTestEmbeddingProvider(dimensions=32),
                store=store,
                scope_chip="LR1110",
            )

            result = builder.build()

            self.assertEqual(result.deleted, 0)
            self.assertIn("LR2021_CMD_010A", store.metadata)

    def test_embedding_text_contains_search_fields(self) -> None:
        command = type(self.by_name["ReadBuffer8"]).from_dict(
            self.by_name["ReadBuffer8"].to_dict()
        )
        command.command_name_cn = "读取接收缓存"
        command.description_cn = "读取无线电 RX 缓存"
        command.keywords = ["读取FIFO", "读取LoRa payload"]
        text = build_embedding_text(command)
        self.assertIn("ReadBuffer8", text)
        self.assertIn("读取接收缓存", text)
        self.assertIn("0x010A", text)
        self.assertIn("Offset", text)
        self.assertIn("读取FIFO", text)

    def test_rag_answers_three_acceptance_queries(self) -> None:
        cases = {
            "读取RX缓存": ("ReadBuffer8", "0x010A"),
            "设置AES KEY": ("CryptoSetKey", "0x0502"),
            "清空接收缓存": ("ClearRxBuffer", "0x010B"),
        }
        provider = HashTestEmbeddingProvider(dimensions=32)
        for question, (name, opcode) in cases.items():
            with self.subTest(question=question):
                command = self.by_name[name]
                store = FakeStore()
                store.hits = [
                    SearchHit(
                        command_id=command.command_id,
                        document=build_embedding_text(command),
                        metadata={
                            "command": name,
                            "command_name_cn": "",
                            "opcode": opcode,
                        },
                        distance=0.1,
                    )
                ]
                glm = FakeGLM(
                    {
                        "answer_found": True,
                        "command_id": command.command_id,
                        "command_name": name,
                        "opcode": opcode,
                    }
                )
                engine = RAGQueryEngine(
                    knowledge_path=KNOWLEDGE_PATH,
                    embedding_provider=provider,
                    store=store,
                    glm_client=glm,
                )
                result = engine.ask(question)
                self.assertIn(name, result.answer)
                self.assertIn(opcode, result.answer)
                self.assertIn("PDF章节:", result.answer)
                self.assertEqual(glm.calls, 2)

    def test_rag_rejects_candidate_outside_knowledge(self) -> None:
        command = self.by_name["ReadBuffer8"]
        store = FakeStore()
        store.hits = [
            SearchHit(
                command_id=command.command_id,
                document="",
                metadata={"command": command.command_name},
                distance=0.1,
            )
        ]
        glm = FakeGLM(
            {
                "answer_found": True,
                "command_id": "LR1110_CMD_FFFF",
                "command_name": "InventedCommand",
                "opcode": "0xFFFF",
            }
        )
        engine = RAGQueryEngine(
            knowledge_path=KNOWLEDGE_PATH,
            embedding_provider=HashTestEmbeddingProvider(32),
            store=store,
            glm_client=glm,
        )
        with self.assertRaises(GLMResponseError):
            engine.ask("不存在的命令")

    def test_rag_answers_capabilities_chip_stats_and_exact_opcode(self) -> None:
        glm = FakeGLM({})
        engine = RAGQueryEngine(
            knowledge_path=KNOWLEDGE_PATH,
            embedding_provider=HashTestEmbeddingProvider(32),
            store=FakeStore(),
            glm_client=glm,
        )

        capabilities = engine.ask("你能做些什么？")
        greeting = engine.ask("你好")
        casual_greeting = engine.ask("你好呀！")
        stats = engine.ask("lora1110 你有多少条命令？")
        first_scope_wording = engine.ask("你现在支持哪些芯片查询？")
        second_scope_wording = engine.ask("支持什么芯片命令查询？")
        typo_scope_wording = engine.ask("你支持那些芯片查询啊？")
        quantity_scope_wording = engine.ask("你支持几种芯片查询？")
        unsupported = engine.ask("你支持 LR2021 命令查询吗？")
        opcode = engine.ask("LR1110 中，0x020E 是什么命令？")
        command = engine.ask("SetPacketType 这个命令是做什么的？")

        self.assertIn("根据 Opcode 反查命令", capabilities.answer)
        self.assertIn("我在呢", greeting.answer)
        self.assertEqual(greeting.answer, casual_greeting.answer)
        self.assertIn("LR1110", stats.answer)
        self.assertIn("146 条命令", stats.answer)
        self.assertEqual(first_scope_wording.answer, second_scope_wording.answer)
        self.assertEqual(first_scope_wording.answer, typo_scope_wording.answer)
        self.assertEqual(first_scope_wording.answer, quantity_scope_wording.answer)
        self.assertIn("LR1110（146 条命令）", first_scope_wording.answer)
        self.assertIn("还没有学习到 LR2021", unsupported.answer)
        self.assertIn("SetPacketType", opcode.answer)
        self.assertIn("0x020E", opcode.answer)
        self.assertIn("芯片:\nLR1110", command.answer)
        self.assertEqual(glm.calls, 0)

    def test_glm_rewrites_colloquial_search_and_reports_real_progress(self) -> None:
        command = self.by_name["SetTxCw"]
        store = FakeStore()
        store.hits = [
            SearchHit(
                command_id=command.command_id,
                document=build_embedding_text(command),
                metadata={
                    "command": command.command_name,
                    "chip_name": "LR1110",
                    "opcode": command.opcode,
                },
                distance=0.1,
            )
        ]
        glm = SequenceGLM(
            [
                {
                    "normalized_query": "设置 LoRa 连续波发射 CW",
                    "keywords": ["连续波", "CW", "发射测试"],
                },
                {
                    "answer_found": True,
                    "command_id": command.command_id,
                    "command_name": command.command_name,
                    "opcode": command.opcode,
                },
            ]
        )
        provider = RecordingProvider()
        progress: list[str] = []
        engine = RAGQueryEngine(
            knowledge_path=KNOWLEDGE_PATH,
            embedding_provider=provider,
            store=store,
            glm_client=glm,
        )

        result = engine.ask(
            "我想让 lora1110 一直发载波做测试，用哪个命令？",
            progress=progress.append,
        )

        self.assertIn("SetTxCw", result.answer)
        self.assertIn("归一化意图: 设置 LoRa 连续波发射 CW", provider.queries[0])
        self.assertEqual(
            progress,
            [
                "正在理解你的问题",
                "正在提炼检索关键词",
                "正在检索 LR1110 命令知识库",
                "已找到候选命令，正在核对手册依据",
                "命令已确认，正在整理回答",
            ],
        )

    def test_same_opcode_can_coexist_across_chip_databases(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            lr1110 = type(self.by_name["SetPacketType"]).from_dict(
                self.by_name["SetPacketType"].to_dict()
            )
            lr2021 = type(lr1110).from_dict(lr1110.to_dict())
            lr2021.chip_name = "LR2021"
            lr2021.command_id = "LR2021_CMD_020E"
            lr2021.command_name = "OtherPacketType"

            path_1110 = directory / "lr1110.json"
            path_2021 = directory / "lr2021.json"
            CommandKnowledgeDatabase(commands=[lr1110]).save(
                path_1110, merge=False
            )
            CommandKnowledgeDatabase(commands=[lr2021]).save(
                path_2021, merge=False
            )
            store = FakeStore()
            provider = RecordingProvider()
            glm = FakeGLM({})
            engine = RAGQueryEngine(
                knowledge_path=[path_1110, path_2021],
                embedding_provider=provider,
                store=store,
                glm_client=glm,
            )

            ambiguous = engine.ask("0x020E 是什么命令？")
            scoped = engine.ask("LR2021 的 0x020E 是什么命令？")
            exact_follow_up = engine.ask(
                "2021",
                previous_result=ambiguous,
            )

            self.assertIn("多个芯片", ambiguous.answer)
            self.assertIn("LR1110: SetPacketType", ambiguous.answer)
            self.assertIn("LR2021: OtherPacketType", ambiguous.answer)
            self.assertIn("芯片:\nLR2021", scoped.answer)
            self.assertIn("OtherPacketType", scoped.answer)
            self.assertEqual(
                exact_follow_up.selected_command_id,
                lr2021.command_id,
            )
            self.assertEqual(glm.calls, 0)
            self.assertEqual(provider.queries, [])

            store.hits = [
                SearchHit(
                    command_id=lr1110.command_id,
                    document="",
                    metadata={"chip_name": "LR1110"},
                    distance=0.10,
                ),
                SearchHit(
                    command_id=lr2021.command_id,
                    document="",
                    metadata={"chip_name": "LR2021"},
                    distance=0.12,
                ),
            ]
            semantic = engine.ask("配置数据包类型")
            calls_after_ambiguity = glm.calls
            queries_after_ambiguity = list(provider.queries)
            semantic_follow_up = engine.ask(
                "2021",
                previous_result=semantic,
            )
            self.assertIn("多个芯片手册", semantic.answer)
            self.assertIn("LR1110: SetPacketType", semantic.answer)
            self.assertIn("LR2021: OtherPacketType", semantic.answer)
            self.assertEqual(
                semantic_follow_up.selected_command_id,
                lr2021.command_id,
            )
            self.assertEqual(glm.calls, calls_after_ambiguity)
            self.assertEqual(provider.queries, queries_after_ambiguity)

    def test_bare_model_number_prompts_if_opcode_also_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            command = type(self.by_name["SetPacketType"]).from_dict(
                self.by_name["SetPacketType"].to_dict()
            )
            command.chip_name = "LR2021"
            command.command_id = "LR2021_CMD_2021"
            command.command_name = "Synthetic2021Command"
            command.opcode = "0x2021"
            knowledge_path = directory / "lr2021.json"
            CommandKnowledgeDatabase(commands=[command]).save(
                knowledge_path,
                merge=False,
            )
            engine = RAGQueryEngine(
                knowledge_path=knowledge_path,
                embedding_provider=HashTestEmbeddingProvider(32),
                store=FakeStore(),
                glm_client=FakeGLM({}),
            )

            ambiguous = engine.ask("2021是什么命令？")
            explicit_opcode = engine.ask(
                "0x2021是什么命令？",
                previous_result=ambiguous,
            )

            self.assertIn("芯片 LR2021", ambiguous.answer)
            self.assertIn("Opcode 0x2021", ambiguous.answer)
            self.assertIn("请补充完整意图", ambiguous.answer)
            self.assertEqual(
                explicit_opcode.selected_command_id,
                "LR2021_CMD_2021",
            )
            self.assertIn("Command:\nSynthetic2021Command", explicit_opcode.answer)


if __name__ == "__main__":
    unittest.main()
