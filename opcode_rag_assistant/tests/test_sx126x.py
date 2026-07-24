from __future__ import annotations

import re
import unittest
from pathlib import Path

from opcode_rag_assistant.database.command_schema import CommandKnowledge
from opcode_rag_assistant.embedding.providers import HashTestEmbeddingProvider
from opcode_rag_assistant.parser.pdf_parser import SX126xPDFParser
from opcode_rag_assistant.query.rag_query import RAGQueryEngine


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "pdf" / "60852689.DS_SX1261_2 V2-2.pdf"
SX1262_KNOWLEDGE = (
    PROJECT_DIR / "data" / "chips" / "sx1262" / "knowledge" / "commands.json"
)
LR1110_KNOWLEDGE = (
    PROJECT_DIR / "data" / "chips" / "lr1110" / "knowledge" / "commands.json"
)


class NoopStore:
    def query(self, embedding, top_k, chip_name=None):
        return []


class NoopGLM:
    def complete_json(self, system_prompt, user_prompt):
        return {}


@unittest.skipUnless(PDF_PATH.is_file(), "SX1261/2 integration PDF is not present")
class SX126xPhase1IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = SX126xPDFParser(
            PDF_PATH,
            chip_name="SX1262",
            vendor="Semtech",
        ).parse()
        cls.by_name = {
            command.command_name: command for command in cls.result.commands
        }

    def test_extracts_all_unique_sx1262_commands(self) -> None:
        self.assertEqual(len(self.result.commands), 41)
        self.assertEqual(
            len({command.command_name for command in self.result.commands}),
            41,
        )
        self.assertEqual(
            len({command.opcode for command in self.result.commands}),
            41,
        )
        self.assertTrue(
            all(
                re.fullmatch(r"0x[0-9A-Fa-f]{2}", command.opcode)
                for command in self.result.commands
            )
        )

    def test_extracts_representative_commands_and_categories(self) -> None:
        expected = {
            "SetTx": ("0x83", "Operational Modes Commands"),
            "WriteRegister": (
                "0x0D",
                "Register and Buffer Access Commands",
            ),
            "SetDioIrqParams": ("0x08", "DIO and IRQ Control"),
            "SetRfFrequency": (
                "0x86",
                "RF, Modulation and Packet Commands",
            ),
            "GetStatus": ("0xC0", "Status Commands"),
            "ResetStats": ("0x00", "Status Commands"),
        }
        for name, (opcode, category) in expected.items():
            with self.subTest(command=name):
                self.assertIn(name, self.by_name)
                self.assertEqual(self.by_name[name].opcode, opcode)
                self.assertEqual(self.by_name[name].category, category)

    def test_links_every_command_to_a_detail_section(self) -> None:
        for command in self.result.commands:
            with self.subTest(command=command.command_name):
                reference = command.document_reference
                self.assertTrue(reference.detail_section)
                self.assertGreaterEqual(reference.detail_page_start, 72)
                self.assertLessEqual(reference.detail_page_end, 104)
                self.assertTrue(command.description_en)

        set_tx = self.by_name["SetTx"]
        self.assertEqual(set_tx.document_reference.index_page, 66)
        self.assertEqual(set_tx.document_reference.detail_section, "13.1.4")
        self.assertEqual(set_tx.document_reference.detail_page_start, 74)

    def test_fixed_parameter_is_not_mistaken_for_an_opcode(self) -> None:
        clear_errors = self.by_name["ClearDeviceErrors"]
        reset_stats = self.by_name["ResetStats"]
        self.assertEqual(clear_errors.opcode, "0x07")
        self.assertEqual(
            [parameter.raw for parameter in clear_errors.parameters["input"]],
            ["0x00"],
        )
        self.assertEqual(reset_stats.opcode, "0x00")
        self.assertEqual(reset_stats.command_name, "ResetStats")

    def test_schema_accepts_exact_one_byte_opcode(self) -> None:
        command = self.by_name["SetTx"]
        round_trip = CommandKnowledge.from_dict(command.to_dict())
        self.assertEqual(round_trip.command_id, "SX1262_CMD_83")
        self.assertEqual(round_trip.opcode, "0x83")


@unittest.skipUnless(
    SX1262_KNOWLEDGE.is_file() and LR1110_KNOWLEDGE.is_file(),
    "SX1262 and LR1110 knowledge databases are required",
)
class SX1262QueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RAGQueryEngine(
            knowledge_path=[LR1110_KNOWLEDGE, SX1262_KNOWLEDGE],
            embedding_provider=HashTestEmbeddingProvider(32),
            store=NoopStore(),
            glm_client=NoopGLM(),
        )

    def test_exact_one_byte_opcode_query(self) -> None:
        result = self.engine.ask("SX1262 的 0x83 是什么命令？")
        self.assertEqual(result.selected_command_id, "SX1262_CMD_83")
        self.assertIn("Command:\nSetTx", result.answer)
        self.assertIn("Opcode:\n0x83", result.answer)

    def test_sx1262_follow_up_selects_from_multi_chip_candidates(self) -> None:
        ambiguous = self.engine.ask("如何设置芯片进入发射模式？")
        self.assertIn("LR1110: SetTx (0x020A)", ambiguous.answer)
        self.assertIn("SX1262: SetTx (0x83)", ambiguous.answer)

        follow_up = self.engine.ask("SX1262", previous_result=ambiguous)
        self.assertEqual(follow_up.selected_command_id, "SX1262_CMD_83")
        self.assertIn("芯片:\nSX1262", follow_up.answer)


if __name__ == "__main__":
    unittest.main()
