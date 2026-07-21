from __future__ import annotations

import re
import unittest
from pathlib import Path

from opcode_rag_assistant.embedding.providers import HashTestEmbeddingProvider
from opcode_rag_assistant.parser.pdf_parser import LR20xxPDFParser
from opcode_rag_assistant.query.rag_query import RAGQueryEngine


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "pdf" / "62785538.LR20xxDatasheet_V2_1.pdf"
LR1110_KNOWLEDGE = (
    PROJECT_DIR / "data" / "chips" / "lr1110" / "knowledge" / "commands.json"
)
LR2021_KNOWLEDGE = (
    PROJECT_DIR / "data" / "chips" / "lr2021" / "knowledge" / "commands.json"
)


class NoopStore:
    def query(self, embedding, top_k, chip_name=None):
        return []


class NoopGLM:
    def complete_json(self, system_prompt, user_prompt):
        return {}


@unittest.skipUnless(PDF_PATH.is_file(), "LR20xx integration PDF is not present")
class LR20xxPhase1IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = LR20xxPDFParser(
            PDF_PATH,
            chip_name="LR2021",
            vendor="Semtech",
        ).parse()
        cls.by_name = {
            command.command_name: command for command in cls.result.commands
        }

    def test_extracts_all_unique_lr2021_commands(self) -> None:
        self.assertEqual(len(self.result.commands), 139)
        self.assertEqual(
            len({command.command_id for command in self.result.commands}),
            139,
        )
        self.assertEqual(
            len({command.opcode for command in self.result.commands}),
            139,
        )
        self.assertTrue(
            all(
                re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", command.command_name)
                for command in self.result.commands
            )
        )

    def test_extracts_representative_protocol_commands(self) -> None:
        expected = {
            "ReadRadioRxFifo": "0x0001",
            "SetSleep": "0x0127",
            "SetLoraModulationParams": "0x0220",
            "SetBleTx": "0x0262",
            "SetWisunPacketParams": "0x0271",
            "GetRangingResult": "0x027A",
            "SetOokDetector": "0x0288",
            "SetZwaveScan": "0x029D",
            "SetOqpskParams": "0x029F",
        }
        for name, opcode in expected.items():
            with self.subTest(command=name):
                self.assertIn(name, self.by_name)
                self.assertEqual(self.by_name[name].opcode, opcode)
        self.assertEqual(
            self.by_name["SetOqpskParams"].category,
            "OQPSK_15_4 Packet Radio Commands",
        )

    def test_links_every_command_to_detail_section(self) -> None:
        for command in self.result.commands:
            with self.subTest(command=command.command_name):
                reference = command.document_reference
                self.assertTrue(reference.detail_section)
                self.assertGreaterEqual(reference.detail_page_start, 97)
                self.assertLessEqual(reference.detail_page_end, 225)
                self.assertTrue(command.description_en)

    def test_lr20xx_lowercase_parameters_are_not_clipped(self) -> None:
        sleep = self.by_name["SetSleep"]
        detector = self.by_name["SetOokDetector"]
        self.assertEqual(
            [parameter.name for parameter in sleep.parameters["input"]],
            ["sleep_config", "sleep_time"],
        )
        self.assertEqual(
            [parameter.name for parameter in detector.parameters["input"]],
            [
                "preamble_pattern",
                "pattern_length",
                "pattern_num_repeats",
                "sw_is_raw",
                "sfd_kind",
                "sfd_length",
            ],
        )


@unittest.skipUnless(
    LR1110_KNOWLEDGE.is_file() and LR2021_KNOWLEDGE.is_file(),
    "Both chip knowledge databases are required",
)
class MultiChipCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RAGQueryEngine(
            knowledge_path=[LR1110_KNOWLEDGE, LR2021_KNOWLEDGE],
            embedding_provider=HashTestEmbeddingProvider(32),
            store=NoopStore(),
            glm_client=NoopGLM(),
        )

    def test_catalog_reports_both_chips_and_counts(self) -> None:
        answer = self.engine.ask("当前支持几种芯片，各有多少条命令？").answer
        self.assertIn("LR1110（146 条命令）", answer)
        self.assertIn("LR2021（139 条命令）", answer)

    def test_same_opcode_is_disambiguated_by_chip(self) -> None:
        ambiguous_result = self.engine.ask("0x020E 是什么命令？")
        ambiguous = ambiguous_result.answer
        lr1110 = self.engine.ask("LR1110 的 0x020E 是什么命令？").answer
        lr2021 = self.engine.ask("LR2021 的 0x020E 是什么命令？").answer

        self.assertIn("LR1110: SetPacketType", ambiguous)
        self.assertIn("LR2021: SetTxTestMode", ambiguous)
        self.assertIn("Command:\nSetPacketType", lr1110)
        self.assertIn("Command:\nSetTxTestMode", lr2021)

    def test_numeric_chip_alias_and_follow_up_select_lr2021(self) -> None:
        for question in (
            "2021中，0x0208是什么命令？",
            "在2021中0x0208是什么命令",
            "lora2021中0x0208是什么命令",
        ):
            with self.subTest(question=question):
                result = self.engine.ask(question)
                self.assertEqual(
                    result.selected_command_id,
                    "LR2021_CMD_0208",
                )
                self.assertIn("芯片:\nLR2021", result.answer)
                self.assertIn("Command:\nGetPacketType", result.answer)

        ambiguous = self.engine.ask("0x0208是什么命令？")
        follow_up = self.engine.ask(
            "2021中",
            previous_result=ambiguous,
        )

        self.assertEqual(
            ambiguous.clarification_chips,
            ("LR1110", "LR2021"),
        )
        self.assertEqual(
            follow_up.selected_command_id,
            "LR2021_CMD_0208",
        )
        self.assertIn("Command:\nGetPacketType", follow_up.answer)

    def test_tx_mode_intent_is_not_confused_with_tx_parameters(self) -> None:
        for question in (
            "我想设置 lora 为发射模式，该用什么命令？",
            "lora 设置为发射的时候用什么命令？",
        ):
            with self.subTest(question=question):
                ambiguous = self.engine.ask(question)
                self.assertIn("LR1110: SetTx (0x020A)", ambiguous.answer)
                self.assertIn("LR2021: SetTx (0x020D)", ambiguous.answer)
                self.assertNotIn("SetTxParams", ambiguous.answer)
                self.assertEqual(
                    ambiguous.clarification_command_ids,
                    ("LR1110_CMD_020A", "LR2021_CMD_020D"),
                )

        follow_up = self.engine.ask("2021", previous_result=ambiguous)
        self.assertEqual(follow_up.selected_command_id, "LR2021_CMD_020D")
        self.assertIn("Command:\nSetTx", follow_up.answer)
        self.assertIn("Opcode:\n0x020D", follow_up.answer)

        scoped = self.engine.ask("LR2021 如何进入 Tx 模式？")
        self.assertEqual(scoped.selected_command_id, "LR2021_CMD_020D")
        self.assertIn("Command:\nSetTx", scoped.answer)

    def test_tx_parameter_question_does_not_trigger_tx_mode_intent(self) -> None:
        result = self.engine.ask("LR2021 怎么设置发射功率和 ramp time？")
        self.assertIsNone(result.selected_command_id)
        self.assertNotIn("Command:\nSetTx", result.answer)

        exact = self.engine.ask("LR2021 的 SetTxParams 是什么命令？")
        self.assertEqual(exact.selected_command_id, "LR2021_CMD_0203")
        self.assertIn("Command:\nSetTxParams", exact.answer)
        self.assertIn("Opcode:\n0x0203", exact.answer)


if __name__ == "__main__":
    unittest.main()
