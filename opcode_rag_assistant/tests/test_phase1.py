from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from opcode_rag_assistant.database.command_schema import CommandKnowledgeDatabase
from opcode_rag_assistant.parser.pdf_parser import LR1110PDFParser


PROJECT_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_DIR / "data" / "pdf" / "62740771.LR1110_UM_V2.3.pdf"


@unittest.skipUnless(PDF_PATH.is_file(), "LR1110 integration PDF is not present")
class LR1110Phase1IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = LR1110PDFParser(PDF_PATH).parse()
        cls.by_name = {
            command.command_name: command for command in cls.result.commands
        }

    def test_extracts_expected_commands_and_exact_opcodes(self) -> None:
        expected = {
            "ReadBuffer8": "0x010A",
            "CryptoSetKey": "0x0502",
            "ClearRxBuffer": "0x010B",
        }
        for command_name, opcode in expected.items():
            with self.subTest(command=command_name):
                self.assertIn(command_name, self.by_name)
                self.assertEqual(self.by_name[command_name].opcode, opcode)

    def test_links_index_and_detail_pages(self) -> None:
        command = self.by_name["ReadBuffer8"]
        reference = command.document_reference
        self.assertEqual(reference.index_page, 124)
        self.assertEqual(reference.detail_section, "3.7.5")
        self.assertEqual(reference.detail_page_start, 35)
        self.assertIn("radio RX buffer", command.description_en)

    def test_phase1_has_no_ai_generated_fields(self) -> None:
        for command in self.result.commands:
            self.assertIsNone(command.generated_by)
            self.assertEqual(command.command_name_cn, "")
            self.assertEqual(command.description_cn, "")
            self.assertEqual(command.keywords, [])

    def test_json_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_path = Path(temp_dir) / "extracted.json"
            knowledge_path = Path(temp_dir) / "commands.json"
            self.result.save_raw(raw_path)
            CommandKnowledgeDatabase(self.result.commands).save(
                knowledge_path, merge=False
            )
            raw = json.loads(raw_path.read_text(encoding="utf-8"))
            knowledge = json.loads(knowledge_path.read_text(encoding="utf-8"))
            self.assertEqual(raw["source"]["page_count"], 143)
            self.assertEqual(
                len(knowledge["commands"]), len(self.result.commands)
            )


if __name__ == "__main__":
    unittest.main()
