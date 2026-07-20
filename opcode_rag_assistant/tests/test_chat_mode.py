from __future__ import annotations

import argparse
import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from opcode_rag_assistant.main import _ProgressIndicator, run_chat


class FakeChatEngine:
    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.answers = answers or {}
        self.questions: list[str] = []
        self.previous_results: list[SimpleNamespace | None] = []

    def ask(
        self,
        question: str,
        progress=None,
        previous_result=None,
    ) -> SimpleNamespace:
        self.questions.append(question)
        self.previous_results.append(previous_result)
        if progress:
            progress("mock progress")
        return SimpleNamespace(
            question=question,
            answer=self.answers.get(question, "mock answer"),
            clarification_chips=(),
        )


class ChatModeTests(unittest.TestCase):
    def test_chat_starts_answers_and_exits(self) -> None:
        inputs = iter(["读取接收缓存", "", "exit"])
        outputs: list[str] = []
        engine = FakeChatEngine({"读取接收缓存": "Command:\nReadBuffer8"})

        result = run_chat(
            argparse.Namespace(top_k=None),
            {},
            engine=engine,
            input_func=lambda prompt: next(inputs),
            output_func=outputs.append,
        )

        self.assertEqual(result, 0)
        self.assertEqual(engine.questions, ["读取接收缓存"])
        self.assertEqual(engine.previous_results, [None])
        self.assertIn("Opcode RAG Assistant 已启动", outputs[0])
        self.assertTrue(any("ReadBuffer8" in output for output in outputs))
        self.assertIn("Opcode RAG Assistant 已退出", outputs[-1])

    def test_chat_accepts_chinese_exit_word(self) -> None:
        outputs: list[str] = []
        engine = FakeChatEngine()

        run_chat(
            argparse.Namespace(top_k=None),
            {},
            engine=engine,
            input_func=lambda prompt: "退出",
            output_func=outputs.append,
        )

        self.assertEqual(engine.questions, [])
        self.assertIn("Opcode RAG Assistant 已退出", outputs[-1])

    def test_chat_passes_previous_result_to_follow_up(self) -> None:
        inputs = iter(["0x0208是什么命令？", "2021中", "exit"])
        engine = FakeChatEngine()

        run_chat(
            argparse.Namespace(top_k=None),
            {},
            engine=engine,
            input_func=lambda prompt: next(inputs),
            output_func=lambda output: None,
        )

        self.assertEqual(
            engine.questions,
            ["0x0208是什么命令？", "2021中"],
        )
        self.assertIsNone(engine.previous_results[0])
        self.assertEqual(
            engine.previous_results[1].question,
            "0x0208是什么命令？",
        )

    def test_chat_handles_ctrl_c(self) -> None:
        outputs: list[str] = []

        def interrupt(prompt: str) -> str:
            raise KeyboardInterrupt

        result = run_chat(
            argparse.Namespace(top_k=None),
            {},
            engine=FakeChatEngine(),
            input_func=interrupt,
            output_func=outputs.append,
        )

        self.assertEqual(result, 0)
        self.assertIn("Opcode RAG Assistant 已退出", outputs[-1])

    def test_progress_indicator_clears_the_entire_terminal_line(self) -> None:
        terminal = io.StringIO()
        indicator = _ProgressIndicator(
            enabled=True,
            initial_message="这是一条明显超过旧清理宽度的中文进度提示",
        )

        with (
            patch("opcode_rag_assistant.main.sys.stdout", terminal),
            patch(
                "opcode_rag_assistant.main.shutil.get_terminal_size",
                return_value=os.terminal_size((40, 20)),
            ),
        ):
            indicator.update("短状态")
            indicator.__exit__(None, None, None)

        output = terminal.getvalue()
        self.assertNotIn("\x1b", output)
        self.assertIn("Opcode RAG Assistant | 短状态.", output)
        self.assertTrue(output.endswith("\r" + " " * 39 + "\r"))
        for rendered in output.split("\r"):
            self.assertLessEqual(
                _ProgressIndicator._display_width(rendered),
                39,
            )


if __name__ == "__main__":
    unittest.main()
