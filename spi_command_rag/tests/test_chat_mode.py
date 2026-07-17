from __future__ import annotations

import argparse
import unittest
from types import SimpleNamespace

from spi_command_rag.main import run_chat


class FakeChatEngine:
    def __init__(self, answers: dict[str, str] | None = None) -> None:
        self.answers = answers or {}
        self.questions: list[str] = []

    def ask(self, question: str) -> SimpleNamespace:
        self.questions.append(question)
        return SimpleNamespace(answer=self.answers.get(question, "mock answer"))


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
        self.assertIn("助手已启动，请提问", outputs[0])
        self.assertTrue(any("ReadBuffer8" in output for output in outputs))
        self.assertEqual(outputs[-1], "助手已退出。")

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
        self.assertEqual(outputs[-1], "助手已退出。")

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
        self.assertIn("助手已退出", outputs[-1])


if __name__ == "__main__":
    unittest.main()
