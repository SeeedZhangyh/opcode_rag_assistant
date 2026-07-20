from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from opcode_rag_assistant.extractor.glm_client import GLMClient, GLMConfig
from opcode_rag_assistant.main import _embedding_api_client, _glm_client


class ModelConfigurationTests(unittest.TestCase):
    def test_embedding_client_loads_project_dotenv(self) -> None:
        variable = "OPCODE_RAG_TEST_EMBEDDING_KEY"
        os.environ.pop(variable, None)
        config = {
            "embedding": {
                "provider": "openai_compatible",
                "api_key_env": variable,
                "base_url": "https://embedding.example.com/v1",
                "model": "test-embedding",
            }
        }
        try:
            with tempfile.TemporaryDirectory() as temp:
                project_dir = Path(temp)
                (project_dir / ".env").write_text(
                    f"{variable}=dotenv-key\n",
                    encoding="utf-8",
                )
                with patch(
                    "opcode_rag_assistant.main.PROJECT_DIR",
                    project_dir,
                ):
                    client = _embedding_api_client(config)
            self.assertEqual(client.api_key, "dotenv-key")
        finally:
            os.environ.pop(variable, None)

    def test_openai_compatible_relay_omits_vendor_only_fields(self) -> None:
        captured: dict = {}

        def transport(url, headers, payload, timeout):
            captured.update(
                {
                    "url": url,
                    "headers": headers,
                    "payload": payload,
                    "timeout": timeout,
                }
            )
            return {
                "choices": [
                    {"message": {"content": '{"answer_found": true}'}}
                ]
            }

        client = GLMClient(
            GLMConfig(
                provider="deepseek",
                api_key_env="DEEPSEEK_API_KEY",
                base_url="https://relay.example.com/v1",
                model="deepseek-v4-flash",
                thinking=None,
                response_format="json_object",
                extra_headers={"X-Relay-Project": "spi-rag"},
            ),
            api_key="test-key",
            transport=transport,
        )

        result = client.complete_json("system", "user")

        self.assertEqual(result, {"answer_found": True})
        self.assertEqual(
            captured["url"],
            "https://relay.example.com/v1/chat/completions",
        )
        self.assertEqual(
            captured["payload"]["model"],
            "deepseek-v4-flash",
        )
        self.assertNotIn("thinking", captured["payload"])
        self.assertEqual(
            captured["payload"]["response_format"],
            {"type": "json_object"},
        )
        self.assertEqual(
            captured["headers"]["X-Relay-Project"],
            "spi-rag",
        )
        self.assertEqual(client.attribution, "deepseek-v4-flash")

    def test_chat_and_embedding_use_independent_endpoints_and_keys(self) -> None:
        config = {
            "llm": {
                "provider": "deepseek",
                "api_key_env": "DEEPSEEK_API_KEY",
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-v4-flash",
                "thinking": None,
            },
            "embedding": {
                "provider": "zhipu",
                "api_key_env": "ZHIPUAI_API_KEY",
                "base_url": "https://open.bigmodel.cn/api/paas/v4",
                "model": "embedding-3",
            },
        }
        with patch.dict(
            os.environ,
            {
                "DEEPSEEK_API_KEY": "deepseek-key",
                "ZHIPUAI_API_KEY": "zhipu-key",
            },
            clear=False,
        ):
            chat_client = _glm_client(config)
            embedding_client = _embedding_api_client(config)

        self.assertEqual(chat_client.api_key, "deepseek-key")
        self.assertEqual(chat_client.config.provider, "deepseek")
        self.assertEqual(
            chat_client.config.base_url,
            "https://api.deepseek.com",
        )
        self.assertEqual(embedding_client.api_key, "zhipu-key")
        self.assertEqual(embedding_client.config.provider, "zhipu")
        self.assertEqual(
            embedding_client.config.base_url,
            "https://open.bigmodel.cn/api/paas/v4",
        )


if __name__ == "__main__":
    unittest.main()
