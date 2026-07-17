from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

try:
    import yaml
except ModuleNotFoundError:
    yaml = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spi_command_rag.database.command_schema import CommandKnowledgeDatabase
from spi_command_rag.embedding.build_embedding import (
    EmbeddingIndexBuilder,
    create_chroma_store,
    create_embedding_provider,
)
from spi_command_rag.extractor.glm_client import (
    GLMClient,
    GLMConfig,
    MissingAPIKeyError,
)
from spi_command_rag.extractor.glm_extract import CommandEnricher
from spi_command_rag.query.rag_query import RAGQueryEngine


PROJECT_DIR = Path(__file__).resolve().parent


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    text = path.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text) or {}
    return _load_simple_yaml(text)


def _load_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        content = raw_line.split("#", 1)[0].rstrip()
        if not content.strip():
            continue
        indent = len(content) - len(content.lstrip(" "))
        stripped = content.strip()
        if ":" not in stripped:
            raise ValueError(
                f"Unsupported YAML at line {line_number}; install PyYAML for "
                "advanced YAML syntax"
            )
        key, raw_value = stripped.split(":", 1)
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        raw_value = raw_value.strip()
        if not raw_value:
            child: dict[str, Any] = {}
            parent[key.strip()] = child
            stack.append((indent, child))
            continue
        lowered = raw_value.lower()
        if lowered in {"true", "false"}:
            value: Any = lowered == "true"
        elif lowered in {"null", "none", "~"}:
            value = None
        elif re.fullmatch(r"-?\d+", raw_value):
            value = int(raw_value)
        elif re.fullmatch(r"-?\d+\.\d+", raw_value):
            value = float(raw_value)
        else:
            value = raw_value.strip("\"'")
        parent[key.strip()] = value
    return root


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_DIR / path


def _add_phase1_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pdf", type=Path, help="Override input PDF")
    parser.add_argument("--chip-name", help="Override chip name")
    parser.add_argument("--vendor", help="Override vendor")
    parser.add_argument("--raw-output", type=Path, help="Override raw JSON output")
    parser.add_argument(
        "--knowledge-output", type=Path, help="Override commands JSON output"
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Replace commands.json instead of incrementally merging",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SPI Command RAG Knowledge Assistant"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_DIR / "config" / "config.yaml",
        help="YAML configuration path",
    )
    subparsers = parser.add_subparsers(dest="action")
    _add_phase1_arguments(
        subparsers.add_parser("phase1", help="Parse PDF and build commands.json")
    )
    enrich = subparsers.add_parser("enrich", help="Run GLM-5.2 enrichment")
    enrich.add_argument("--command", action="append", dest="commands")
    enrich.add_argument("--limit", type=int)
    enrich.add_argument("--force", action="store_true")
    enrich.add_argument("--continue-on-error", action="store_true")
    build = subparsers.add_parser(
        "build-index", help="Build embeddings and ChromaDB"
    )
    build.add_argument(
        "--provider", choices=["zhipu", "local_bge", "hash_test"]
    )
    query = subparsers.add_parser("query", help="Query the command knowledge base")
    query.add_argument("question")
    query.add_argument("--top-k", type=int)
    chat = subparsers.add_parser(
        "chat", help="Start an interactive command knowledge assistant"
    )
    chat.add_argument("--top-k", type=int)
    return parser


def _glm_client(config: dict[str, Any]) -> GLMClient:
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        pass
    else:
        load_dotenv(PROJECT_DIR / ".env", override=False)
    glm = config.get("glm", {})
    return GLMClient(
        GLMConfig(
            api_key_env=str(glm.get("api_key_env", "ZHIPUAI_API_KEY")),
            base_url=str(
                glm.get("base_url", "https://open.bigmodel.cn/api/paas/v4")
            ),
            model=str(glm.get("model", "glm-5.2")),
            timeout_seconds=int(glm.get("timeout_seconds", 90)),
            max_retries=int(glm.get("max_retries", 3)),
            temperature=float(glm.get("temperature", 0.2)),
            max_tokens=int(glm.get("max_tokens", 4096)),
            thinking=str(glm.get("thinking", "disabled")),
        )
    )


def run_phase1(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    from spi_command_rag.parser.pdf_parser import LR1110PDFParser

    chip = config.get("chip", {})
    paths = config.get("paths", {})
    parser_config = config.get("parser", {})
    pdf_path = (args.pdf or _project_path(paths["pdf"])).resolve()
    raw_output = (
        args.raw_output or _project_path(paths["raw_output"])
    ).resolve()
    knowledge_output = (
        args.knowledge_output or _project_path(paths["knowledge_output"])
    ).resolve()
    result = LR1110PDFParser(
        pdf_path=pdf_path,
        chip_name=args.chip_name or chip.get("name", ""),
        vendor=args.vendor or chip.get("vendor", ""),
    ).parse()
    result.save_raw(raw_output)
    CommandKnowledgeDatabase(commands=result.commands).save(
        knowledge_output,
        merge=(
            parser_config.get("merge_existing_knowledge", True)
            and not args.no_merge
        ),
    )
    return {
        "phase": 1,
        "pages": result.raw_document["source"]["page_count"],
        "commands": len(result.commands),
        "raw_output": str(raw_output),
        "knowledge_output": str(knowledge_output),
    }


def run_enrich(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    paths = config["paths"]
    enricher = CommandEnricher(
        client=_glm_client(config),
        knowledge_path=_project_path(paths["knowledge_output"]),
        raw_document_path=_project_path(paths["raw_output"]),
    )
    summary = enricher.enrich_all(
        command_names=args.commands,
        limit=args.limit,
        force=args.force,
        continue_on_error=args.continue_on_error,
    )
    return {"phase": 2, **asdict(summary)}


def _embedding_components(
    config: dict[str, Any],
    provider_override: str | None = None,
    glm_client: GLMClient | None = None,
):
    embedding = dict(config.get("embedding", {}))
    provider_name = provider_override or str(
        embedding.get("provider", "zhipu")
    )
    provider = create_embedding_provider(
        provider_name,
        embedding,
        glm_client=(
            glm_client or _glm_client(config)
            if provider_name == "zhipu"
            else None
        ),
    )
    vector = config.get("vector_database", {})
    store = create_chroma_store(
        persist_path=_project_path(vector["persist_path"]),
        collection_name=str(vector["collection_name"]),
        provider=provider,
    )
    return provider, store


def run_build_index(
    args: argparse.Namespace, config: dict[str, Any]
) -> dict[str, Any]:
    provider, store = _embedding_components(config, args.provider)
    paths = config["paths"]
    builder = EmbeddingIndexBuilder(
        knowledge_path=_project_path(paths["knowledge_output"]),
        manifest_path=_project_path(paths["embedding_manifest"]),
        provider=provider,
        store=store,
    )
    return {"phase": 3, **asdict(builder.build())}


def run_query(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    engine = _query_engine(config, args.top_k)
    result = engine.ask(args.question)
    return {
        "phase": 4,
        "answer": result.answer,
        "selected_command_id": result.selected_command_id,
        "candidates": [
            {
                "command_id": hit.command_id,
                "distance": hit.distance,
                "metadata": hit.metadata,
            }
            for hit in result.candidates
        ],
    }


def _query_engine(
    config: dict[str, Any], top_k: int | None = None
) -> RAGQueryEngine:
    glm_client = _glm_client(config)
    glm_client.require_api_key()
    provider, store = _embedding_components(config, glm_client=glm_client)
    query_config = config.get("query", {})
    return RAGQueryEngine(
        knowledge_path=_project_path(config["paths"]["knowledge_output"]),
        embedding_provider=provider,
        store=store,
        glm_client=glm_client,
        top_k=top_k or int(query_config.get("top_k", 5)),
        max_distance=query_config.get("max_distance"),
    )


def run_chat(
    args: argparse.Namespace,
    config: dict[str, Any],
    *,
    engine: RAGQueryEngine | None = None,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
) -> int:
    """Run a reusable command-line conversation until the user exits."""
    if engine is None:
        engine = _query_engine(config, getattr(args, "top_k", None))

    output_func(
        "助手已启动，请提问。输入 exit、quit 或“退出”结束，"
        "按 Ctrl+C 也可退出。"
    )
    exit_words = {"exit", "quit", "q", "退出"}

    while True:
        try:
            question = input_func("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_func("\n助手已退出。")
            return 0

        if question.casefold() in exit_words:
            output_func("助手已退出。")
            return 0
        if not question:
            continue

        try:
            result = engine.ask(question)
        except KeyboardInterrupt:
            output_func("\n助手已退出。")
            return 0
        except (RuntimeError, ValueError) as exc:
            output_func(f"\n请求失败：{exc}")
            continue

        output_func(f"\n助手>\n{result.answer}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    config = _load_config(args.config.resolve())
    action = args.action or "chat"
    try:
        if action == "chat":
            return run_chat(args, config)
        if action == "phase1":
            payload = run_phase1(args, config)
        elif action == "enrich":
            payload = run_enrich(args, config)
        elif action == "build-index":
            payload = run_build_index(args, config)
        elif action == "query":
            payload = run_query(args, config)
        else:
            parser.error(f"Unknown action: {action}")
            return 2
    except MissingAPIKeyError as exc:
        print(f"Configuration required: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n助手已退出。")
        return 0
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"{action} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
