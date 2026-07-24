from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
from dataclasses import asdict
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Callable

try:
    import yaml
except ModuleNotFoundError:
    yaml = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opcode_rag_assistant.database.command_schema import CommandKnowledgeDatabase
from opcode_rag_assistant.embedding.build_embedding import (
    EmbeddingIndexBuilder,
    create_chroma_store,
    create_embedding_provider,
)
from opcode_rag_assistant.extractor.glm_client import (
    GLMClient,
    GLMConfig,
    MissingAPIKeyError,
)
from opcode_rag_assistant.extractor.glm_extract import CommandEnricher
from opcode_rag_assistant.query.rag_query import RAGQueryEngine


PROJECT_DIR = Path(__file__).resolve().parent
ASSISTANT_NAME = "Opcode RAG Assistant"
MODEL_PROVIDER_DEFAULTS = {
    "zhipu": {
        "api_key_env": "ZHIPUAI_API_KEY",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-5.2",
        "thinking": "disabled",
    },
    "deepseek": {
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-v4-flash",
        "thinking": None,
    },
    "openai_compatible": {
        "api_key_env": "OPENAI_API_KEY",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4.1-mini",
        "thinking": None,
    },
}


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


def _chip_slug(chip_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", chip_name.casefold()).strip("-")
    if not slug:
        raise ValueError(f"Invalid chip name: {chip_name!r}")
    return slug


def _canonical_chip_name(chip_name: str) -> str:
    compact = re.sub(r"[^a-z0-9]", "", chip_name.casefold())
    match = re.fullmatch(r"(?:lr|lora)(\d{3,5})", compact)
    if match:
        return f"LR{match.group(1)}"
    return chip_name.strip().upper()


def _chip_artifact_paths(
    config: dict[str, Any], chip_name: str
) -> dict[str, Path]:
    paths = config.get("paths", {})
    chips_root = _project_path(paths.get("chips_root", "data/chips"))
    chip_root = chips_root / _chip_slug(chip_name)
    return {
        "raw_output": chip_root / "raw" / "extracted.json",
        "knowledge_output": chip_root / "knowledge" / "commands.json",
        "embedding_manifest": (
            chip_root / "knowledge" / "command_embedding.json"
        ),
    }


def _knowledge_paths(config: dict[str, Any]) -> list[Path]:
    paths = config.get("paths", {})
    chips_root = _project_path(paths.get("chips_root", "data/chips"))
    discovered = sorted(chips_root.glob("*/knowledge/commands.json"))
    if discovered:
        return discovered
    legacy = paths.get("knowledge_output")
    return [_project_path(legacy)] if legacy else []


def _add_phase1_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pdf", type=Path, help="Override input PDF")
    parser.add_argument("--chip-name", help="Override chip name")
    parser.add_argument("--vendor", help="Override vendor")
    parser.add_argument(
        "--parser-profile",
        choices=["auto", "lr1110", "lr20xx", "sx126x"],
        help="PDF parser profile; auto selects from the chip name",
    )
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
        description="Opcode RAG Assistant"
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
    enrich = subparsers.add_parser("enrich", help="Run AI knowledge enrichment")
    enrich.add_argument("--command", action="append", dest="commands")
    enrich.add_argument("--limit", type=int)
    enrich.add_argument("--force", action="store_true")
    enrich.add_argument("--continue-on-error", action="store_true")
    enrich.add_argument("--chip-name", help="Chip knowledge database to enrich")
    build = subparsers.add_parser(
        "build-index", help="Build embeddings and ChromaDB"
    )
    build.add_argument(
        "--provider",
        choices=[
            "zhipu",
            "openai_compatible",
            "local_bge",
            "hash_test",
        ],
    )
    build.add_argument("--chip-name", help="Chip knowledge database to index")
    query = subparsers.add_parser("query", help="Query the command knowledge base")
    query.add_argument("question")
    query.add_argument("--top-k", type=int)
    chat = subparsers.add_parser(
        "chat", help="Start an interactive command knowledge assistant"
    )
    chat.add_argument("--top-k", type=int)
    return parser


def _model_client(section: dict[str, Any]) -> GLMClient:
    provider = str(section.get("provider", "zhipu")).casefold()
    defaults = MODEL_PROVIDER_DEFAULTS.get(
        provider,
        MODEL_PROVIDER_DEFAULTS["openai_compatible"],
    )
    raw_headers = section.get("extra_headers") or {}
    if not isinstance(raw_headers, dict):
        raise ValueError("extra_headers must be a YAML mapping")
    thinking = section.get("thinking", defaults["thinking"])
    response_format = section.get("response_format", "json_object")
    return GLMClient(
        GLMConfig(
            provider=provider,
            api_key_env=str(
                section.get("api_key_env", defaults["api_key_env"])
            ),
            base_url=str(section.get("base_url", defaults["base_url"])),
            model=str(section.get("model", defaults["model"])),
            timeout_seconds=int(section.get("timeout_seconds", 90)),
            max_retries=int(section.get("max_retries", 3)),
            temperature=float(section.get("temperature", 0.2)),
            max_tokens=int(section.get("max_tokens", 4096)),
            thinking=str(thinking) if thinking is not None else None,
            response_format=(
                str(response_format)
                if response_format is not None
                else None
            ),
            generated_by=(
                str(section["generated_by"])
                if section.get("generated_by")
                else None
            ),
            extra_headers={
                str(key): str(value)
                for key, value in raw_headers.items()
            },
        )
    )


def _glm_client(config: dict[str, Any]) -> GLMClient:
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        pass
    else:
        load_dotenv(PROJECT_DIR / ".env", override=False)
    section = config.get("llm", config.get("glm", {}))
    if not isinstance(section, dict):
        raise ValueError("llm configuration must be a YAML mapping")
    return _model_client(section)


def _embedding_api_client(config: dict[str, Any]) -> GLMClient:
    try:
        from dotenv import load_dotenv
    except ModuleNotFoundError:
        pass
    else:
        load_dotenv(PROJECT_DIR / ".env", override=False)
    embedding = config.get("embedding", {})
    if not isinstance(embedding, dict):
        raise ValueError("embedding configuration must be a YAML mapping")
    provider = str(embedding.get("provider", "zhipu")).casefold()
    defaults = MODEL_PROVIDER_DEFAULTS.get(
        provider,
        MODEL_PROVIDER_DEFAULTS["openai_compatible"],
    )
    section = {
        "provider": provider,
        "api_key_env": embedding.get(
            "api_key_env",
            defaults["api_key_env"],
        ),
        "base_url": embedding.get("base_url", defaults["base_url"]),
        "model": embedding.get("model", "embedding-3"),
        "timeout_seconds": embedding.get("timeout_seconds", 90),
        "max_retries": embedding.get("max_retries", 3),
        "thinking": None,
        "response_format": None,
        "extra_headers": embedding.get("extra_headers", {}),
    }
    return _model_client(section)


def run_phase1(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    from opcode_rag_assistant.parser.pdf_parser import (
        LR1110PDFParser,
        LR20xxPDFParser,
        SX126xPDFParser,
    )

    chip = config.get("chip", {})
    paths = config.get("paths", {})
    parser_config = config.get("parser", {})
    chip_name = _canonical_chip_name(
        args.chip_name or chip.get("name", "")
    )
    chip_paths = _chip_artifact_paths(config, chip_name)
    pdf_path = (args.pdf or _project_path(paths["pdf"])).resolve()
    raw_output = (
        args.raw_output or chip_paths["raw_output"]
    ).resolve()
    knowledge_output = (
        args.knowledge_output or chip_paths["knowledge_output"]
    ).resolve()
    profile = (
        args.parser_profile
        or parser_config.get("profile", "auto")
    ).casefold()
    if profile == "auto":
        if re.fullmatch(r"LR(?:20(?:12|21|22))", chip_name):
            profile = "lr20xx"
        elif re.fullmatch(r"SX126[12]", chip_name):
            profile = "sx126x"
        else:
            profile = "lr1110"
    parser_class = {
        "lr1110": LR1110PDFParser,
        "lr20xx": LR20xxPDFParser,
        "sx126x": SX126xPDFParser,
    }[profile]
    result = parser_class(
        pdf_path=pdf_path,
        chip_name=chip_name,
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
        "parser_profile": profile,
        "pages": result.raw_document["source"]["page_count"],
        "commands": len(result.commands),
        "raw_output": str(raw_output),
        "knowledge_output": str(knowledge_output),
    }


def run_enrich(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    chip_name = _canonical_chip_name(
        args.chip_name or config.get("chip", {}).get("name", "")
    )
    paths = _chip_artifact_paths(config, chip_name)
    enricher = CommandEnricher(
        client=_glm_client(config),
        knowledge_path=paths["knowledge_output"],
        raw_document_path=paths["raw_output"],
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
    api_client: GLMClient | None = None,
):
    embedding = dict(config.get("embedding", {}))
    provider_name = provider_override or str(
        embedding.get("provider", "zhipu")
    )
    provider = create_embedding_provider(
        provider_name,
        embedding,
        api_client=(
            api_client or _embedding_api_client(config)
            if provider_name in {"zhipu", "openai_compatible"}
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
    chip_name = _canonical_chip_name(
        args.chip_name or config.get("chip", {}).get("name", "")
    )
    paths = _chip_artifact_paths(config, chip_name)
    builder = EmbeddingIndexBuilder(
        knowledge_path=paths["knowledge_output"],
        manifest_path=paths["embedding_manifest"],
        provider=provider,
        store=store,
        scope_chip=chip_name,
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
    config: dict[str, Any],
    top_k: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> RAGQueryEngine:
    if progress:
        progress("正在加载模型配置")
    glm_client = _glm_client(config)
    glm_client.require_api_key()
    if progress:
        progress("正在连接向量数据库")
    provider, store = _embedding_components(config)
    query_config = config.get("query", {})
    if progress:
        progress("正在读取芯片知识库")
    return RAGQueryEngine(
        knowledge_path=_knowledge_paths(config),
        embedding_provider=provider,
        store=store,
        glm_client=glm_client,
        top_k=top_k or int(query_config.get("top_k", 5)),
        max_distance=query_config.get("max_distance"),
        ambiguity_distance_margin=float(
            query_config.get("ambiguity_distance_margin", 0.06)
        ),
    )


class _ProgressIndicator:
    """Animate dots for the current real pipeline stage."""

    def __init__(
        self,
        enabled: bool,
        initial_message: str,
    ) -> None:
        self.enabled = enabled
        self._message = initial_message
        self._stop = Event()
        self._lock = Lock()
        self._thread: Thread | None = None

    def __enter__(self) -> "_ProgressIndicator":
        if self.enabled:
            self._render(1)
            self._thread = Thread(target=self._animate, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        self._clear_line()

    def update(self, message: str) -> None:
        with self._lock:
            self._message = message
            if self.enabled:
                self._render(1, lock_held=True)

    def _animate(self) -> None:
        tick = 0
        while not self._stop.is_set():
            dots = "." * ((tick % 3) + 1)
            self._render(len(dots))
            tick += 1
            self._stop.wait(0.3)

    def _render(self, dot_count: int, lock_held: bool = False) -> None:
        if not lock_held:
            self._lock.acquire()
        try:
            dots = "." * dot_count
            columns = max(
                shutil.get_terminal_size(fallback=(80, 24)).columns,
                20,
            )
            line = self._fit_display_width(
                f"{ASSISTANT_NAME} | {self._message}{dots}",
                columns - 1,
            )
            sys.stdout.write("\r" + " " * (columns - 1) + "\r" + line)
            sys.stdout.flush()
        finally:
            if not lock_held:
                self._lock.release()

    def _clear_line(self) -> None:
        columns = max(
            shutil.get_terminal_size(fallback=(80, 24)).columns,
            20,
        )
        sys.stdout.write("\r" + " " * (columns - 1) + "\r")
        sys.stdout.flush()

    @classmethod
    def _fit_display_width(cls, text: str, max_width: int) -> str:
        if cls._display_width(text) <= max_width:
            return text
        suffix = "..."
        target = max(max_width - len(suffix), 0)
        result: list[str] = []
        width = 0
        for character in text:
            character_width = cls._character_width(character)
            if width + character_width > target:
                break
            result.append(character)
            width += character_width
        return "".join(result) + suffix

    @classmethod
    def _display_width(cls, text: str) -> int:
        return sum(cls._character_width(character) for character in text)

    @staticmethod
    def _character_width(character: str) -> int:
        if unicodedata.combining(character):
            return 0
        return 2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1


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
        output_func(f"{ASSISTANT_NAME} 正在启动，请稍候...")
        with _ProgressIndicator(
            enabled=(output_func is print and sys.stdout.isatty()),
            initial_message="正在准备启动",
        ) as status:
            engine = _query_engine(
                config,
                getattr(args, "top_k", None),
                progress=status.update,
            )

    output_func(
        f"{ASSISTANT_NAME} 已启动，嗨，我已经准备好啦！\n"
        "你可以查询命令功能、Command、Opcode、参数和 PDF 位置。\n"
        "输入 help 查看能力，输入 exit、quit 或“退出”结束，"
        "按 Ctrl+C 也可退出。"
    )
    exit_words = {"exit", "quit", "q", "退出"}
    previous_result = None

    while True:
        try:
            question = input_func("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            output_func(f"\n{ASSISTANT_NAME} 已退出，下次见！")
            return 0

        if question.casefold() in exit_words:
            output_func(f"{ASSISTANT_NAME} 已退出，下次见！")
            return 0
        if not question:
            continue

        try:
            with _ProgressIndicator(
                enabled=(output_func is print and sys.stdout.isatty()),
                initial_message="正在理解你的问题",
            ) as status:
                result = engine.ask(
                    question,
                    progress=status.update,
                    previous_result=previous_result,
                )
        except KeyboardInterrupt:
            output_func(f"\n{ASSISTANT_NAME} 已退出，下次见！")
            return 0
        except (RuntimeError, ValueError) as exc:
            output_func(
                f"\n{ASSISTANT_NAME}> 这次查询遇到了一点问题：{exc}\n"
                "你可以稍后再试，我会继续在这里等你。"
            )
            continue

        previous_result = result
        output_func(f"\n{ASSISTANT_NAME}>\n{result.answer}")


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
        print(f"\n{ASSISTANT_NAME} 已退出，下次见！")
        return 0
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        print(f"{action} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
