from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pdfplumber

from spi_command_rag.database.command_schema import (
    CommandKnowledge,
    DocumentReference,
    Parameter,
)


OPCODE_RE = re.compile(r"^0x[0-9A-Fa-f]{4}$")
SECTION_RE = re.compile(
    r"^(?P<section>\d+(?:\.\d+)+)\s+(?P<title>[A-Za-z][A-Za-z0-9 /()&-]+?)\s*$"
)
TABLE_CAPTION_RE = re.compile(r"^Table\s+\d+(?:-\d+)?\s*:", re.IGNORECASE)
FOOTER_RE = re.compile(
    r"^(?:LR1110|User Manual|UM\.LR1110|www\.semtech\.com|\d+\s+of\s+\d+|Semtech)$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class ParseResult:
    raw_document: dict[str, Any]
    commands: list[CommandKnowledge]

    def save_raw(self, output_path: str | Path) -> None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(self.raw_document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


@dataclass(slots=True)
class _SectionOccurrence:
    number: str
    title: str
    page: int
    description: str


class LR1110PDFParser:
    """Phase 1 parser optimized for Semtech LR1110 programming manuals.

    The LR1110 command index uses shaded cells without complete ruling lines.
    Generic table extraction therefore often returns only the header.  This
    parser anchors each logical row on its exact 16-bit opcode and uses the
    detected header positions to recover the four index columns.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        chip_name: str = "LR1110",
        vendor: str = "Semtech",
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.chip_name = chip_name.strip()
        self.vendor = vendor.strip()
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        if not self.chip_name:
            raise ValueError("chip_name cannot be empty")
        if not self.vendor:
            raise ValueError("vendor cannot be empty")

    def parse(self) -> ParseResult:
        pdf_hash = self._sha256(self.pdf_path)
        documents: list[dict[str, Any]] = []
        index_rows: list[dict[str, Any]] = []
        page_texts: list[str] = []

        with pdfplumber.open(self.pdf_path) as pdf:
            category = ""
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text(x_tolerance=2, y_tolerance=3) or ""
                page_texts.append(text)
                lines = self._clean_lines(text)
                title = self._detect_page_title(lines)
                new_category = self._detect_category(lines)
                if new_category:
                    category = new_category

                tables = self._extract_generic_tables(page)
                command_rows = self._extract_command_index(page, page_number, category)
                if command_rows:
                    index_rows.extend(command_rows)
                    tables.append(
                        {
                            "title": self._detect_table_title(lines),
                            "kind": "command_index",
                            "content": command_rows,
                        }
                    )

                documents.append(
                    {
                        "page": page_number,
                        "page_numbering": "pdf_1_based",
                        "type": "page",
                        "title": title,
                        "content": text,
                        "tables": tables,
                    }
                )

        if not index_rows:
            raise ValueError(
                "No command index rows were found. Confirm this is an LR1110 "
                "Programming Guide containing Command/Opcode/Parameters/Description."
            )

        occurrences = self._find_detail_sections(page_texts, index_rows)
        commands = self._build_commands(index_rows, occurrences, pdf_hash)
        raw_document = {
            "schema_version": "1.0",
            "parser": "LR1110PDFParser",
            "source": {
                "pdf_file": self.pdf_path.name,
                "sha256": pdf_hash,
                "chip_name": self.chip_name,
                "vendor": self.vendor,
                "page_count": len(documents),
            },
            "documents": documents,
        }
        return ParseResult(raw_document=raw_document, commands=commands)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _clean_lines(text: str) -> list[str]:
        return [" ".join(line.split()) for line in text.splitlines() if line.strip()]

    @staticmethod
    def _detect_page_title(lines: list[str]) -> str:
        for line in lines:
            match = SECTION_RE.match(line)
            if match:
                return f"{match.group('section')} {match.group('title')}"
        return ""

    @staticmethod
    def _detect_category(lines: list[str]) -> str:
        category = ""
        for line in lines:
            match = SECTION_RE.match(line)
            if match and match.group("title").lower().endswith("operations"):
                category = match.group("title").strip()
        return category

    @staticmethod
    def _detect_table_title(lines: list[str]) -> str:
        return next((line for line in lines if TABLE_CAPTION_RE.match(line)), "")

    @staticmethod
    def _extract_generic_tables(page: Any) -> list[dict[str, Any]]:
        extracted: list[dict[str, Any]] = []
        for table in page.extract_tables() or []:
            cleaned_rows = []
            for row in table:
                cleaned = [
                    " ".join((cell or "").split())
                    for cell in row
                ]
                if any(cleaned):
                    cleaned_rows.append(cleaned)
            if len(cleaned_rows) > 1:
                extracted.append(
                    {
                        "title": "",
                        "kind": "generic",
                        "content": cleaned_rows,
                    }
                )
        return extracted

    def _extract_command_index(
        self, page: Any, page_number: int, category: str
    ) -> list[dict[str, Any]]:
        words = page.extract_words(
            x_tolerance=2,
            y_tolerance=3,
            keep_blank_chars=False,
        )
        headers = self._find_index_headers(words)
        if not headers:
            return []

        rows: list[dict[str, Any]] = []
        horizontal_rules = sorted(
            {
                float(rect["top"])
                for rect in page.rects
                if rect.get("width", 0) > page.width * 0.55
                and rect.get("height", 99) < 2
            }
        )
        table_lefts = [
            float(rect["x0"])
            for rect in page.rects
            if rect.get("width", 0) > page.width * 0.55
        ]
        table_rights = [
            float(rect["x1"])
            for rect in page.rects
            if rect.get("width", 0) > page.width * 0.55
        ]
        table_left = min(table_lefts, default=0)
        table_right = max(table_rights, default=page.width)

        for header_index, header in enumerate(headers):
            segment_end = (
                headers[header_index + 1]["top"]
                if header_index + 1 < len(headers)
                else page.height - 70
            )
            header_bottom = max(item["bottom"] for item in header["words"]) + 1
            opcode_words = sorted(
                (
                    word
                    for word in words
                    if OPCODE_RE.fullmatch(word["text"])
                    and header_bottom < word["top"] < segment_end
                ),
                key=lambda item: (item["top"], item["x0"]),
            )
            if not opcode_words:
                continue

            table_category = self._category_before_header(
                page, header["top"], category
            )
            opcode_x = header["opcode"]["x0"]
            params_x = header["parameters"]["x0"]
            description_x = header["description"]["x0"]
            left = max(0, table_left)
            command_right = opcode_x - 3
            opcode_right = params_x - 3
            params_right = (
                header["parameters"]["x1"] + description_x
            ) / 2
            right = min(page.width, table_right)

            for index, opcode_word in enumerate(opcode_words):
                top, bottom = self._row_bounds(
                    opcode_words,
                    index,
                    opcode_word,
                    horizontal_rules,
                    header_bottom,
                    segment_end,
                )
                command = self._crop_text(
                    page, left, top, command_right, bottom
                )
                opcode_cell = self._crop_text(
                    page, command_right, top, opcode_right, bottom
                )
                parameters = self._crop_text(
                    page, opcode_right, top, params_right, bottom
                )
                description = self._crop_text(
                    page, params_right, top, right, bottom
                )
                opcode = opcode_word["text"]
                command = self._normalize_command_name(command)

                # The opcode anchor is authoritative. This protects against
                # crop artifacts and retains the source token byte-for-byte.
                if opcode not in opcode_cell:
                    opcode_cell = opcode
                if not command or not OPCODE_RE.fullmatch(opcode):
                    continue

                rows.append(
                    {
                        "Command": command,
                        "Opcode": opcode,
                        "Parameters": parameters or "---",
                        "Description": description,
                        "Category": table_category,
                        "PDFPage": page_number,
                    }
                )
        return rows

    @staticmethod
    def _find_index_headers(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates: dict[int, list[dict[str, Any]]] = {}
        for word in words:
            rounded_top = round(word["top"])
            candidates.setdefault(rounded_top, []).append(word)

        headers: list[dict[str, Any]] = []
        for line_words in candidates.values():
            by_text = {word["text"].lower(): word for word in line_words}
            required = {"command", "opcode", "parameters", "description"}
            if required.issubset(by_text):
                headers.append(
                    {
                        "top": min(item["top"] for item in line_words),
                        "words": line_words,
                        "command": by_text["command"],
                        "opcode": by_text["opcode"],
                        "parameters": by_text["parameters"],
                        "description": by_text["description"],
                    }
                )
        return sorted(headers, key=lambda item: item["top"])

    def _category_before_header(
        self, page: Any, header_top: float, fallback: str
    ) -> str:
        text = page.crop((0, 0, page.width, header_top)).extract_text(
            x_tolerance=2, y_tolerance=3
        )
        detected = self._detect_category(self._clean_lines(text or ""))
        return detected or fallback

    @staticmethod
    def _row_bounds(
        opcode_words: list[dict[str, Any]],
        index: int,
        opcode_word: dict[str, Any],
        horizontal_rules: list[float],
        header_bottom: float,
        segment_end: float,
    ) -> tuple[float, float]:
        above = [
            value
            for value in horizontal_rules
            if header_bottom - 3 <= value <= opcode_word["top"]
        ]
        below = [
            value
            for value in horizontal_rules
            if opcode_word["bottom"] <= value <= segment_end
        ]
        if above and below:
            return max(above) + 0.5, min(below) - 0.5

        previous_top = (
            opcode_words[index - 1]["top"] if index > 0 else header_bottom
        )
        next_top = (
            opcode_words[index + 1]["top"]
            if index + 1 < len(opcode_words)
            else min(segment_end, opcode_word["bottom"] + 42)
        )
        top = (
            header_bottom
            if index == 0
            else (previous_top + opcode_word["top"]) / 2
        )
        bottom = (
            min(segment_end, opcode_word["bottom"] + 42)
            if index + 1 == len(opcode_words)
            else (opcode_word["top"] + next_top) / 2
        )
        return top, bottom

    @staticmethod
    def _crop_text(
        page: Any, x0: float, top: float, x1: float, bottom: float
    ) -> str:
        if x1 <= x0 or bottom <= top:
            return ""
        text = page.crop((x0, top, x1, bottom)).extract_text(
            x_tolerance=2, y_tolerance=3
        )
        return " ".join((text or "").split())

    @staticmethod
    def _normalize_command_name(value: str) -> str:
        value = re.sub(r"\s+", "", value)
        value = re.sub(r"[^A-Za-z0-9_]", "", value)
        return value

    def _find_detail_sections(
        self,
        page_texts: list[str],
        index_rows: list[dict[str, Any]],
    ) -> dict[str, list[_SectionOccurrence]]:
        known = {row["Command"].lower(): row["Command"] for row in index_rows}
        occurrences: dict[str, list[_SectionOccurrence]] = {
            command: [] for command in known.values()
        }

        for page_number, text in enumerate(page_texts, start=1):
            lines = self._clean_lines(text)
            for position, line in enumerate(lines):
                match = SECTION_RE.match(line)
                if not match:
                    continue
                title = self._normalize_command_name(match.group("title"))
                canonical = known.get(title.lower())
                if canonical is None:
                    continue
                description_lines: list[str] = []
                for following in lines[position + 1 :]:
                    if TABLE_CAPTION_RE.match(following) or SECTION_RE.match(following):
                        break
                    if not FOOTER_RE.match(following):
                        description_lines.append(following)
                description = " ".join(description_lines).strip()
                occurrences[canonical].append(
                    _SectionOccurrence(
                        number=match.group("section"),
                        title=canonical,
                        page=page_number,
                        description=description,
                    )
                )
        return occurrences

    def _build_commands(
        self,
        index_rows: Iterable[dict[str, Any]],
        occurrences: dict[str, list[_SectionOccurrence]],
        pdf_hash: str,
    ) -> list[CommandKnowledge]:
        commands: list[CommandKnowledge] = []
        seen_ids: set[str] = set()
        for row in index_rows:
            opcode = row["Opcode"]
            command_id = f"{self.chip_name}_CMD_{opcode[2:].upper()}"
            if command_id in seen_ids:
                continue
            seen_ids.add(command_id)

            details = occurrences.get(row["Command"], [])
            detail = details[0] if details else None
            description = (detail.description if detail else "") or row["Description"]
            parameters = self._parse_parameters(row["Parameters"])
            request_parts = [opcode]
            request_parts.extend(item.raw for item in parameters)

            commands.append(
                CommandKnowledge(
                    chip_name=self.chip_name,
                    vendor=self.vendor,
                    command_id=command_id,
                    command_name=row["Command"],
                    opcode=opcode,
                    category=row["Category"],
                    description_en=description,
                    document_reference=DocumentReference(
                        index_page=row["PDFPage"],
                        detail_section=detail.number if detail else "",
                        detail_page_start=detail.page if detail else 0,
                        detail_page_end=detail.page if detail else 0,
                        pdf_file=self.pdf_path.name,
                    ),
                    parameters={"input": parameters, "output": []},
                    spi_transaction={
                        "request": " ".join(request_parts),
                        "response": "",
                    },
                    source={
                        "pdf_file": self.pdf_path.name,
                        "pdf_sha256": pdf_hash,
                    },
                    generated_by=None,
                    field_provenance={
                        "command_name": "pdf_parser",
                        "opcode": "pdf_parser_exact",
                        "category": "pdf_parser",
                        "description_en": "pdf_parser",
                        "document_reference": "pdf_parser",
                        "parameters.input": "pdf_parser",
                    },
                )
            )
        return commands

    @staticmethod
    def _parse_parameters(raw: str) -> list[Parameter]:
        if not raw or raw.strip("- ").lower() in {"", "none", "n/a"}:
            return []
        chunks = re.split(r"\s*,\s*|\s+(?=[A-Z][A-Za-z0-9_]*(?:\(|\[))", raw)
        parameters: list[Parameter] = []
        seen: set[str] = set()
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk or chunk == "---":
                continue
            name_match = re.match(r"([A-Za-z][A-Za-z0-9_]*)", chunk)
            if not name_match:
                continue
            name = name_match.group(1)
            if name not in seen:
                parameters.append(Parameter(name=name, raw=chunk))
                seen.add(name)
        return parameters
