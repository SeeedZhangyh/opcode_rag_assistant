from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


OPCODE_PATTERN = re.compile(r"^0x[0-9A-Fa-f]{2}(?:[0-9A-Fa-f]{2})?$")


@dataclass(slots=True)
class DocumentReference:
    index_page: int
    detail_section: str = ""
    detail_page_start: int = 0
    detail_page_end: int = 0
    page_numbering: str = "pdf_1_based"
    pdf_file: str = ""


@dataclass(slots=True)
class Parameter:
    name: str
    raw: str
    generated_by: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameter":
        return cls(
            name=str(data.get("name", "")),
            raw=str(data.get("raw", "")),
            generated_by=data.get("generated_by"),
        )


@dataclass(slots=True)
class CommandKnowledge:
    chip_name: str
    vendor: str
    command_id: str
    command_name: str
    opcode: str
    category: str = ""
    command_name_cn: str = ""
    description_en: str = ""
    description_cn: str = ""
    keywords: list[str] = field(default_factory=list)
    document_reference: DocumentReference | dict[str, Any] = field(
        default_factory=lambda: DocumentReference(index_page=0)
    )
    parameters: dict[str, list[Parameter | dict[str, str]]] = field(
        default_factory=lambda: {"input": [], "output": []}
    )
    spi_transaction: dict[str, str] = field(
        default_factory=lambda: {"request": "", "response": ""}
    )
    relations: dict[str, list[str]] = field(
        default_factory=lambda: {"related_commands": [], "related_concepts": []}
    )
    source: dict[str, str] = field(default_factory=dict)
    generated_by: str | None = None
    field_provenance: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.chip_name.strip():
            raise ValueError("chip_name cannot be empty")
        if not self.command_name.strip():
            raise ValueError("command_name cannot be empty")
        if not OPCODE_PATTERN.fullmatch(self.opcode):
            raise ValueError(
                f"Invalid opcode {self.opcode!r}; expected the exact PDF form "
                "0xNN or 0xNNNN"
            )
        expected_id = f"{self.chip_name}_CMD_{self.opcode[2:].upper()}"
        if self.command_id != expected_id:
            raise ValueError(
                f"command_id {self.command_id!r} does not match {expected_id!r}"
            )
        if self.generated_by is not None and (
            not isinstance(self.generated_by, str)
            or not self.generated_by.strip()
            or len(self.generated_by) > 128
        ):
            raise ValueError(
                "generated_by must be null or a non-empty model label"
            )
        for direction in ("input", "output"):
            for parameter in self.parameters.get(direction, []):
                marker = (
                    parameter.generated_by
                    if isinstance(parameter, Parameter)
                    else parameter.get("generated_by")
                )
                if marker is not None and (
                    not isinstance(marker, str)
                    or not marker.strip()
                    or len(marker) > 128
                ):
                    raise ValueError(
                        f"Invalid generated_by on {direction} parameter: {marker!r}"
                    )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CommandKnowledge":
        reference_data = data.get("document_reference") or {"index_page": 0}
        reference = DocumentReference(**reference_data)
        raw_parameters = data.get("parameters") or {}
        parameters = {
            direction: [
                Parameter.from_dict(item) if isinstance(item, dict) else item
                for item in raw_parameters.get(direction, [])
            ]
            for direction in ("input", "output")
        }
        command = cls(
            chip_name=str(data.get("chip_name", "")),
            vendor=str(data.get("vendor", "")),
            command_id=str(data.get("command_id", "")),
            command_name=str(data.get("command_name", "")),
            opcode=str(data.get("opcode", "")),
            category=str(data.get("category", "")),
            command_name_cn=str(data.get("command_name_cn", "")),
            description_en=str(data.get("description_en", "")),
            description_cn=str(data.get("description_cn", "")),
            keywords=[str(item) for item in data.get("keywords", [])],
            document_reference=reference,
            parameters=parameters,
            spi_transaction=dict(data.get("spi_transaction") or {}),
            relations=dict(data.get("relations") or {}),
            source=dict(data.get("source") or {}),
            generated_by=data.get("generated_by"),
            field_provenance=dict(data.get("field_provenance") or {}),
        )
        command.validate()
        return command


@dataclass(slots=True)
class CommandKnowledgeDatabase:
    commands: list[CommandKnowledge] = field(default_factory=list)
    schema_version: str = "1.0"
    phase: str = "phase1_pdf_extraction"

    @classmethod
    def load(cls, input_path: str | Path) -> "CommandKnowledgeDatabase":
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"Knowledge database not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        commands = [
            CommandKnowledge.from_dict(item)
            for item in payload.get("commands", [])
        ]
        return cls(
            commands=commands,
            schema_version=str(payload.get("schema_version", "1.0")),
            phase=str(payload.get("phase", "phase1_pdf_extraction")),
        )

    def to_dict(self) -> dict[str, Any]:
        ordered = sorted(
            self.commands,
            key=lambda item: (item.chip_name, int(item.opcode[2:], 16), item.command_name),
        )
        return {
            "schema_version": self.schema_version,
            "phase": self.phase,
            "commands": [command.to_dict() for command in ordered],
        }

    def save(self, output_path: str | Path, merge: bool = True) -> None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()

        if merge and output.exists():
            existing = json.loads(output.read_text(encoding="utf-8"))
            old_commands = existing.get("commands", [])
            new_by_id = {item["command_id"]: item for item in payload["commands"]}

            for old in old_commands:
                command_id = old.get("command_id")
                if command_id not in new_by_id:
                    new_by_id[command_id] = old
                    continue
                old_opcode = old.get("opcode")
                new_opcode = new_by_id[command_id].get("opcode")
                if old_opcode != new_opcode:
                    raise ValueError(
                        f"Refusing to change original opcode for {command_id}: "
                        f"{old_opcode!r} -> {new_opcode!r}"
                    )
                if (
                    old.get("generated_by")
                    and new_by_id[command_id].get("generated_by") is None
                ):
                    self._carry_ai_enrichment(
                        old=old,
                        new=new_by_id[command_id],
                    )

            payload["commands"] = sorted(
                new_by_id.values(),
                key=lambda item: (
                    item.get("chip_name", ""),
                    int(item["opcode"][2:], 16),
                    item.get("command_name", ""),
                ),
            )

        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(serialized)
            temp_name = handle.name
        os.replace(temp_name, output)

    @staticmethod
    def _carry_ai_enrichment(old: dict[str, Any], new: dict[str, Any]) -> None:
        for field_name in (
            "command_name_cn",
            "description_cn",
            "keywords",
            "relations",
            "generated_by",
        ):
            new[field_name] = old.get(field_name, new.get(field_name))
        old_parameters = old.get("parameters") or {}
        new_parameters = new.setdefault("parameters", {"input": [], "output": []})
        if old_parameters.get("output"):
            new_parameters["output"] = old_parameters["output"]
        old_provenance = old.get("field_provenance") or {}
        generator = old.get("generated_by")
        new.setdefault("field_provenance", {}).update(
            {
                key: value
                for key, value in old_provenance.items()
                if value == generator
            }
        )
