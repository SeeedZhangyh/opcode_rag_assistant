from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def parameter_names(command: dict[str, Any], direction: str) -> set[str]:
    return {
        str(item.get("name", ""))
        for item in command.get("parameters", {}).get(direction, [])
        if item.get("name")
    }


def audit(
    before_path: Path,
    current_path: Path,
    raw_path: Path,
) -> dict[str, Any]:
    before_payload = json.loads(before_path.read_text(encoding="utf-8"))
    current_payload = json.loads(current_path.read_text(encoding="utf-8"))
    raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
    before = {
        item["command_id"]: item for item in before_payload.get("commands", [])
    }
    current = {
        item["command_id"]: item for item in current_payload.get("commands", [])
    }
    pages = {
        int(item["page"]): item.get("content", "")
        for item in raw_payload.get("documents", [])
    }
    errors: list[str] = []
    warnings: list[str] = []
    filled_references = 0

    if set(before) != set(current):
        errors.append("Command ID set changed after enrichment")

    known_names = {item["command_name"] for item in current.values()}
    for command_id in sorted(set(before) & set(current)):
        old = before[command_id]
        new = current[command_id]
        for immutable in ("command_id", "command_name", "opcode"):
            if old.get(immutable) != new.get(immutable):
                errors.append(
                    f"{command_id}: immutable {immutable} changed: "
                    f"{old.get(immutable)!r} -> {new.get(immutable)!r}"
                )
        old_ref = old.get("document_reference") or {}
        new_ref = new.get("document_reference") or {}
        if old_ref.get("index_page") != new_ref.get("index_page"):
            errors.append(f"{command_id}: index_page changed")
        if old_ref.get("detail_section"):
            for field in (
                "detail_section",
                "detail_page_start",
                "detail_page_end",
            ):
                if old_ref.get(field) != new_ref.get(field):
                    errors.append(
                        f"{command_id}: deterministic reference {field} changed"
                    )
        elif new_ref.get("detail_section"):
            filled_references += 1
            page = int(new_ref.get("detail_page_start") or 0)
            evidence = pages.get(page, "")
            if (
                new_ref["detail_section"] not in evidence
                or new["command_name"] not in evidence
            ):
                errors.append(
                    f"{command_id}: AI-filled reference is not grounded on page {page}"
                )
            generator = new.get("generated_by")
            if new.get("field_provenance", {}).get(
                "document_reference.detail"
            ) != generator:
                errors.append(
                    f"{command_id}: AI-filled reference lacks model provenance"
                )

        generator = new.get("generated_by")
        if not isinstance(generator, str) or not generator.strip():
            errors.append(f"{command_id}: command lacks generated_by marker")
        for field in ("command_name_cn", "description_cn"):
            if not str(new.get(field, "")).strip():
                errors.append(f"{command_id}: {field} is empty")
        if not new.get("keywords"):
            errors.append(f"{command_id}: keywords are empty")

        old_inputs = parameter_names(old, "input")
        new_inputs = parameter_names(new, "input")
        if not old_inputs.issubset(new_inputs):
            errors.append(f"{command_id}: PDF input parameters were removed")
        for direction in ("input", "output"):
            for parameter in new.get("parameters", {}).get(direction, []):
                if parameter.get("name") not in parameter_names(old, direction):
                    if parameter.get("generated_by") != generator:
                        errors.append(
                            f"{command_id}: AI {direction} parameter "
                            f"{parameter.get('name')} lacks marker"
                        )

        invalid_relations = set(
            new.get("relations", {}).get("related_commands", [])
        ) - known_names
        if invalid_relations:
            errors.append(
                f"{command_id}: unknown related commands "
                f"{sorted(invalid_relations)}"
            )
        if len(new.get("keywords", [])) > 12:
            warnings.append(f"{command_id}: more than 12 keywords")

    return {
        "before_commands": len(before),
        "current_commands": len(current),
        "ai_enriched": sum(
            bool(item.get("generated_by")) for item in current.values()
        ),
        "models": sorted(
            {
                str(item["generated_by"])
                for item in current.values()
                if item.get("generated_by")
            }
        ),
        "ai_filled_references": filled_references,
        "errors": errors,
        "warnings": warnings,
        "passed": not errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.before, args.current, args.raw)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
