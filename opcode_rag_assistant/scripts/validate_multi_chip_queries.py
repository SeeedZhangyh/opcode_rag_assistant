from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from opcode_rag_assistant.main import PROJECT_DIR, _load_config, _query_engine


@dataclass(frozen=True)
class QueryCase:
    question: str
    expected_command_id: str


ONLINE_CASES = [
    QueryCase("LR2021 如何读取无线接收 FIFO 数据？", "LR2021_CMD_0001"),
    QueryCase("让 LR2021 进入低功耗睡眠模式", "LR2021_CMD_0127"),
    QueryCase("设置 LR2021 的 LoRa 扩频因子和带宽", "LR2021_CMD_0220"),
    QueryCase("使用 LR2021 发送蓝牙低功耗数据包", "LR2021_CMD_0262"),
    QueryCase("配置 LR2021 的 Wi-SUN 数据包参数", "LR2021_CMD_0271"),
    QueryCase("读取 LR2021 的测距结果", "LR2021_CMD_027A"),
    QueryCase("配置 LR2021 的 OOK 检测器", "LR2021_CMD_0288"),
    QueryCase("启动 LR2021 的 Z-Wave 扫描", "LR2021_CMD_029D"),
    QueryCase(
        "配置 LR2021 的 IEEE 802.15.4 OQPSK 参数",
        "LR2021_CMD_029F",
    ),
    QueryCase("LR1110 读取 RX 缓存", "LR1110_CMD_010A"),
    QueryCase("LR1110 设置 AES KEY", "LR1110_CMD_0502"),
    QueryCase("LR1110 清空接收缓存", "LR1110_CMD_010B"),
    QueryCase("让 LR1110 连续发送 CW 载波", "LR1110_CMD_0219"),
    QueryCase("让 SX1262 进入发射模式", "SX1262_CMD_83"),
    QueryCase("设置 SX1262 的发射功率和斜坡时间", "SX1262_CMD_8E"),
    QueryCase("读取 SX1262 接收缓冲区状态", "SX1262_CMD_13"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run online command-query validation.")
    parser.add_argument(
        "--chip",
        choices=("LR1110", "LR2021", "SX1262"),
        help="Only send validation queries for the selected chip.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cases = ONLINE_CASES
    if args.chip:
        command_prefix = f"{args.chip}_CMD_"
        cases = [
            case
            for case in ONLINE_CASES
            if case.expected_command_id.startswith(command_prefix)
        ]

    config = _load_config(PROJECT_DIR / "config" / "config.yaml")
    engine = _query_engine(config)
    results = []
    failures = []

    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case.question}", flush=True)
        result = engine.ask(
            case.question,
            progress=lambda message: print(f"  - {message}", flush=True),
        )
        passed = result.selected_command_id == case.expected_command_id
        record = {
            "question": case.question,
            "expected": case.expected_command_id,
            "actual": result.selected_command_id,
            "passed": passed,
        }
        results.append(record)
        if not passed:
            failures.append(record)
        print(
            f"  => {result.selected_command_id or 'NO_SINGLE_COMMAND'} "
            f"({'PASS' if passed else 'FAIL'})",
            flush=True,
        )

    payload = {
        "total": len(results),
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "failures": failures,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
