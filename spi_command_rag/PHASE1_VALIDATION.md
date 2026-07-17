# Phase 1 验证报告

验证日期：2026-07-17

## 输入

- Semtech LR1110 User Manual Rev 1.0
- 130 个 PDF 页
- SHA-256：`4c32d9057f38f8329bdc5614593275140cd69fe1a7c6ab9bba339d78149b7db3`

## 结果

- 提取命令：84
- 唯一 Opcode：84
- 唯一命令名：84
- 合法命令名：84
- 自动关联详细章节：70
- AI 生成字段：0

## 目标案例

| Command | Opcode | 输入参数 | 索引页 | 详细章节 | 详情页 |
|---|---|---|---:|---|---:|
| ReadBuffer8 | 0x010A | Offset, Len | 119 | 3.6.5 | 29 |
| CryptoSetKey | 0x0502 | KeyID, Key | 124 | 12.3.2 | 107 |
| ClearRxBuffer | 0x010B | - | 119 | 3.6.6 | 29 |

## 自动测试

`python -m unittest spi_command_rag.tests.test_phase1 -v`

结果：4 项测试全部通过。

## Phase 1 边界

- 中文名称、中文描述和中文关键词仍为空。
- `generated_by` 均为 `null`。
- 14 条未自动关联详情页的命令保留索引页、Opcode、参数和英文描述，等待 Phase 2
  或后续确定性规则补全。
- SPI response 尚未结构化；目前仅保存从索引表确定性恢复的 request 摘要。
