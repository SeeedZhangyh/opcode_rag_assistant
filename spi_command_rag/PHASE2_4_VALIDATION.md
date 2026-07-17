# Phase 2-4 验证报告

验证日期：2026-07-17

## Phase 2：GLM-5.2 知识增强

- 输入命令：84
- 成功增强：84
- API 失败：0
- `generated_by: GLM5.2`：84
- AI 新补且经原文验证的详情引用：3
- 原始 Command 变化：0
- 原始 Opcode 变化：0
- 原始索引页变化：0
- 原有确定性详情引用变化：0

全库审计工具：

```powershell
.\.venv\Scripts\python.exe -m spi_command_rag.scripts.audit_knowledge `
  --before spi_command_rag\data\knowledge\backups\commands_before_glm.json `
  --current spi_command_rag\data\knowledge\commands.json `
  --raw spi_command_rag\data\raw\extracted.json
```

审计结果：`passed: true`，`errors: []`。

## Phase 3：Embedding-3 与 ChromaDB

- Embedding 模型：`zhipu:embedding-3`
- 向量维度：1024
- ChromaDB：1.5.9，PersistentClient
- 首次构建：84 upsert，0 unchanged
- 第二次构建：0 upsert，84 unchanged
- 过期记录：0

输出：

- `data/knowledge/command_embedding.json`
- `vector/chroma_db/`

## Phase 4：查询验收

| 用户问题 | Vector Top-1 | 最终 Command | Opcode | 距离 | 结果 |
|---|---|---|---|---:|---|
| 读取RX缓存 | ReadBuffer8 | ReadBuffer8 | 0x010A | 0.2969 | 通过 |
| 设置AES KEY | CryptoSetKey | CryptoSetKey | 0x0502 | 0.2620 | 通过 |
| 清空接收缓存 | ClearRxBuffer | ClearRxBuffer | 0x010B | 0.3166 | 通过 |
| 打开咖啡机并制作拿铁 | SetStandby | 无 | - | 0.5586 | 正确返回无答案 |

知识库外查询输出：

```text
知识库没有找到可靠答案。
```

## 自动测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s spi_command_rag\tests -v
```

结果：10/10 通过。

覆盖范围：

- LR1110 真实 PDF 解析
- 三条目标命令与 Opcode
- GLM 修改 Opcode 拒绝逻辑
- AI 字段来源标记
- 确定性 PDF 引用保护
- Command-only Embedding
- Chroma 增量索引
- 三条中文查询
- 候选外命令拒绝
- 知识库外问题无答案保护
