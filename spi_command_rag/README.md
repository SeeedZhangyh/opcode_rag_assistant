# SPI Command RAG Knowledge Assistant

面向芯片 Programming Guide 的 SPI 命令知识抽取与中文 RAG 查询工具。
当前针对 Semtech LR1110 优化，支持多芯片 PDF 增量导入。

## 最简单的使用方式

在项目根目录 `H:\code\rag_assistant` 打开 PowerShell，执行一条命令：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py
```

启动后直接提问：

```text
Opcode RAG Assistant 已启动，嗨，我已经准备好啦！
你可以查询命令功能、Command、Opcode、参数和 PDF 位置。

You> LR1110 中 0x020E 是什么命令？

Opcode RAG Assistant | 正在检索 LR1110 命令知识库...

Opcode RAG Assistant>
芯片:
LR1110

Command:
SetPacketType

Opcode:
0x020E

功能:
...

参数:
...

PDF章节:
Section 8.1.1, Page 50

You> exit
Opcode RAG Assistant 已退出，下次见！
```

支持以下退出方式：

- 输入 `exit`、`quit`、`q` 或 `退出`
- 按 `Ctrl+C`

也可以显式执行交互子命令：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py chat
```

## 首次安装

要求 Python 3.10 或更高版本：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r spi_command_rag\requirements.txt
```

复制 API 配置示例：

```powershell
Copy-Item spi_command_rag\.env.example spi_command_rag\.env
```

然后编辑 `spi_command_rag\.env`：

```dotenv
ZHIPUAI_API_KEY=你的智谱开放平台APIKey
```

不要把真实 API Key 写入源码、`config.yaml` 或知识库 JSON。

## 数据处理 Pipeline

```text
PDF
  -> Phase 1: PDF Parser
  -> data/raw/extracted.json
  -> data/knowledge/commands.json
  -> Phase 2: GLM-5.2 中文知识增强
  -> Phase 3: Command-level Embedding + ChromaDB
  -> Phase 4: Vector Search + GLM-5.2 回答
```

系统只对单条命令知识做 Embedding，不对整个 PDF 直接做 Embedding。
`commands.json` 是主要知识源，并保留原始 Opcode 和 PDF 页码引用。

## 可以怎样提问

```text
读取 RX 缓存需要什么命令？
LR1110 的 0x020E 是什么命令？
SetPacketType 是做什么的？
LR1110 有多少条命令？
你支持哪些芯片？
你能做些什么？
```

功能查询走向量检索与 GLM-5.2 候选选择；Opcode 和完整 Command 名称
会优先走精确查询。手册没有依据的内容不会由模型补写。

对于口语、缩写和中英文混合问题，系统会先用 GLM-5.2 做检索意图归一化，
例如把“一直发载波做测试”扩展为“连续波发射 / CW / 发射测试”，再进行
Embedding 和向量检索。这个步骤只优化召回，不允许生成最终 Command 或
Opcode；最终结果仍必须来自本地候选命令和 `commands.json`。

交互界面的状态提示由真实 Pipeline 阶段驱动，不会按定时器轮播固定句子。
根据问题类型，可能依次显示：

```text
正在理解你的问题
正在提炼检索关键词
正在检索 LR1110 命令知识库
已找到候选命令，正在核对手册依据
命令已确认，正在整理回答
```

基础问答或 Opcode 精确查询通常会立即完成，因此不会刻意延长动画。

## 管理命令

解析 PDF 并更新命令知识库：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py phase1
```

默认写入按芯片隔离的目录：

```text
data/chips/
  lr1110/
    raw/extracted.json
    knowledge/commands.json
    knowledge/command_embedding.json
  lr2021/
    raw/extracted.json
    knowledge/commands.json
    knowledge/command_embedding.json
```

使用 GLM-5.2 增强尚未处理的命令：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py enrich --continue-on-error
```

构建或增量更新 Embedding 与 ChromaDB：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py build-index
```

### 更新同一芯片手册

同一芯片的新版本 PDF 会与该芯片原有 `commands.json` 增量合并：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py phase1 `
  --pdf D:\manuals\LR1110-new.pdf `
  --chip-name LR1110 `
  --vendor Semtech
```

新命令会增加；已有命令会使用新版 PDF 提取结果，并保留可复用的 GLM
增强字段。原始 Opcode 不允许被 AI 改写。

### 增加另一个芯片

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py phase1 `
  --pdf D:\manuals\LR2021.pdf `
  --chip-name LR2021 `
  --vendor Semtech

.\.venv\Scripts\python.exe spi_command_rag\main.py enrich `
  --chip-name LR2021 `
  --continue-on-error

.\.venv\Scripts\python.exe spi_command_rag\main.py build-index `
  --chip-name LR2021
```

不同芯片允许使用相同 Opcode，因为 Command ID、JSON 文件和增量清理范围
都按芯片隔离。查询中带芯片型号时会直接路由到对应芯片；未带型号且存在多个
精确匹配时，会列出所有匹配并请用户指定芯片。

当前 PDF Parser 的版式规则针对 LR1110 Programming Guide 优化。接入版式差异
较大的新芯片手册时，需要为该手册增加或调整 Parser Profile，再执行上述流程。

执行一次查询并输出 JSON：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py query "读取接收缓存"
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s spi_command_rag\tests -v
```
