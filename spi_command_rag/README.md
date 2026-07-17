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
助手已启动，请提问。输入 exit、quit 或“退出”结束，按 Ctrl+C 也可退出。

你> 读取RX缓存

助手>
Command:
ReadBuffer8

Opcode:
0x010A

功能:
...

参数:
...

PDF章节:
Section 3.6.5, Page 29

你> exit
助手已退出。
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

## 管理命令

解析 PDF 并更新命令知识库：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py phase1
```

使用 GLM-5.2 增强尚未处理的命令：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py enrich --continue-on-error
```

构建或增量更新 Embedding 与 ChromaDB：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py build-index
```

执行一次查询并输出 JSON：

```powershell
.\.venv\Scripts\python.exe spi_command_rag\main.py query "读取接收缓存"
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s spi_command_rag\tests -v
```
