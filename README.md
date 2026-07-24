# Opcode RAG Assistant

面向芯片 Datasheet / Programming Guide 的 Command 知识提取与自然语言查询工具。

当前内置知识库：

- Semtech LR1110：146 条命令（User Manual Rev 2.3）
- Semtech LR2021：139 条命令
- Semtech SX1262：41 条命令（SX1261/2 Datasheet Rev 2.2）

## 背景

芯片命令通常散落在 Programming Guide 的命令索引、详细章节、参数表和时序说明中。
开发人员为了确认一个功能，往往需要反复搜索 Command、Opcode、输入输出参数以及 PDF
页码。中文功能描述与英文命令名之间也缺少直接映射。

## 要解决的问题

- 中文需求难以直接对应英文 Command。
- 相同 Opcode 在不同芯片中可能表示不同命令。
- 命令索引与详细章节需要建立可靠关联。
- 大模型容易补写手册没有提供的内容，甚至修改 Opcode。
- 整本 PDF 直接向量化噪声较大，也不利于增量维护。

## 解决方案

项目使用“结构化 JSON 主库 + Command 级向量索引 + 可配置 AI 模型”的 RAG 流程：

```text
PDF
  -> PDF Parser
  -> Raw Document JSON
  -> AI Knowledge Enrichment
  -> data/chips/<chip>/knowledge/commands.json
  -> Command-level Embedding
  -> ChromaDB
  -> CLI Conversation
```

设计原则：

- `commands.json` 是主要知识源，不把整个 PDF 直接做 Embedding。
- Command、Opcode 和确定性 PDF 引用不允许由模型修改。
- AI 生成内容通过 `generated_by` 和 `field_provenance` 标记来源。
- 每款芯片独立保存知识数据，相同 Opcode 可以跨芯片共存。
- 用户未指定芯片且存在多个候选时，先澄清；下一轮只回复芯片型号即可从已检索
  候选中直接选择，不重复调用模型和向量检索。

## 主要功能

- PDF 文本、表格、页码和章节标题提取。
- 命令索引与详细章节关联。
- 中文名称、描述、关键词和参数的 AI 增强。
- ChromaDB 增量索引。
- 中文功能查 Command / Opcode。
- 根据 Command 或 Opcode 反向查询功能、参数和 PDF 位置。
- LR1110、LR2021、SX1262 多芯片过滤与歧义处理。
- 支持智谱、DeepSeek 和自定义 OpenAI-compatible 中转站。
- 支持独立配置对话模型与 Embedding 服务。

## 仓库结构

```text
rag_assistant/
├── README.md
├── .gitignore
└── opcode_rag_assistant/
    ├── main.py
    ├── requirements.txt
    ├── .env.example
    ├── config/
    │   └── config.yaml
    ├── parser/
    ├── extractor/
    ├── database/
    ├── embedding/
    ├── query/
    ├── vector/
    ├── scripts/
    ├── tests/
    └── data/
        ├── pdf/                   
        └── chips/
            ├── lr1110/
            │   ├── raw/extracted.json
            │   └── knowledge/commands.json
            ├── lr2021/
            │   ├── raw/extracted.json
            │   └── knowledge/commands.json
            └── sx1262/
                ├── raw/extracted.json
                └── knowledge/commands.json
```

以下内容属于本地环境或可再生成产物，不应提交：

- `.venv/`
- `.env`
- `data/pdf/*.pdf`
- `vector/chroma_db/`
- `command_embedding.json`
- `__pycache__/`

## 环境要求

- Python 3.10+
- Windows、Linux 或 macOS
- 可访问所配置的模型与 Embedding API
- 解析 PDF 时需要合法获取对应芯片手册

## 环境搭建

以下命令均在仓库根目录执行。

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r opcode_rag_assistant\requirements.txt
Copy-Item opcode_rag_assistant\.env.example opcode_rag_assistant\.env
```
### Windows CMD

```cmd
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r opcode_rag_assistant\requirements.txt
copy /y opcode_rag_assistant\.env.example opcode_rag_assistant\.env
```

编辑 `opcode_rag_assistant/.env`，填写实际使用的 API Key。不要把 `.env` 提交到 Git。

### Linux / macOS

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r opcode_rag_assistant/requirements.txt
cp opcode_rag_assistant/.env.example opcode_rag_assistant/.env
```

## 模型配置

主配置文件是 `opcode_rag_assistant/config/config.yaml`。

对话模型和 Embedding 分开配置。这样可以使用 DeepSeek 负责问题理解与候选选择，
同时继续使用智谱 Embedding-3 或本地 BGE 生成向量。

### 方案一：智谱 GLM-5.2 + Embedding-3

`.env`：

```dotenv
ZHIPUAI_API_KEY=your_api_key
```

`config.yaml`：

```yaml
llm:
  provider: zhipu
  api_key_env: ZHIPUAI_API_KEY
  base_url: https://open.bigmodel.cn/api/paas/v4
  model: glm-5.2
  thinking: disabled
  response_format: json_object

embedding:
  provider: zhipu
  api_key_env: ZHIPUAI_API_KEY
  base_url: https://open.bigmodel.cn/api/paas/v4
  model: embedding-3
  dimensions: 1024
  batch_size: 64
  send_dimensions: true
```

### 方案二：DeepSeek + 智谱 Embedding

DeepSeek 官方 API 使用 OpenAI Chat Completions 兼容接口。当前推荐模型示例使用
`deepseek-v4-flash`；模型名称可能变化，请以
[DeepSeek 官方模型列表](https://api-docs.deepseek.com/quick_start/pricing)为准。

`.env`：

```dotenv
DEEPSEEK_API_KEY=your_deepseek_key
ZHIPUAI_API_KEY=your_zhipu_key
```

`config.yaml`：

```yaml
llm:
  provider: deepseek
  api_key_env: DEEPSEEK_API_KEY
  base_url: https://api.deepseek.com
  model: deepseek-v4-flash
  thinking: null
  response_format: json_object

embedding:
  provider: zhipu
  api_key_env: ZHIPUAI_API_KEY
  base_url: https://open.bigmodel.cn/api/paas/v4
  model: embedding-3
  dimensions: 1024
  batch_size: 64
  send_dimensions: true
```

DeepSeek 对话服务与 Embedding 服务是两个独立配置，不要把 DeepSeek Base URL
直接用于 Embedding，除非所使用的中转站明确提供兼容的 `/embeddings` 接口。

### 方案三：OpenAI-compatible 中转站

`.env`：

```dotenv
RELAY_API_KEY=your_relay_key
RELAY_EMBEDDING_API_KEY=your_embedding_key
```

`config.yaml`：

```yaml
llm:
  provider: openai_compatible
  api_key_env: RELAY_API_KEY
  base_url: https://your-relay.example.com/v1
  model: your-chat-model
  thinking: null
  response_format: json_object
  # 某些中转站要求额外 Header 时启用：
  # extra_headers:
  #   X-Project: opcode-rag-assistant

embedding:
  provider: openai_compatible
  api_key_env: RELAY_EMBEDDING_API_KEY
  base_url: https://your-embedding-relay.example.com/v1
  model: your-embedding-model
  dimensions: 1024
  batch_size: 64
  send_dimensions: true
```

兼容性说明：

- Base URL 不要以 `/chat/completions` 或 `/embeddings` 结尾，程序会自动追加路径。
- 中转站不支持 `response_format` 时，将其设置为 `null`。
- 服务不接受 `dimensions` 参数时，将 `send_dimensions` 设置为 `false`，但
  `dimensions` 仍须填写模型实际输出维度。
- 更换 Embedding 模型或维度时，应修改 `vector_database.collection_name`，
  并重新构建所有芯片索引。

### 方案四：本地 BGE Embedding

安装可选依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install "sentence-transformers>=3,<6"
```

配置：

```yaml
embedding:
  provider: local_bge
  model: BAAI/bge-large-zh-v1.5
  batch_size: 16
```

本地模型首次运行通常需要下载权重。

## 使用步骤

先 git clone 下载到本地。

LR1110、LR2021 和 SX1262 的结构化知识已经包含在仓库中：

```text
opcode_rag_assistant/data/chips/lr1110/knowledge/commands.json
opcode_rag_assistant/data/chips/lr2021/knowledge/commands.json
opcode_rag_assistant/data/chips/sx1262/knowledge/commands.json
```

因此，从 Git 克隆后不需要重新解析这三份 PDF。LR1110、LR2021 和 SX1262
均已包含结构化命令、PDF 引用和普通 GLM 知识增强结果，可用于精确查询和中文功能
语义检索。

1. 创建 Python 虚拟环境并安装依赖。
2. 配置对话模型和 Embedding API Key。
3. 为 LR1110、LR2021、SX1262 各执行一次 `build-index`，在本地生成 ChromaDB。
4. 执行 `opcode_rag_assistant/main.py` 进入对话。

只有以下情况才需要重新放入并解析 PDF：

- 导入新的芯片型号。
- 芯片手册版本更新，需要刷新命令数据。
- 修改 Parser 后需要重新验证提取结果。

ChromaDB 没有提交到 Git，是因为它与 Embedding 模型、向量维度和本地数据库版本绑定；
保留结构化 JSON、让使用者按自己的 Embedding 配置重建索引更可靠。

## 首次构建向量索引

首次克隆后，根据当前 Embedding 配置为三款芯片建立索引：

### Windows

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py build-index --chip-name LR1110
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py build-index --chip-name LR2021
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py build-index --chip-name SX1262
```

### Linux / macOS

```bash
./.venv/bin/python opcode_rag_assistant/main.py build-index --chip-name LR1110
./.venv/bin/python opcode_rag_assistant/main.py build-index --chip-name LR2021
./.venv/bin/python opcode_rag_assistant/main.py build-index --chip-name SX1262
```

## 启动对话

Windows：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py
```

Linux / macOS：

```bash
./.venv/bin/python opcode_rag_assistant/main.py
```

启动后直接提问：

```text
You> 读取 LR1110 的 RX 缓存
You> 2021 的校准命令是什么
You> 在 LR2021 中 0x0208 是什么命令
You> SetSleep 是做什么的
You> 当前支持多少款芯片
```

退出方式：

- 输入 `exit`
- 输入 `quit`
- 输入 `退出`
- 按 `Ctrl+C`

### 多芯片澄清

```text
You> 0x0208 是什么命令？

Opcode RAG Assistant>
- LR1110: SetLoRaPublicNetwork (0x0208)
- LR2021: GetPacketType (0x0208)

You> 2021
```

第二轮会直接从上一轮候选选择 LR2021，不会重复调用 GLM、DeepSeek、Embedding
或 Chroma。

## 实际使用案例



```powershell
H:\code\rag_assistant>.\.venv\Scripts\python.exe opcode_rag_assistant\main.py
Opcode RAG Assistant 正在启动，请稍候...
Opcode RAG Assistant 已启动，嗨，我已经准备好啦！
你可以查询命令功能、Command、Opcode、参数和 PDF 位置。
输入 help 查看能力，输入 exit、quit 或“退出”结束，按 Ctrl+C 也可退出。

You> 0x050d是什么命令

Opcode RAG Assistant>
芯片:
LR1110

Command:
CryptoSetParam

Opcode:
0x050D

功能:
该命令将特定参数设置到加密引擎RAM中。

参数:
输入: ParamID, Data；输出: Stat1, CEStatus

PDF章节:
Section 12.3.12, Page 114

小提示：还可以继续问我相关命令 CryptoGetParam。

You> 我想设置lr为发射模式该用什么命令

Opcode RAG Assistant>
这个问题在多个芯片手册中都有相近命令。请在问题里带上芯片型号，我就能按对应手册精确回答：
- LR1110: SetTx (0x020A)
- LR2021: SetTx (0x020D)
- SX1262: SetTx (0x83)

You> lr2021

Opcode RAG Assistant>
芯片:
LR2021

Command:
SetTx

Opcode:
0x020D

功能:
SetTx 命令激活无线电的 Tx 模式，启动 RF 数据包传输，并使用指定的 tx_timeout 值启动 RTC。

参数:
输入: tx_timeout

PDF章节:
Section 6.3.6, Page 102

小提示：还可以继续问我相关命令 SetRxTxFallbackMode、SetRx、SetDefaultRxTxTimeout。

You>
Opcode RAG Assistant 已退出，下次见！

```



## 单次查询

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py query "LR1110 的 0x020E 是什么命令？"
```

输出为 JSON，适合脚本或其他程序调用。

## 添加新的芯片手册

PDF 不提交到 Git。将手册放入 `opcode_rag_assistant/data/pdf/` 后按阶段执行。

### 1. 解析 PDF

LR1110：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py phase1 `
  --pdf opcode_rag_assistant\data\pdf\62740771.LR1110_UM_V2.3.pdf `
  --chip-name LR1110 `
  --parser-profile lr1110
```

LR2021 / LR20xx：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py phase1 `
  --pdf opcode_rag_assistant\data\pdf\62785538.LR20xxDatasheet_V2_1.pdf `
  --chip-name LR2021 `
  --parser-profile lr20xx
```

SX1262（手册同时覆盖 SX1261/2）：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py phase1 `
  --pdf "opcode_rag_assistant\data\pdf\60852689.DS_SX1261_2 V2-2.pdf" `
  --chip-name SX1262 `
  --parser-profile sx126x
```

输出位置：

```text
data/chips/<chip>/raw/extracted.json
data/chips/<chip>/knowledge/commands.json
```

默认增量合并已有命令，并拒绝修改同一 `command_id` 的原始 Opcode。需要完全替换
时显式添加 `--no-merge`。

### 2. AI 知识增强

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py enrich --chip-name LR2021
```

调试时可以限制数量：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py enrich `
  --chip-name LR2021 `
  --limit 5 `
  --continue-on-error
```

模型生成字段会记录实际模型名称。已有 AI 增强记录默认跳过；切换模型后需要重新生成
时添加 `--force`。

### 3. 构建向量索引

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\main.py build-index --chip-name LR2021
```

构建过程按内容哈希增量更新，不会删除其他芯片的记录。

## 测试

完整离线测试：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s opcode_rag_assistant\tests -v
```

多芯片真实 API 验收：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\scripts\validate_multi_chip_queries.py
```

只验证指定芯片、限制外发查询范围：

```powershell
.\.venv\Scripts\python.exe opcode_rag_assistant\scripts\validate_multi_chip_queries.py --chip SX1262
```

真实 API 验收会产生模型调用费用。

## 数据与安全

- API Key 仅从环境变量或本地 `.env` 读取。
- `.env`、PDF、虚拟环境、ChromaDB 和 Embedding 清单均被 Git 忽略。
- `commands.json` 保留原始 Command、Opcode 和 PDF 引用。
- AI 不得选择候选集之外的命令，也不得修改命令名或 Opcode。
- 对知识库没有可靠依据的问题会明确说明，不会编造答案。



## 扩展和启示

1.完整pdf理解和知识库对话。

2.扩展适用于UART，AT串口的指令。
