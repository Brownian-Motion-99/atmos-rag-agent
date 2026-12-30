# atmos-rag-agent
[![Threads](https://img.shields.io/badge/Threads-@brownian.motion.99-000000?logo=Threads&logoColor=white)](https://www.threads.net/@brownian.motion.99)

## Introduction

這個 repo 使用 Python 實作了一個科學教育類型的 AI Agent 聊天機器人，文本取自於 threads 上連載之 **《每天分享一個大氣科學知識直到我沒梗》** 科學傳播系列。這個聊天機器人具備以下能力：

1. Agent 具有能夠持續對話，記得過往對話的能力
2. 支援多種工具之間的回傳資料互用
3. 支援 Streaming
4. 進階 RAG

其中 **1** 和 **2** 是透過將對話紀錄在 Database 當中來實現；**4** 則是透過語意相似度檢索搭配人工標記檢索以增進檢索效果。

## Evaluation

在 231 篇貼文、26 題有標準答案的手動標註問題上，hybrid 檢索的整體表現優於其他三種檢索策略：

| 策略 | recall@10 | nDCG@10 |
| -- | -- | -- |
| A0：原始全文向量檢索（baseline） | 0.737 | 0.697 |
| A1：角色分離後的向量檢索 | 0.686 | 0.667 |
| B：LLM 讀人工標記目錄檢索 | 0.653 | 0.647 |
| **C：Hybrid（A1 + B，RRF 融合）** | **0.822** | **0.746** |

📊 **完整的評測方法、分項結果與討論請見 [Retrieval Ablation Report](eval/REPORT.md)**

## Architecture

這個聊天機器人主要由三個部分組成：
- Database
- Advanced retrieval
- AI Agent

### Database

Database 當中包含四層結構：

| Layer | Use | Description |
| -- | -- | -- |
| L0 | raw | 文本與標記資料 |
| L1 | retrieval | chunks & embeddings |
| L2 | derived | 從 raw 當中抽出的結構化資料 |
| L3 | eval & agent | 檢索測試用問題集 & 檢索/對話紀錄 |

其中 L0 為原始資料，唯讀格式，非必要不進行更動。L1 則是與 embedding 相關的資料，將一篇貼文根據文本性質拆分為 body、supplement 等不同角色，以利後續的向量相似度檢索操作。L2 則是從 L0 中抽取出的結構化資料，目前只包含貼文所引用的參考文獻。L3 則包含檢索測試用問題集以及提供 AI agent 使用的檢索與對話紀錄。

### Advanced Retrieval

檢索策略採用向量相似度 + 人工標記組合成的 hybrid 檢索。向量相似度檢索會返回向量相似度最高的 chunks，並返回 chunk 所在的貼文；人工標記檢索則是生成一份包含人工標記的的目錄，並交由 LLM 根據目錄檢索出相關性最高的貼文。兩個排名會透過 Reciprocal Rank Fusion（RRF）產出綜合排名，最終取出綜合排名最高的 5 篇貼文作為 prompt 中的參考資料。

### AI Agent

使用者透過 Command Line Interface（CLI）操作 AI Agent，CLI 與 Agent 之間以 HTTP（SSE 串流）協議互動：

```mermaid
flowchart TD

CLI["CLI"]
Server["FastAPI Server"]
Loop["Agent<br/>Claude Sonnet"]

CLI -->|HTTP POST /chat| Server
Server -->|SSE events| CLI
Server --> Loop
```

Agent 內部邏輯流程圖

```mermaid
flowchart TD
    A[User Prompt] --> B[Loading history & citations]
    B --> C[Insert user message & commit]
    C --> D{Nth round<br/>N = 1..MAX_ROUNDS}
    D --> E{if MAX_ROUNDS<br/>or MAX_TOOL_CALLS}
    E -->|True| F["tool_choice = none<br/>force answering"]
    E -->|False| G[LLM decides<br/>generating answers or calling tools]
    F --> H[Streaming token]
    G --> H
    H --> I[Getting final message<br/>Insert final message]
    I --> J{stop_reason<br/>== tool_use？}
    J -->|False| K[Insert assistant message<br/>+ citations]
    J -->|True| L[Executing<br/>tool_use blocks]
    L --> M[Insert tool_result message<br/>Streaming tool_result event]
    M --> N[Merging all of the tool_result<br/>as one user message]
    N --> D
    K --> O[Sending citations + done events]
```
> 圖中的 ```Insert``` 特指將對話/檢索紀錄插入 database

## Getting Started

### 1. 安裝套件

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 設定環境變數

複製 `.env.example` 為 `.env`，填入 `DB_PASSWORD`。

```bash
cp .env.example .env
```

```bash
echo 'export ANTHROPIC_API_KEY="..."' >> ~/.zshrc
echo 'export GEMINI_API_KEY="..."' >> ~/.zshrc
source ~/.zshrc
```

### 3. 啟動資料庫

```bash
docker-compose up -d
```

`db/01_schema.sql` 會在第一次啟動時自動建好 schema。

### 4. 還原種子資料

```bash
set -a && source .env && set +a
pg_restore --no-owner -d "postgresql://$DB_USER:$DB_PASSWORD@localhost:$DB_PORT/$DB_NAME" db/seed.dump
```

`db/seed.dump` 只包含原始資料（L0：posts/replies/images/keywords/post_keywords）。

### 5. 執行 ETL，補齊檢索用的衍生資料

```bash
python -m etl.segment
python -m etl.extract_papers   # 呼叫 Claude，抽出論文引用
python -m etl.embed            # 呼叫 Gemini，產生 chunk embeddings
```

### 6. 啟動 Agent

```bash
# terminal 1: server
python -m agent.server

# terminal 2: CLI client
python -m agent.cli --persona reader   # 或 --persona author
```

CLI 啟動後直接在 `> ` 後面打問題即可，同一個 CLI session 內會延續同一段對話（記憶、引用編號都會延續）。

---

此專案為應徵 MaiAgent 時所做。