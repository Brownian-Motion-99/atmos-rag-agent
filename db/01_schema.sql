-- ============================================================================
-- atmos-rag-agent  schema v0 (DRAFT — for review)
--
-- 四層結構：
--   L0 raw        繼承 threads_vector，唯讀，ETL 不改
--   L1 retrieval  chunks + embeddings，三臂對照的共同底座
--   L2 derived    從 raw 抽出來的結構化資料（papers / 圖說 / keyword 歸屬）
--   L3 eval+agent 黃金測試集、檢索紀錄、對話記憶
--
-- 設計原則：
--   1. 一切皆 chunk。舊的 post-level 向量也以 role='legacy_post' 進來，
--      三臂差異只在「取哪些 role」與「用什麼策略」，查詢路徑完全一致。
--   2. 不建向量索引。231~800 筆暴力掃是微秒級，不建索引才能讓
--      embedding 欄位不指定維度 → 換模型零 schema 成本。
--   3. 參數空間用 JSONB，不要每加一個 flag 就 migration。
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;


-- ============================================================================
-- L0  RAW — 原封不動繼承自 threads_vector，ETL 唯讀
-- ============================================================================

CREATE TABLE posts (
    id            TEXT PRIMARY KEY,
    text          TEXT,
    "timestamp"   TIMESTAMPTZ NOT NULL,
    permalink     TEXT NOT NULL,
    media_type    TEXT NOT NULL,
    is_quote_post BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE replies (
    id            TEXT PRIMARY KEY,
    root_post_id  TEXT NOT NULL REFERENCES posts ON DELETE CASCADE,
    text          TEXT,
    "timestamp"   TIMESTAMPTZ NOT NULL,
    permalink     TEXT NOT NULL,
    media_type    TEXT NOT NULL,
    is_quote_post BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE images (
    id            TEXT PRIMARY KEY,
    root_post_id  TEXT REFERENCES posts ON DELETE CASCADE,
    root_reply_id TEXT REFERENCES replies ON DELETE CASCADE,
    local_path    TEXT NOT NULL,
    CHECK (
        (root_post_id IS NOT NULL AND root_reply_id IS NULL)
        OR
        (root_post_id IS NULL AND root_reply_id IS NOT NULL)
    )
);

CREATE TABLE keywords (
    id       SERIAL PRIMARY KEY,
    word     TEXT UNIQUE NOT NULL,
    category TEXT NOT NULL DEFAULT 'specific'
        CHECK (category IN ('general', 'specific')),
    reviewed BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE post_keywords (
    post_id    TEXT REFERENCES posts ON DELETE CASCADE,
    keyword_id INTEGER REFERENCES keywords ON DELETE CASCADE,
    PRIMARY KEY (post_id, keyword_id)
);

-- 停更 12 篇保留在庫裡，不刪；用這個 view 取得語料範圍
CREATE VIEW corpus_posts AS
SELECT p.* FROM posts p
WHERE NOT EXISTS (
    SELECT 1 FROM post_keywords pk
    JOIN keywords k ON k.id = pk.keyword_id
    WHERE pk.post_id = p.id AND k.word = '停更'
);


-- ============================================================================
-- L1  RETRIEVAL — 角色分離後的檢索單位
-- ============================================================================

-- role 說明（判準見 etl/segment.py）
--   body          貼文本文，已去系列標題、去 credit 行          → embed
--   supplement    長留言的實質內容（≥50 字，約 35 則）           → embed
--   reference     文獻列表（開頭 Reference/References）          → 抽進 papers
--   credit        圖片來源 / Figure credit 行                    → 進 images.source
--   aside         短留言（<50 字：殘留術語詞、碎念等）            → 風格語料，不進檢索
--                 （原本拆了 gloss 想獨立處理術語註解，撤回——
--                  這些留言是引用貼文底下的回覆，原貼文內容抓不到 API，
--                  DB 裡只剩孤立詞彙，沒有可用語境，併入 aside 一起不進檢索）
--   image_caption 由 vision model 生成的圖說，逐圖各一筆           → embed
--   legacy_post   現行 assemble() 的輸出，整篇含噪音             → A0 baseline
CREATE TABLE chunks (
    id           BIGSERIAL PRIMARY KEY,
    post_id      TEXT NOT NULL REFERENCES posts ON DELETE CASCADE,
    reply_id     TEXT REFERENCES replies ON DELETE CASCADE,
    image_id     TEXT REFERENCES images ON DELETE CASCADE,
    role         TEXT NOT NULL CHECK (role IN (
                     'body','supplement','reference',
                     'credit','aside','image_caption','legacy_post')),
    ord          INTEGER NOT NULL,          -- 在該篇貼文內的順序，body = 0
    text         TEXT NOT NULL,
    generated_by TEXT,                      -- NULL = 原文；否則為生成模型名
    src_start    INTEGER,                   -- 來源文字的字元區間，供 ETL 驗證
    src_end      INTEGER,                   -- 用來 assert segment 可重組回原文
    UNIQUE (post_id, ord)
);

CREATE INDEX ON chunks (role);
CREATE INDEX ON chunks (post_id);

-- 一個 config = 一組可重現的 embedding 設定；query_task 跟著 config 走
-- （原本散在 manifest.json 裡，收進來）
CREATE TABLE embedding_configs (
    id         SERIAL PRIMARY KEY,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    doc_task   TEXT NOT NULL,
    query_task TEXT NOT NULL,
    normalized BOOLEAN NOT NULL DEFAULT TRUE,
    note       TEXT,
    UNIQUE (model, dim, doc_task)
);

-- embedding 刻意不指定維度：不建索引 → 維度自由 → 換模型零成本
CREATE TABLE chunk_embeddings (
    chunk_id   BIGINT  NOT NULL REFERENCES chunks ON DELETE CASCADE,
    config_id  INTEGER NOT NULL REFERENCES embedding_configs ON DELETE CASCADE,
    embedding  VECTOR  NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (chunk_id, config_id)
);


-- ============================================================================
-- L2  DERIVED — 從 raw 抽出的結構化資料
-- ============================================================================

-- dedup_key = 正規化後的 第一作者姓 + 年份 + 標題前綴
-- （只有 13% 有 DOI，不能拿 DOI 當主鍵）
CREATE TABLE papers (
    id         SERIAL PRIMARY KEY,
    dedup_key  TEXT UNIQUE NOT NULL,
    doi        TEXT,
    authors    TEXT,
    year       INTEGER,
    title      TEXT,
    venue      TEXT,
    raw        TEXT NOT NULL              -- 原始文獻字串，解析失敗時的保底
);

CREATE TABLE post_papers (
    post_id  TEXT    NOT NULL REFERENCES posts ON DELETE CASCADE,
    paper_id INTEGER NOT NULL REFERENCES papers ON DELETE CASCADE,
    mention  TEXT    NOT NULL CHECK (mention IN ('inline','listed')),
    -- inline: 本文中「Hartmann and Larson 2002 提出…」的提及
    -- listed: Reference 區塊的完整條目
    PRIMARY KEY (post_id, paper_id, mention)
);

-- 圖片來源（從 role='credit' 的 chunk 抽出）
-- 沒有 ord：Threads media id 無單調性，圖片原始順序不可還原（已確認接受，
-- 遺失的只有「圖與圖之間的先後次序」）。但單張圖與其 caption 的對應關係要保留：
-- 單圖/多圖貼文一視同仁，每張圖各自一筆 chunks(role='image_caption')，
-- 用 chunks.image_id 指到該圖，靠 ord 避開 UNIQUE(post_id, ord) 衝突即可。
ALTER TABLE images ADD COLUMN source TEXT;

-- NOTE（已修正）：原本判斷 specific keyword（510 詞）太細、定位成展示標籤不當
-- 檢索索引，B 臂只給 LLM 看 24 個 general keyword；但 ablation 顯示 concept 題型
-- 因此全面落敗（漏掉像「WTG」這種本身就是 golden 答案 specific keyword 的查詢），
-- 把 specific keyword 加回目錄後 concept/comparison 大幅回升（見 HANDOFF.md 第 5 節）。
-- 目前 B 臂目錄同時帶 general keyword + specific keyword + papers 引用標籤，
-- 交給 LLM 直接讀目錄選文章（retrieval/arm_b_annotation.py build_catalog()）——
-- 這代表 specific keyword 確實參與檢索，只是透過「LLM 讀目錄文字」而不是 SQL 層級
-- 的字面比對或 JOIN 篩選：不做 segment 層級字面對應（原 chunk_keywords），
-- 也不做同義詞/上位詞擴展（原 keyword_links）。L0 的 keywords/post_keywords 結構
-- 本身不用改，只是拼目錄字串時把 specific keyword 跟 papers 一併讀出來。


-- ============================================================================
-- L3  EVAL — 三臂對照的量測基礎
-- ============================================================================

-- qtype 是報告裡最重要的切面：預期 B 臂在 concept 贏、A 臂在 paraphrase 贏
CREATE TABLE eval_questions (
    id       SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    coverage TEXT NOT NULL CHECK (coverage IN ('on_topic','partial','off_topic')),
    qtype    TEXT NOT NULL CHECK (qtype IN (
                 'concept',     -- 「什麼是 WTG 近似」      明確命中詞表
                 'paraphrase',  -- 「你抱怨別人沒好好引用那篇」語感查詢
                 'comparison',  -- 「ENSO 跟 MJO 哪個影響大」 需多篇
                 'temporal',    -- 「最近在關注什麼」
                 'meta',        -- 「你引用過哪些 Hartmann 的論文」純結構查詢
                 'visual')),    -- 「那張模式低估 blocking high 的圖」
    note     TEXT
);

-- 分級相關性（非二元）→ 可算 nDCG。
-- specific keyword 平均只對 1.8 篇，二元 recall 的解析度不夠
CREATE TABLE eval_golden (
    question_id INTEGER  NOT NULL REFERENCES eval_questions ON DELETE CASCADE,
    post_id     TEXT     NOT NULL REFERENCES posts ON DELETE CASCADE,
    relevance   SMALLINT NOT NULL CHECK (relevance BETWEEN 1 AND 3),
    -- 3 = 直接回答  2 = 明顯相關  1 = 邊緣相關  （0 不入表）
    PRIMARY KEY (question_id, post_id)
);

-- config 用 JSONB：roles / k / rerank / hyde / mmr_lambda / fusion … 會一直長
CREATE TABLE retrieval_runs (
    id          BIGSERIAL PRIMARY KEY,
    arm         TEXT NOT NULL CHECK (arm IN ('A0','A1','B','C','D')),
    -- A0 現狀 baseline（legacy_post，含噪音）
    -- A1 角色分離後的純語意
    -- B  純標註（LLM 讀詞表/目錄 → SQL）
    -- C  標註 + 語意
    -- D  全文塞 context（準確率上限對照）
    config      JSONB NOT NULL,
    question_id INTEGER REFERENCES eval_questions ON DELETE CASCADE,
    latency_ms  INTEGER,
    tokens_in   INTEGER,
    tokens_out  INTEGER,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE retrieval_hits (
    run_id   BIGINT  NOT NULL REFERENCES retrieval_runs ON DELETE CASCADE,
    rank     INTEGER NOT NULL,
    post_id  TEXT    NOT NULL REFERENCES posts ON DELETE CASCADE,
    chunk_id BIGINT  REFERENCES chunks ON DELETE SET NULL,
    score    REAL,
    PRIMARY KEY (run_id, rank)
);

-- 指標從 hits × golden 即時算，不落地
CREATE VIEW run_recall AS
SELECT r.id AS run_id, r.arm, q.qtype, q.coverage,
       count(DISTINCT g.post_id) FILTER (WHERE h.post_id IS NOT NULL)::real
         / NULLIF(count(DISTINCT g.post_id), 0) AS recall
FROM retrieval_runs r
JOIN eval_questions q ON q.id = r.question_id
JOIN eval_golden    g ON g.question_id = q.id
LEFT JOIN retrieval_hits h ON h.run_id = r.id AND h.post_id = g.post_id
GROUP BY r.id, r.arm, q.qtype, q.coverage;


-- ============================================================================
-- L3  AGENT — 對話記憶
-- ============================================================================

CREATE TABLE conversations (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_key   TEXT,
    persona    TEXT NOT NULL DEFAULT 'reader'
                 CHECK (persona IN ('reader','author')),
    summary    TEXT,                     -- 長期記憶：壓縮過的早期歷史
    profile    JSONB,                    -- 使用者背景，用來調整回答深度
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE messages (
    id               BIGSERIAL PRIMARY KEY,
    conversation_id  UUID NOT NULL REFERENCES conversations ON DELETE CASCADE,
    seq              INTEGER NOT NULL,    -- 會話內單調遞增；一輪可有多則 tool 訊息
    role             TEXT NOT NULL CHECK (role IN ('user','assistant','tool')),
    content          TEXT,
    tool_name        TEXT,
    tool_payload     JSONB,
    standalone_query TEXT,                -- 查詢改寫的結果，用來事後檢查檢索品質
    run_id           BIGINT REFERENCES retrieval_runs ON DELETE SET NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (conversation_id, seq)
);
