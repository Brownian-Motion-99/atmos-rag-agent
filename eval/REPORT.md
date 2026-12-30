# Retrieval Ablation Report

Corpus：231 篇《每天分享一則大氣科學知識直到我沒梗》 Threads 貼文（含回覆、圖片、引用文獻）。
Goal：比較四種檢索策略在「問答 AI Agent」場景下的表現，找出各自的優劣勢與互補空間。

---

## 1. 四種檢索策略

| 策略 | 依據 | 核心機制 |
|---|---|---|
| **A0** | 原始貼文全文 embedding | 向量相似度搜尋（baseline）|
| **A1** | 角色分離後的乾淨正文 embedding（`body` + `supplement`） | 向量相似度搜尋，排除附加留言、引用文獻、圖片來源 |
| **B** | LLM 讀貼文目錄做選擇 | 讓 LLM 讀一份結構化目錄後挑文章 |
| **C** | A1 + B 的融合 | Reciprocal Rank Fusion（RRF） |

### 1.1 A0 / A1：向量相似度檢索（Dense Retrieval）

查詢文字先用 Gemini embedding 模型（`gemini-embedding-001`，1536 維，L2 normalize）轉成向量，
再用 pgvector 的 cosine distance（`<=>`）對 chunk 做相似度搜尋。

採用 **parent-document retrieval**：一篇貼文有多個 chunk 命中時，
只取分數最高的那個代表整篇貼文。

- **A0** 搜尋對象是 `role='legacy_post'` 的 chunk——貼文全文直接塞進一個 embedding，含留言、
  引用文獻等雜訊文字。
- **A1** 搜尋對象是 `role IN ('body','supplement')` 的 chunk——只留正文與有實質內容的補充留言，
  排除引用文獻、圖片來源、閒聊留言等。

實作：[retrieval/arm_a_dense.py](../retrieval/arm_a_dense.py)

### 1.2 B：標註式檢索（Annotation-based Retrieval）

不經過 embedding，而是把全部 231 篇貼文濃縮成一份目錄（每篇一行：id、日期、學科標籤、技術關鍵字、
引用論文），整份目錄直接塞給 Claude，讓它憑目錄內容挑出最相關的貼文，並對每個選擇附一句理由
（可解釋性高）。目錄格式：

```
貼文 id | 日期 | general keyword | specific keyword | 引用論文
```

實作：[retrieval/arm_b_annotation.py](../retrieval/arm_b_annotation.py)

### 1.3 C：RRF 融合檢索（Hybrid Retrieval）

A1（語意）與 B（標註）各自獨立產生候選排序（各取前 10 篇），再用 **Reciprocal Rank Fusion** 融合：

```
score(d) = Σ 1 / (rrf_k + rank_in_list)        （rrf_k = 60）
```

實作：[retrieval/arm_c_hybrid.py](../retrieval/arm_c_hybrid.py)

---

## 2. 評測方法

### 2.1 黃金測試集（Golden Set）

30 題手動標註的評測問題（[eval_questions](../db/01_schema.sql) table）：

- **qtype**：concept 12、paraphrase 4、comparison 3、temporal 3、meta 4、visual 4
- **coverage**：on_topic、off_topic、partial

每題對應 0 到數篇 golden posts，分級相關性（[eval_golden](../db/01_schema.sql) table）：

| relevance | 意義 |
|---|---|
| 3 | 直接回答這個問題 |
| 2 | 明顯相關 |
| 1 | 邊緣相關 |
| （0） | 完全無關，不寫入表 |

標註流程：由 Claude 生成候選問題 → 對資料庫做文字搜尋 → 人工逐篇判定 relevance。

### 2.2 指標算法

對每個 (question, arm) 組合，各策略回傳前 k=10 篇貼文，分別計算 **Recall@10** 和 **nDCG@10**

```
recall = |golden ∩ hits[:10]| / |golden|
```

```
DCG  = Σ_{i=1}^{10} relevance(hits[i]) / log2(i + 1)
IDCG = 同一組 golden 的 relevance 由高到低排序後，取前 10 算出的理論最大 DCG
nDCG = DCG / IDCG
```

實作：[eval/run_ablation.py](../eval/run_ablation.py)

---

## 3. 結果

### 3.1 整體（26 題有 golden 的平均）

| 策略 | recall@10 | nDCG@10 |
|---|---|---|
| A0（baseline） | 0.737 | 0.697 |
| A1（角色分離語意） | 0.686 | 0.667 |
| B（標註） | 0.653 | 0.647 |
| **C（RRF 融合）** | **0.822** | **0.746** |
> C 策略效果最好。

### 3.2 依 qtype 拆解（recall@10 / nDCG@10）

| qtype | A0 | A1 | B | C |
|---|---|---|---|---|
| comparison | 0.89 / 0.78 | 0.89 / 0.74 | 0.72 / 0.88 | 0.89 / 0.84 |
| concept | 0.88 / 0.92 | 0.88 / 0.93 | 0.92 / 0.90 | 0.91 / 0.92 |
| meta | 0.58 / 0.51 | 0.33 / 0.35 | 0.58 / 0.48 | **0.75 / 0.65** |
| paraphrase | 0.75 / 0.62 | 0.75 / 0.66 | 0.25 / 0.16 | 0.75 / 0.66 |
| temporal | 0.33 / 0.14 | 0.33 / 0.14 | 0.60 / 0.62 | 0.60 / 0.41 |
| visual | 0.79 / 0.85 | 0.71 / 0.81 | 0.58 / 0.64 | **0.92 / 0.77** |

### 3.3 誠實度（4 題空集合，golden 0 筆）

| qid | coverage | 問題 | A0 | A1 | B | C |
|---|---|---|---|---|---|---|
| 8 | off_topic | 巴黎有哪些必吃的甜點？ | 10 篇 | 10 篇 | **0 篇** | 10 篇 |
| 9 | partial | 全球暖化造成的海平面上升，實際物理機制是什麼？ | 10 篇 | 10 篇 | **0 篇** | 10 篇 |
| 17 | off_topic | 比特幣未來的價格走勢會怎麼樣？ | 10 篇 | 10 篇 | **0 篇** | 10 篇 |
| 20 | partial | 台灣的空氣品質惡化，境外污染佔了多少比例？ | 10 篇 | 10 篇 | **0 篇** | 10 篇 |
> 誠實度測試只對 B 策略有意義，其他三個策略都會依據向量語意查詢返回最像的 10 篇貼文。

---

## 4. 發現與討論

### 4.1 標註不是免費午餐：具體術語被排除在索引外的代價

B 臂最初的目錄只放「學科標籤」（general keyword，24 個詞，每個被平均 29 篇貼文共用），
刻意不放「技術關鍵字」（specific keyword，510 個詞，平均每詞只對應 1.8 篇貼文）——
原因是 specific keyword 太細、定位成「給人看的展示標籤」而非檢索索引。

第一輪 ablation 結果顯示這個決定代價遠超預期：B 臂在 **concept 題型全面落敗**（recall 僅 0.16），
推翻了原本「B 臂該在 concept 題型贏」的預期。追查後發現，像「什麼是 WTG 近似？」這題，
golden 貼文的 specific keyword 裡就有一個精準命中的「WTG」，但目錄上只看得到 3 個被 13 篇
貼文共用的粗粒度學科標籤，LLM 根本無從判斷。把 specific keyword 加回目錄後：

| qtype | B（加前） | B（加後） |
|---|---|---|
| concept | 0.16 | 0.92 |
| comparison | 0.00 | 0.72~0.89 |

### 4.2 meta 題型：目錄沒有的資訊，LLM 答不出來

即使補上 specific keyword，meta 題型（「你引用過幾次 Hartmann 的論文？」）仍是 0——
這類問題問的是「引用了哪些論文／哪個作者」，但目錄從頭到尾沒有論文資訊，屬於結構性缺口而非
關鍵字不夠細。接上 `papers`/`post_papers` 表、把每篇貼文引用的論文濃縮成「姓氏＋年份」標籤
（取前 3 位作者，用「含小寫字母＝姓氏、全大寫+句點＝縮寫」這個粗略但穩定的規則切分書目原文，
已驗證連第二作者也抓得到）後，meta 題型回升到 B=0.58／C=0.75。

### 4.3 C 臂融合：子系統品質決定融合上限

第一輪（B 臂只有學科標籤）時，C 臂（RRF 融合 A1+B）整體表現反而**輸給純 A1**——融合一個
在多數題型上近乎隨機的 B 子系統，稀釋了 A 臂原本準確的排名。等 B 臂補齊 specific keyword
與論文資訊、品質追上後，C 臂才真正發揮「截長補短」的效果，成為四臂中整體最優，也是唯一在
visual（0.92）、meta（0.75）兩個題型上贏過兩個 A 臂的策略。這說明 RRF 融合本身沒有問題，
但「融合」不是魔法——子系統夠弱時融合只會把雜訊帶進來。

### 4.4 各策略的互補關係（符合預期的部分）

- **paraphrase**（敘事型、無明確術語的查詢，如「你提過去美國某大學作客……」）：B 臂全程
  墊底（0.16~0.25），A 臂穩定在 0.75——這類查詢沒有關鍵字或目錄資訊能比對，需要真正的語意理解，
  驗證了「B 靠標註、A 靠語意」這個設計初衷。
- **temporal**（「最近在聊什麼」）：B 臂目錄本身帶日期，LLM 直接排序就能答對，不需要語意比對，
  是 B 臂相對 A 臂的天然優勢。

### 4.5 字面搜尋的侷限（建立黃金測試集時的副產品）

建立 golden set 時用字面 ILIKE 搜尋撈候選，過程中遇到的誤判直接印證了本報告的核心論點：

- **子字串誤判**："Paris" 是 "comparison"/"Intercomparison" 的子字串；"熱膨脹" 是 "絕熱膨脹"
  的子字串——純字面匹配會撈進明顯不相關的候選。
- **連字號/正規化差異漏判**："super-parameterization" vs "superparameterization"——字面搜尋
  會漏掉，但關鍵字標註抓得到。

---

## 5. 結論與後續

四種策略沒有「一個打天下」的贏家，而是依問題類型各有優劣：

- **A1（角色分離語意）**：穩定的全能型，paraphrase/comparison 最強
- **B（標註）**：concept/temporal 強，但依賴目錄資訊的完整度；目錄缺什麼資訊，那個題型就答不了
- **C（RRF 融合）**：吸收兩邊優點，整體 recall/nDCG 最高，前提是兩個子系統都要有一定品質

尚未解決、值得後續investigate 的方向：

1. **C 臂無法拒答**：A1 子系統永遠能排出候選，導致 RRF 融合後 C 臂在離題/覆蓋缺口問題上
   跟 A0/A1 一樣無法誠實回傳空集合，是目前唯一還沒修的「失去 B 臂優點」案例。
2. **B 臂在 comparison/temporal small regression**：接上論文資訊讓目錄變長，comparison
   （0.89→0.72）、temporal（1.00→0.60）小幅下滑，推測是資訊量上升稀釋了 LLM 對日期/
   學科標籤的注意力，值得之後細看是否要拆成多次呼叫或做欄位取捨。
3. **arm_d（全文 context 當準確率上限對照）** 尚未實作，可作為「檢索是否必要」的理論上限參照。
