# %% Packages
import json
import re

from anthropic import Anthropic

from common.db import get_connection

client = Anthropic()  # 自動讀取 ANTHROPIC_API_KEY

# 從 papers.authors（書目原文，姓氏/縮寫交雜、格式不統一）粗略抓出姓氏 token：
# 縮寫（"M."、"J.-Y."）全是大寫字母+句點+連字號，姓氏幾乎一定含小寫字母——用這個
# 粗略但穩定的訊號篩，不追求完美剖析（目錄只是給 LLM 參考，不是精確比對）
_AUTHOR_SPLIT_RE = re.compile(r"\s*,\s*|\s*&\s*|\s+and\s+")


def extract_surnames(authors: str | None) -> list[str]:
    """
    從 authors 原文粗略抓出姓氏 token 清單（可能混進 "and Coauthors" 這類雜訊，
    但對目錄用途足夠）

    Parameters
    ----------
    authors: str | None
        papers.authors

    Returns
    -------
    surnames: list[str]
        依原文順序，去重後的姓氏 token

    """
    if not authors:
        return []
    tokens = [t.strip().rstrip(".") for t in _AUTHOR_SPLIT_RE.split(authors)]
    surnames = [t for t in tokens if t and any(c.islower() for c in t)]
    seen = set()
    deduped = []
    for s in surnames:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped


def paper_label(authors: str | None, year: int | None) -> str | None:
    """
    把一篇論文濃縮成目錄裡的一個標籤，例如「Chen、Yu、Wang 2021」；
    姓氏超過 3 個就截斷（避免多作者論文把目錄撐爆）；
    authors/year 都抓不到就回傳 None（這篇論文不值得佔目錄版面）

    Parameters
    ----------
    authors: str | None

    year: int | None

    Returns
    -------
    label: str | None

    """
    surnames = extract_surnames(authors)[:3]
    if not surnames and not year:
        return None
    label = "、".join(surnames)
    if year:
        label = f"{label} {year}".strip()
    return label or None

# %% Global Variables
SELECT_MODEL = "claude-haiku-4-5-20251001"

# B 臂定義（見 HANDOFF.md 第 3 節）：不用 embedding、不用 SQL 篩選 general keyword，
# 而是把 231 列目錄（id + 3 個 general keyword + 日期）整個塞給 LLM，讓它直接看目錄選文章。
# 目錄裡不會出現「停更」——那 12 篇本來就被 corpus_posts 排除了，見 HANDOFF.md 第 3 節。
TOOL_DEF = {
    "name": "select_posts",
    "description": "從貼文目錄中選出最符合查詢的貼文，依相關性由高到低排序",
    "input_schema": {
        "type": "object",
        "properties": {
            "selections": {
                "type": "array",
                "description": "依相關性由高到低排序；完全沒有符合的就回傳空陣列，不要硬湊",
                "items": {
                    "type": "object",
                    "properties": {
                        "post_id": {"type": "string", "description": "目錄裡的貼文 id"},
                        "reason": {"type": "string", "description": "為什麼這篇符合查詢，一句話"},
                    },
                    "required": ["post_id", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["selections"],
        "additionalProperties": False,
    },
    "strict": True,
}


# %% Catalog
def build_catalog(cur) -> dict[str, str]:
    """
    建 B 臂的目錄：corpus_posts 的 id + 日期 + 3 個 general keyword + specific keyword，依時間排序。
    用 LEFT JOIN 是因為有 1 篇貼文完全沒有 general keyword，不能讓它從目錄裡消失
    （INNER JOIN 會悄悄漏掉它，之後永遠選不到）。

    **實驗性改動（第一輪）**：第 6 節 #2 原本判斷 specific keyword（510 詞、1.8 篇/詞）太細、
    定位成展示標籤不當檢索索引，只給 LLM 看 general keyword；但 eval 結果顯示 B 臂
    在 concept 題型全面落敗（recall 0.16），追查發現正是因為漏掉 specific keyword
    （例如「WTG」本身就是 golden 答案的 specific keyword，但目錄上只有 3 個被 13 篇
    貼文共用的粗粒度 general 標籤）。這裡把 specific keyword 也塞進目錄做對照實驗，
    加回去之後 concept/comparison 的 recall 大幅回升（HANDOFF.md 第 5 節）。

    **實驗性改動（第二輪）**：meta 題型（「你引用過幾次 Hartmann 的論文」）加 specific
    keyword 後還是 0——目錄裡從頭到尾沒有論文/作者資訊，這類問題結構上答不了。
    這裡再接上 `papers`/`post_papers`，把每篇貼文引用的論文濃縮成「姓氏 年份」標籤
    （`paper_label()`）塞進目錄第五欄。

    Parameters
    ----------
    cur: psycopg.Cursor object

    Returns
    -------
    catalog_text: str
        給 LLM 看的目錄全文，一行一篇貼文
    valid_ids: set[str]
        目錄裡出現過的 post_id，用來過濾 LLM 可能幻覺出來的 id

    """
    cur.execute(
        """
        SELECT p.id, to_char(p."timestamp", 'YYYY-MM-DD'),
               coalesce(string_agg(DISTINCT k.word, '、') FILTER (WHERE k.category = 'general'), ''),
               coalesce(string_agg(DISTINCT k.word, '、') FILTER (WHERE k.category = 'specific'), '')
        FROM corpus_posts p
        LEFT JOIN post_keywords pk ON pk.post_id = p.id
        LEFT JOIN keywords k ON k.id = pk.keyword_id
        GROUP BY p.id, p."timestamp"
        ORDER BY p."timestamp"
        """
    )
    rows = cur.fetchall()

    cur.execute("SELECT id, authors, year FROM papers")
    paper_labels = {paper_id: paper_label(authors, year) for paper_id, authors, year in cur.fetchall()}

    cur.execute("SELECT post_id, paper_id FROM post_papers ORDER BY post_id, paper_id")
    post_papers: dict[str, list[str]] = {}
    for post_id, paper_id in cur.fetchall():
        label = paper_labels.get(paper_id)
        if label:
            post_papers.setdefault(post_id, []).append(label)

    lines = [
        f"{post_id}|{date}|{general_kw}|{specific_kw}|{'；'.join(post_papers.get(post_id, []))}"
        for post_id, date, general_kw, specific_kw in rows
    ]
    return "\n".join(lines), {post_id for post_id, _, _, _ in rows}


# %% Selection
def select_posts(query: str, catalog_text: str, k: int) -> list[dict]:
    """
    呼叫 Claude，讓它讀目錄選文章

    Parameters
    ----------
    query: str
        使用者查詢

    catalog_text: str
        build_catalog() 產生的目錄全文

    k: int
        最多選幾篇

    Returns
    -------
    selections: list[dict]
        [{"post_id": ..., "reason": ...}, ...]，依相關性排序

    """
    response = client.messages.create(
        model=SELECT_MODEL,
        max_tokens=2000,
        tools=[TOOL_DEF],
        tool_choice={"type": "tool", "name": "select_posts"},
        messages=[
            {
                "role": "user",
                "content": f"""這是一份大氣科學科普貼文的目錄，格式是「貼文id|日期|學科標籤|技術關鍵字|引用論文」：

{catalog_text}

使用者的查詢：{query}

請憑上面的日期、學科標籤、技術關鍵字、引用論文判斷，選出最多 {k} 篇最符合這個查詢的貼文，依相關性由高到低排序。
學科標籤是粗略的分類，技術關鍵字是比較精確的術語/人名/概念，引用論文欄是這篇貼文引用的文獻（姓氏+年份，
一篇貼文可能引用多篇、用「；」分隔，沒有引用就是空的）——查詢如果在問某個作者/年份的論文，優先比對引用
論文欄；查詢有具體術語時比對技術關鍵字；查詢比較籠統時再靠學科標籤和你對這些領域的理解去判斷。
如果目錄裡完全沒有相關的貼文，回傳空陣列，不要為了湊數硬選。""",
            }
        ],
    )
    tool_use_block = next(b for b in response.content if b.type == "tool_use")
    return tool_use_block.input["selections"]


# %% DB logging
def log_run(cur, config: dict, question_id: int | None, selections: list[dict]) -> int:
    """
    把這次 B 臂的檢索結果記進 retrieval_runs/retrieval_hits，供之後算 recall/nDCG 用。
    B 臂沒有 embedding 相似度分數，chunk_id/score 一律留 NULL（schema 本來就允許，見 db/01_schema.sql）。

    Parameters
    ----------
    cur: psycopg.Cursor object

    config: dict
        這次檢索的參數（model/k/catalog 大小等），存進 JSONB

    question_id: int | None
        對應 eval_questions.id；不是跑 eval 的話可以是 None

    selections: list[dict]
        select_posts() 的回傳值，已經過 post_id 驗證

    Returns
    -------
    run_id: int

    """
    cur.execute(
        """
        INSERT INTO retrieval_runs (arm, config, question_id)
        VALUES ('B', %s, %s)
        RETURNING id
        """,
        (json.dumps(config), question_id),
    )
    run_id = cur.fetchone()[0]

    for rank, sel in enumerate(selections, start=1):
        cur.execute(
            """
            INSERT INTO retrieval_hits (run_id, rank, post_id)
            VALUES (%s, %s, %s)
            """,
            (run_id, rank, sel["post_id"]),
        )
    return run_id


# %% Main
def retrieve(query: str, k: int = 5, question_id: int | None = None) -> list[dict]:
    """
    B 臂的檢索入口：讀目錄 → 讓 LLM 選文章 → 驗證 → 記錄 → 回傳

    Parameters
    ----------
    query: str
        使用者查詢

    k: int
        最多回傳幾篇，預設 5

    question_id: int | None
        要跑 eval 時傳 eval_questions.id，平常用就留 None

    Returns
    -------
    results: list[dict]
        [{"post_id": ..., "reason": ..., "rank": ...}, ...]

    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            catalog_text, valid_ids = build_catalog(cur)
            selections = select_posts(query, catalog_text, k)

            invalid = [s for s in selections if s["post_id"] not in valid_ids]
            if invalid:
                print(f"  [警告] 模型回傳了目錄外的 post_id，已過濾：{[s['post_id'] for s in invalid]}")
            selections = [s for s in selections if s["post_id"] in valid_ids][:k]

            config = {
                "model": SELECT_MODEL,
                "k": k,
                "catalog_size": len(valid_ids),
            }
            run_id = log_run(cur, config, question_id, selections)
            conn.commit()

            results = [
                {"post_id": s["post_id"], "reason": s["reason"], "rank": i}
                for i, s in enumerate(selections, start=1)
            ]
            print(f"[run {run_id}] 查詢「{query}」→ {len(results)} 篇")
            return results
    finally:
        conn.close()


if __name__ == "__main__":
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "季風跟 ENSO 有什麼關係"
    for r in retrieve(query):
        print(f"  [{r['rank']}] {r['post_id']} — {r['reason']}")
