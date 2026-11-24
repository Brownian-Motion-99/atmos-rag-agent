# %% Packages
import re
import hashlib

from anthropic import Anthropic, APIStatusError

from common.db import get_connection

client = Anthropic()  # 自動讀取 ANTHROPIC_API_KEY

# %% Global Variables
# 文字生成/抽取類的 LLM 呼叫一律用 Claude；Gemini 只留給 embedding（Anthropic 沒有公開
# embedding API）。本來先試過 Gemini，但 free tier 只有 5 req/分鐘，批次跑不動，見 HANDOFF.md
EXTRACT_MODEL = "claude-haiku-4-5-20251001"

# role='reference' chunk 裡可能疊多篇文獻，用這兩種分隔法切開（見 segment.py 的 reference 判準）：
# 1. 有 [1] [2] 這種編號 → 照編號切
# 2. 沒有編號 → 照空行切成段落
NUMBERED_MARKER_RE = re.compile(r"^\[\d+\]\s*")
PLAIN_NUMBERED_RE = re.compile(r"^\d+[.)]\s*")

TOOL_DEF = {
    "name": "extract_paper",
    "description": "從一則文獻引用（可能只是一個網址，也可能是完整的學術文獻格式）中抽取結構化欄位",
    "input_schema": {
        "type": "object",
        "properties": {
            "authors": {
                "type": ["string", "null"],
                "description": "作者，依原文呈現，第一作者在前（例如 'Chen, M., Yu, J.-Y.'）；抓不到就 null",
            },
            "year": {
                "type": ["integer", "null"],
                "description": "出版年份；抓不到就 null",
            },
            "title": {
                "type": ["string", "null"],
                "description": "文章/資源標題；抓不到就 null",
            },
            "venue": {
                "type": ["string", "null"],
                "description": "期刊、會議或網站名稱；抓不到就 null",
            },
            "doi": {
                "type": ["string", "null"],
                "description": "DOI，只要 10.xxxx/... 那段，不含 https://doi.org/ 前綴；抓不到就 null",
            },
        },
        "required": ["authors", "year", "title", "venue", "doi"],
        "additionalProperties": False,
    },
    "strict": True,
}


# %% Splitting
def split_entries(reference_text: str) -> list[str]:
    """
    把一則 role='reference' chunk 的全文切成多篇獨立文獻引用。
    chunk 全文第一行是 Reference/References 標題，之後才是內容。

    Parameters
    ----------
    reference_text: str
        chunks.text（role='reference'）

    Returns
    -------
    entries: list[str]
        每篇獨立引用的原始文字（保留供 papers.raw 用）

    """
    _, _, body = reference_text.partition("\n")
    body = body.strip("\n")

    if re.search(r"^\[\d+\]", body, re.MULTILINE):
        parts = re.split(r"\n(?=\[\d+\])", body)
    else:
        parts = re.split(r"\n\s*\n", body)

    entries = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        p = NUMBERED_MARKER_RE.sub("", p)
        p = PLAIN_NUMBERED_RE.sub("", p)
        entries.append(p.strip())
    return entries


# %% Extraction
def extract_fields(entry_text: str) -> dict:
    """
    呼叫 Claude 把一篇文獻引用的原始文字抽成結構化欄位

    Parameters
    ----------
    entry_text: str
        單篇引用的原始文字（可能只是一個網址）

    Returns
    -------
    fields: dict
        authors / year / title / venue / doi，抓不到的欄位是 None

    """
    response = client.messages.create(
        model=EXTRACT_MODEL,
        max_tokens=500,
        tools=[TOOL_DEF],
        tool_choice={"type": "tool", "name": "extract_paper"},
        messages=[
            {
                "role": "user",
                "content": f"""這是一則大氣科學 Threads 貼文底下的文獻引用：

{entry_text}

請抽取結構化欄位。如果這只是一個網址、沒有作者/年份/標題等書目資訊，所有欄位填 null
（除非網址本身就是 doi.org 連結，這種情況把 DOI 填進 doi 欄位）。""",
            }
        ],
    )
    tool_use_block = next(b for b in response.content if b.type == "tool_use")
    return tool_use_block.input


# %% Dedup key
def normalize_for_key(s: str) -> str:
    """
    把字串正規化成只剩小寫英數與中文字，供 dedup_key 用

    Parameters
    ----------
    s: str

    Returns
    -------
    normalized: str

    """
    s = s.lower()
    return re.sub(r"[^a-z0-9一-鿿]+", "", s)


def compute_dedup_key(fields: dict, raw: str) -> str:
    """
    算 papers.dedup_key。有作者/年份/標題就用「第一作者姓氏_年份_標題前綴」
    （西式書目格式固定是「姓, 名縮寫」，取第一個逗號前就是姓氏）；
    書目資訊不全（例如只有網址）就退回原文的 hash，仍然保證唯一。

    Parameters
    ----------
    fields: dict
        extract_fields() 的回傳值

    raw: str
        這篇引用的原始文字

    Returns
    -------
    dedup_key: str

    """
    authors, year, title = fields.get("authors"), fields.get("year"), fields.get("title")
    if authors and year and title:
        surname = normalize_for_key(authors.split(",")[0])[:20]
        title_slug = normalize_for_key(title)[:40]
        return f"{surname}_{year}_{title_slug}"
    return "raw_" + hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]


# %% DB
def fetch_reference_chunks(cur):
    """
    取所有還沒處理過的 role='reference' chunk。
    用 post_id 在 post_papers 裡有沒有 'listed' 紀錄來判斷是否處理過——
    free tier 5 req/分鐘很珍貴，中斷後重跑不該浪費在已經做完的 chunk 上。
    已知限制：同一篇貼文若有 2 個 reference chunk（目前語料只有 2 篇），
    其中一個處理完就會讓另一個被誤判為「做過」而跳過，需要時再手動補。

    Parameters
    ----------
    cur: psycopg.Cursor object

    Returns
    -------
    chunks: list[tuple[int, str, str]]
        (chunk_id, post_id, text)

    """
    cur.execute(
        """
        SELECT c.id, c.post_id, c.text
        FROM chunks c
        WHERE c.role = 'reference'
        AND NOT EXISTS (
            SELECT 1 FROM post_papers pp
            WHERE pp.post_id = c.post_id AND pp.mention = 'listed'
        )
        ORDER BY c.id
        """
    )
    return cur.fetchall()


def get_or_create_paper(cur, fields: dict, raw: str) -> int:
    """
    取得或建立一筆 paper，同一篇文獻（同 dedup_key）只會有一列

    Parameters
    ----------
    cur: psycopg.Cursor object

    fields: dict
        extract_fields() 的回傳值

    raw: str
        原始引用文字，解析失敗時的保底

    Returns
    -------
    paper_id: int

    """
    dedup_key = compute_dedup_key(fields, raw)
    cur.execute(
        """
        INSERT INTO papers (dedup_key, doi, authors, year, title, venue, raw)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (dedup_key) DO UPDATE SET dedup_key = EXCLUDED.dedup_key
        RETURNING id
        """,
        (
            dedup_key,
            fields.get("doi"),
            fields.get("authors"),
            fields.get("year"),
            fields.get("title"),
            fields.get("venue"),
            raw,
        ),
    )
    return cur.fetchone()[0]


def link_post_paper(cur, post_id: str, paper_id: int):
    """
    把貼文跟文獻掛起來，mention 固定是 'listed'（Reference 區塊的完整條目）

    Parameters
    ----------
    cur: psycopg.Cursor object

    post_id: str

    paper_id: int

    Returns
    -------
    None

    """
    cur.execute(
        """
        INSERT INTO post_papers (post_id, paper_id, mention)
        VALUES (%s, %s, 'listed')
        ON CONFLICT DO NOTHING
        """,
        (post_id, paper_id),
    )


# %% Main
def main():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            chunks = fetch_reference_chunks(cur)
            print(f"共 {len(chunks)} 個 reference chunk 待處理")

            for chunk_id, post_id, text in chunks:
                entries = split_entries(text)
                try:
                    paper_ids = []
                    for entry in entries:
                        fields = extract_fields(entry)
                        paper_id = get_or_create_paper(cur, fields, entry)
                        link_post_paper(cur, post_id, paper_id)
                        paper_ids.append(paper_id)
                except APIStatusError as e:
                    print(f"API 呼叫失敗，狀態碼 {e.status_code}")
                    print(f"詳細內容：{e.response.text}")
                    print("已處理的部分已經存好了，重新執行會重跑這個 chunk（papers/post_papers 有 ON CONFLICT，安全）。")
                    break
                conn.commit()
                print(f"[chunk {chunk_id} / post {post_id}] {len(entries)} 篇 → paper_ids={paper_ids}")
    finally:
        conn.close()
        print("連線已關閉")


if __name__ == "__main__":
    main()
