# %% Packages
import re

from common.db import get_connection

# %% Global Variables
TITLE_END_MARKER = "》"

# supplement 跟 aside 的分界：實際查過 204 則非 reference 留言的字數分布，
# 2–49 字 62 則、50+ 字 35 則，是個斷層而非隨便訂的門檻（見 HANDOFF.md）
SUPPLEMENT_MIN_LEN = 50

REFERENCE_PREFIX_RE = re.compile(r"^references?\b", re.IGNORECASE)
CREDIT_LINE_RE = re.compile(
    r"^(圖片來源|圖片出處|拍攝地點|figure credit|image credit)\s*[:：]", re.IGNORECASE
)


# %% DB
def fetch_corpus_posts(cur):
    """
    取 corpus_posts（已排除停更）的 id 與本文

    Parameters
    ----------
    cur: psycopg.Cursor object

    Returns
    -------
    posts: list[tuple[str, str]]
        (post_id, text)

    """
    cur.execute("SELECT id, text FROM corpus_posts ORDER BY timestamp ASC")
    return cur.fetchall()


def fetch_replies(cur, post_id: str):
    """
    取某篇貼文底下的留言，依時間排序

    Parameters
    ----------
    cur: psycopg.Cursor object

    post_id: str

    Returns
    -------
    replies: list[tuple[str, str]]
        (reply_id, text)

    """
    cur.execute(
        """
        SELECT id, text FROM replies
        WHERE root_post_id = %s
        ORDER BY "timestamp" ASC
        """,
        (post_id,),
    )
    return cur.fetchall()


# %% Segmenting
def strip_span(source: str, start: int, end: int):
    """
    取 source[start:end] 去除頭尾空白後的文字與對應的絕對位移，
    確保 source[exact_start:exact_end] 跟回傳的 text 逐字元相等（供 chunks.src_start/src_end 驗證用）

    Parameters
    ----------
    source: str
        完整原文（post.text 或 reply.text）

    start: int
    end: int
        欲截取的區間（相對於 source）

    Returns
    -------
    text: str
    exact_start: int
    exact_end: int

    """
    segment = source[start:end]
    lstripped = segment.lstrip()
    left_trim = len(segment) - len(lstripped)
    text = lstripped.rstrip()
    exact_start = start + left_trim
    return text, exact_start, exact_start + len(text)


def find_credit_span(text: str):
    """
    從文字結尾往前掃連續符合的 metadata 行（圖片來源／拍攝地點／Figure credit 等），
    可能不只一行（例如「圖片來源」跟「拍攝地點」疊在一起），全部當同一個 credit chunk

    Parameters
    ----------
    text: str

    Returns
    -------
    (start, end): tuple[int, int] | None
        這些行合計在 text 中的區間；一行都沒找到就回傳 None

    """
    end = len(text.rstrip())
    start = end
    cursor = end
    while cursor > 0:
        prev_newline = text.rfind("\n", 0, cursor)
        line = text[prev_newline + 1 : cursor]
        if not CREDIT_LINE_RE.match(line.strip()):
            break
        start = prev_newline + 1
        cursor = prev_newline
    if start == end:
        return None
    return start, end


def classify_reply(text: str) -> str:
    """
    把一則留言分成 reference / supplement / aside 三類之一

    判準（見 HANDOFF.md 角色分離章節）：
    - reference：開頭是 Reference(s)，抽進 papers 表，不 embed
    - supplement：扣掉 reference 之後，字數 >= SUPPLEMENT_MIN_LEN，embed
    - aside：其餘（殘留術語詞、碎念等），不進檢索
      原本想獨立出 gloss 處理術語註解，撤回——這些短留言是引用貼文底下的
      回覆，原貼文抓不到 API，DB 裡只剩孤立詞彙，沒有語境可以當獨立檢索單位

    Parameters
    ----------
    text: str
        已去頭尾空白的留言全文

    Returns
    -------
    role: str

    """
    if REFERENCE_PREFIX_RE.match(text):
        return "reference"
    if len(text) >= SUPPLEMENT_MIN_LEN:
        return "supplement"
    return "aside"


def build_chunks(post_text: str, replies: list[tuple[str, str]]):
    """
    把一篇貼文（本文 + 留言）切成帶 role 的 chunk list

    Parameters
    ----------
    post_text: str
        貼文原文（含系列標題）

    replies: list[tuple[str, str]]
        (reply_id, text)，依時間排序

    Returns
    -------
    chunks: list[dict]
        每個 dict 含 role / ord / text / reply_id / src_start / src_end，
        對應 chunks 表的欄位（image_id 一律 NULL，segment.py 不處理圖說/圖片歸屬）

    """
    chunks = []

    # 去系列標題：找「》」，往後的空白由 strip_span 處理，不假設固定字元數
    title_end = post_text.find(TITLE_END_MARKER)
    body_start = title_end + 1 if title_end != -1 else 0

    # 去結尾 credit 行
    credit_span = find_credit_span(post_text[body_start:])
    if credit_span is not None:
        rel_start, rel_end = credit_span
        credit_abs_start = body_start + rel_start
        credit_abs_end = body_start + rel_end
        body_end = credit_abs_start
    else:
        credit_abs_start = credit_abs_end = None
        body_end = len(post_text)

    body_text, body_s, body_e = strip_span(post_text, body_start, body_end)
    chunks.append(
        {
            "role": "body",
            "ord": 0,
            "text": body_text,
            "reply_id": None,
            "src_start": body_s,
            "src_end": body_e,
        }
    )

    ord_counter = 1

    if credit_abs_start is not None:
        credit_text, credit_s, credit_e = strip_span(
            post_text, credit_abs_start, credit_abs_end
        )
        chunks.append(
            {
                "role": "credit",
                "ord": ord_counter,
                "text": credit_text,
                "reply_id": None,
                "src_start": credit_s,
                "src_end": credit_e,
            }
        )
        ord_counter += 1

    for reply_id, reply_text in replies:
        text, s, e = strip_span(reply_text, 0, len(reply_text))
        chunks.append(
            {
                "role": classify_reply(text),
                "ord": ord_counter,
                "text": text,
                "reply_id": reply_id,
                "src_start": s,
                "src_end": e,
            }
        )
        ord_counter += 1

    # legacy_post：忠實重現現行 assemble() 的輸出（本文含 credit 行 + 全部留言），當 A0 baseline
    # 沒有單一 src_span 可對應（橫跨本文與多則留言），src_start/src_end 留 NULL
    legacy_text = post_text[body_start:].strip()
    for _, reply_text in replies:
        legacy_text += "\n\n" + reply_text
    chunks.append(
        {
            "role": "legacy_post",
            "ord": -1,
            "text": legacy_text,
            "reply_id": None,
            "src_start": None,
            "src_end": None,
        }
    )

    return chunks


# %% Writing
def insert_chunks(cur, post_id: str, chunks: list[dict]):
    """
    把切好的 chunk list 寫進 chunks 表

    Parameters
    ----------
    cur: psycopg.Cursor object

    post_id: str

    chunks: list[dict]

    Returns
    -------
    None

    """
    for c in chunks:
        cur.execute(
            """
            INSERT INTO chunks (post_id, reply_id, role, ord, text, src_start, src_end)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (post_id, ord) DO NOTHING
            """,
            (
                post_id,
                c["reply_id"],
                c["role"],
                c["ord"],
                c["text"],
                c["src_start"],
                c["src_end"],
            ),
        )


# %% Main
def main():
    with get_connection() as conn:
        with conn.cursor() as cur:
            posts = fetch_corpus_posts(cur)
            for post_id, post_text in posts:
                replies = fetch_replies(cur, post_id)
                chunks = build_chunks(post_text, replies)
                insert_chunks(cur, post_id, chunks)
        conn.commit()


if __name__ == "__main__":
    main()
