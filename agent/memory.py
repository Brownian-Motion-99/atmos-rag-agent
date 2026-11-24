# %% Packages
import json

# %% Global Variables
# 一輪寫幾列（實際列數依工具呼叫次數而定，這只是示意）：
#   user      使用者原文
#   tool  ×N  每次工具呼叫一列，tool_name/tool_payload/standalone_query/run_id 都可能非 NULL
#   assistant 最終答案全文，tool_payload 存 {"citations": ..., "rounds": ...}（見 agent/citations.py）
#
# 交易邊界：每寫一列就 commit（呼叫端負責），不要把整輪包成單一交易——一次 LLM 回合要幾十秒，
# 包成單一交易會把連線跟 conversation 列的鎖整段佔住，中途崩潰也會把工具軌跡一起弄丟。
VALID_ROLES = ("user", "assistant", "tool")


# %% Conversations
def create_conversation(cur, persona: str = "reader", user_key: str | None = None) -> str:
    """
    建立一個新對話

    Parameters
    ----------
    cur: psycopg.Cursor object

    persona: str
        'reader' 或 'author'

    user_key: str | None
        外部使用者識別，沒有就留 None（schema 允許）

    Returns
    -------
    conversation_id: str
        UUID 字串；psycopg3 把 uuid 欄位讀回來是 uuid.UUID 物件，這裡統一轉成 str，
        外部（loop.py/server.py/CLI）全程只看得到字串，不用處理 UUID 型別

    """
    cur.execute(
        "INSERT INTO conversations (persona, user_key) VALUES (%s, %s) RETURNING id",
        (persona, user_key),
    )
    return str(cur.fetchone()[0])


def get_conversation(cur, conversation_id: str) -> dict | None:
    """
    取得對話的中繼資料（persona 要從這裡讀，不是從每次請求的 body 讀——
    schema 把 persona 放在對話上，每個請求都能帶會變成第二個事實來源）

    Parameters
    ----------
    cur: psycopg.Cursor object

    conversation_id: str

    Returns
    -------
    conversation: dict | None
        {"id", "user_key", "persona", "summary", "profile"}；不存在回傳 None

    """
    cur.execute(
        "SELECT id, user_key, persona, summary, profile FROM conversations WHERE id = %s",
        (conversation_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    conv_id, user_key, persona, summary, profile = row
    return {"id": str(conv_id), "user_key": user_key, "persona": persona, "summary": summary, "profile": profile}


def touch(cur, conversation_id: str) -> None:
    """
    更新 updated_at。這欄有 DEFAULT now() 但沒有 trigger，不手動更新就會永遠停在 created_at

    Parameters
    ----------
    cur: psycopg.Cursor object

    conversation_id: str

    Returns
    -------
    None

    """
    cur.execute("UPDATE conversations SET updated_at = now() WHERE id = %s", (conversation_id,))


# %% Messages
def _next_seq(cur, conversation_id: str) -> int:
    """
    算下一個 seq。先鎖 conversation 列再算，讓同一個對話的寫入序列化、不同對話互不影響
    （不能對 max(seq) 這種聚合結果下 FOR UPDATE，所以拿 conversation 列當鎖物件）；
    UNIQUE(conversation_id, seq) 是後盾，萬一真的撞上會直接是 DB 層的 constraint violation
    而不是悄悄覆蓋掉一列。

    Parameters
    ----------
    cur: psycopg.Cursor object

    conversation_id: str

    Returns
    -------
    seq: int

    """
    cur.execute("SELECT id FROM conversations WHERE id = %s FOR UPDATE", (conversation_id,))
    if cur.fetchone() is None:
        raise ValueError(f"conversation {conversation_id} 不存在")
    cur.execute("SELECT coalesce(max(seq), 0) + 1 FROM messages WHERE conversation_id = %s", (conversation_id,))
    return cur.fetchone()[0]


def append_message(
    cur,
    conversation_id: str,
    role: str,
    *,
    content: str | None = None,
    tool_name: str | None = None,
    tool_payload: dict | None = None,
    standalone_query: str | None = None,
    run_id: int | None = None,
) -> int:
    """
    寫入一列訊息

    Parameters
    ----------
    cur: psycopg.Cursor object

    conversation_id: str

    role: str
        'user' / 'assistant' / 'tool'

    content: str | None
        user/assistant 是對應的文字；tool 是給人看的一行中文摘要（例如「找到 5 篇」）

    tool_name: str | None
        只有 role='tool' 才有

    tool_payload: dict | None
        role='tool' 存 {"input":..., "output":..., "user_text":...}（user_text 讓
        standalone_query 可以對照原始問題，證明它真的是改寫過的查詢，見 REPORT.md）；
        role='assistant' 存 {"citations":..., "rounds":...}

    standalone_query: str | None
        只有觸發檢索的 tool 列才有意義

    run_id: int | None
        對應到 retrieval_runs.id，只有 search_posts/draft_post 這類真的有檢索的 tool 列才有

    Returns
    -------
    seq: int

    """
    if role not in VALID_ROLES:
        raise ValueError(f"未知的 role：{role}")
    seq = _next_seq(cur, conversation_id)
    cur.execute(
        """
        INSERT INTO messages
            (conversation_id, seq, role, content, tool_name, tool_payload, standalone_query, run_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            conversation_id,
            seq,
            role,
            content,
            tool_name,
            json.dumps(tool_payload, ensure_ascii=False) if tool_payload is not None else None,
            standalone_query,
            run_id,
        ),
    )
    return seq


# %% History reload
def _citation_footer(tool_payload: dict | None) -> str:
    """
    把 assistant 訊息的 tool_payload.citations 排版成一行可讀的對照表，附在回放給模型看的
    歷史文字後面。沒有這行，模型看得到自己上一輪寫過 [2]，卻拿不到 post_id 去呼叫
    get_post_detail／get_related_posts 做追問——這是「記憶 × 多工具互用」demo 能不能成立的關鍵。

    Parameters
    ----------
    tool_payload: dict | None

    Returns
    -------
    footer: str
        沒有可用的引用資訊就回傳空字串

    """
    if not tool_payload:
        return ""
    citations = tool_payload.get("citations") or {}
    items = sorted(
        ((post_id, meta) for post_id, meta in citations.items() if meta.get("date")),
        key=lambda item: item[1]["cite"],
    )
    if not items:
        return ""
    parts = [f"[{meta['cite']}]={post_id}・{meta['date']}" for post_id, meta in items]
    return f"\n\n（引用對照：{'；'.join(parts)}）"


def load_history(cur, conversation_id: str, max_turns: int = 12) -> list[dict]:
    """
    把對話歷史轉成 Anthropic messages 格式，供下一輪接續對話用。

    只取 user/assistant 兩種角色——**不重播工具呼叫**（不補成 tool_use/tool_result block）：

    1. messages 表沒有 tool_use_id 欄位、也沒記 assistant content block 的順序，
       硬湊 id 只要對不上就是 API 層的 400，整段對話變得不可回放
    2. 工具結果是整篇貼文全文，重播會讓 context 隨對話長度線性膨脹，
       只為了重新提供 assistant 早就摘要並引用過的資訊
    3. 追問時重新檢索本來就是正確的 agent 行為，不是功能倒退
    4. 損失有限且已補償：模型拿不到三輪前的原文，但引用對照 footer 給了它 post_id，
       一次 get_post_detail 就能補回來

    Parameters
    ----------
    cur: psycopg.Cursor object

    conversation_id: str

    max_turns: int
        最多回放幾輪（一輪 = 一則 user + 一則 assistant），預設 12

    Returns
    -------
    messages: list[dict]
        [{"role": "user"|"assistant", "content": str}, ...]，依時間正序

    """
    cur.execute(
        """
        SELECT role, content, tool_payload
        FROM messages
        WHERE conversation_id = %s AND role IN ('user', 'assistant')
        ORDER BY seq DESC
        LIMIT %s
        """,
        (conversation_id, max_turns * 2),
    )
    rows = list(reversed(cur.fetchall()))

    # Anthropic 要求 messages[0] 必須是 user；視窗截斷點剛好落在 assistant 開頭時要丟掉它，
    # 不然整個回放會被 API 拒絕——這是真的會踩到的情況，不是理論上的邊界
    while rows and rows[0][0] == "assistant":
        rows = rows[1:]

    messages = []
    for role, content, tool_payload in rows:
        text = content or ""
        if role == "assistant":
            text += _citation_footer(tool_payload)
        messages.append({"role": role, "content": text})
    return messages


def last_citation_map(cur, conversation_id: str) -> dict[str, dict]:
    """
    取得最近一則 assistant 訊息的完整引用登記簿，餵給新一輪的 CitationRegistry 當 initial。
    只需要「最近一則」是因為每輪的 registry 都是從上一輪的狀態累加出來的，
    最新一筆的 citations 本身就是累積到當下的完整狀態。

    Parameters
    ----------
    cur: psycopg.Cursor object

    conversation_id: str

    Returns
    -------
    citations: dict[str, dict]
        {post_id: {"cite": int, "date": str, "permalink": str}}，沒有就回傳空 dict

    """
    cur.execute(
        """
        SELECT tool_payload FROM messages
        WHERE conversation_id = %s AND role = 'assistant' AND tool_payload IS NOT NULL
        ORDER BY seq DESC LIMIT 1
        """,
        (conversation_id,),
    )
    row = cur.fetchone()
    if row is None or not row[0]:
        return {}
    return row[0].get("citations", {})


if __name__ == "__main__":
    from common.db import get_connection

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cid = create_conversation(cur, persona="reader")
            conn.commit()
            print(f"建立對話 {cid}")

            append_message(cur, cid, "user", content="什麼是 WTG 近似？")
            conn.commit()

            append_message(
                cur,
                cid,
                "tool",
                content="找到 3 篇",
                tool_name="search_posts",
                tool_payload={"input": {"query": "什麼是 WTG 近似？", "k": 3}, "output": "...", "user_text": "什麼是 WTG 近似？"},
                standalone_query="什麼是 WTG 近似？",
                run_id=None,  # 示範用，沒有真的跑檢索；真實情境下這裡會是 retrieval_runs.id
            )
            conn.commit()

            append_message(
                cur,
                cid,
                "assistant",
                content="WTG 近似是... [1]",
                tool_payload={
                    "citations": {"18083563412525331": {"cite": 1, "date": "2026-04-21", "permalink": "https://x"}},
                    "rounds": 1,
                },
            )
            touch(cur, cid)
            conn.commit()

            cur.execute("SELECT seq, role, tool_name, standalone_query, run_id FROM messages WHERE conversation_id = %s ORDER BY seq", (cid,))
            print("\n=== messages 表 ===")
            for row in cur.fetchall():
                print(" ", row)

            print("\n=== load_history() ===")
            for m in load_history(cur, cid):
                print(" ", m)

            print("\n=== last_citation_map() ===")
            print(" ", last_citation_map(cur, cid))
    finally:
        conn.close()
