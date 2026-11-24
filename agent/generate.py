# %% Packages
from anthropic import Anthropic

from agent.citations import cited_indices
from agent.prompts import SYSTEM_PROMPT
from common.db import get_connection
from retrieval.arm_c_hybrid import retrieve as retrieve_c

client = Anthropic()  # 自動讀取 ANTHROPIC_API_KEY

# %% Global Variables
# 生成用比較吃推理/組織能力的強模型，跟 B/C 臂選文用的 haiku（純分類/選擇）分開考量——
# 生成要處理「多篇貼文綜合成一個回答、保持角色口吻、誠實承認語料沒蓋到」這種更吃能力的任務
GENERATE_MODEL = "claude-sonnet-5"

# SYSTEM_PROMPT 從 agent.prompts re-export：風格規則（1~6，取自 strategies.ipynb 測出來效果
# 最佳的版本）跟內容規則（7~10，本專案的 grounding/引用/誠實拒答要求）現在只存在那一個地方，
# 這裡只是沿用同一個字串，不要在這裡重寫——HANDOFF.md/REPORT.md/style_prompt_test.md 都是
# 針對這份 prompt 的字面值記錄測試結果的


# %% Context
def fetch_context(cur, post_ids: list[str]) -> dict[str, dict]:
    """
    把命中的 post_id 轉成生成要用的全文（body + supplement chunk，依 ord 接起來），
    不用 legacy_post 或 role='reference'/'credit'/'aside'——這些是雜訊或結構化資料，
    不該出現在生成的 context 裡（跟 A1 臂挑 embedding role 的理由一致）。

    Parameters
    ----------
    cur: psycopg.Cursor object

    post_ids: list[str]

    Returns
    -------
    context: dict[str, dict]
        {post_id: {"date": str, "permalink": str, "text": str}}

    """
    cur.execute(
        """
        SELECT p.id, to_char(p."timestamp", 'YYYY-MM-DD'), p.permalink, c.text
        FROM posts p
        JOIN chunks c ON c.post_id = p.id
        WHERE p.id = ANY(%s) AND c.role IN ('body', 'supplement')
        ORDER BY p.id, c.ord
        """,
        (post_ids,),
    )
    context: dict[str, dict] = {}
    for post_id, date, permalink, text in cur.fetchall():
        entry = context.setdefault(post_id, {"date": date, "permalink": permalink, "text": ""})
        entry["text"] = f"{entry['text']}\n\n{text}".strip()
    return context


def build_context_block(post_ids: list[str], context: dict[str, dict]) -> str:
    """
    把 context 排版成「[1] 2026-04-21\n<全文>」的區塊，依 post_ids 的順序編號
    （也就是檢索排名順序，排名最前面的是 [1]）

    Parameters
    ----------
    post_ids: list[str]
        依檢索排名排序的 post_id

    context: dict[str, dict]
        fetch_context() 的回傳值

    Returns
    -------
    block: str

    """
    parts = []
    for i, post_id in enumerate(post_ids, start=1):
        entry = context.get(post_id)
        if not entry:
            continue
        parts.append(f"[{i}] {entry['date']}\n{entry['text']}")
    return "\n\n---\n\n".join(parts)


# %% Generation
def generate_answer(query: str, k: int = 5) -> dict:
    """
    RAG 生成入口：C 臂檢索 → 組 context → Claude 生成回答。
    檢索到 0 篇時直接組一個空 context 丟給 LLM——讓 LLM 自己用 SYSTEM_PROMPT 規則 3
    老實說「應該沒寫過」，而不是在程式碼裡寫死回覆字串（語氣才會跟有結果時一致）。

    Parameters
    ----------
    query: str
        使用者問題

    k: int
        檢索幾篇貼文當 context，預設 5

    Returns
    -------
    result: dict
        {"answer": str, "citations": [{"rank": int, "post_id": str, "date": str, "permalink": str}, ...]}

    """
    hits = retrieve_c(query, k=k)
    post_ids = [h["post_id"] for h in hits]

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            context = fetch_context(cur, post_ids)
    finally:
        conn.close()

    context_block = build_context_block(post_ids, context)
    user_content = (
        f"檢索到的貼文：\n\n{context_block}\n\n使用者的問題：{query}"
        if context_block
        else f"（這次檢索沒有找到任何相關貼文）\n\n使用者的問題：{query}"
    )

    response = client.messages.create(
        model=GENERATE_MODEL,
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    answer = "".join(b.text for b in response.content if b.type == "text")

    # C 臂目前還拒答不了（見 REPORT.md 第 5 節）：A1 子系統永遠會給候選，就算整批都不相關，
    # retrieve_c() 也一定會回傳 k 篇。只列出答案裡真的用 [n] 引用過的來源，而不是全部檢索結果，
    # 不然離題問題會出現「老實說沒寫過」但下面又列了 5 篇不相關貼文的矛盾畫面。
    cited_ranks = cited_indices(answer)
    citations = [
        {"rank": i, "post_id": post_id, **{k: v for k, v in context[post_id].items() if k != "text"}}
        for i, post_id in enumerate(post_ids, start=1)
        if post_id in context and i in cited_ranks
    ]
    return {"answer": answer, "citations": citations}


if __name__ == "__main__":
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "什麼是 WTG 近似？"
    result = generate_answer(query)
    print(result["answer"])
    if result["citations"]:
        print("\n引用來源：")
        for c in result["citations"]:
            print(f"  [{c['rank']}] {c['date']} {c['permalink']}")
