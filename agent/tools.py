# %% Packages
from agent.citations import CitationRegistry
from agent.generate import fetch_context
from common.db import get_connection
from retrieval.arm_a_dense import get_embedding_config
from retrieval.arm_c_hybrid import retrieve_with_run

# %% Global Variables
# 職責切分（「折衷方案」）：search_posts 把文字內容一次給足（body+supplement 全文，跟
# agent/generate.py 的 fetch_context 用同一組 role，品質不打折），get_post_detail 只負責
# search_posts 不會附的「非文字結構化資料」——引用論文、圖片、關鍵字、permalink。
# 這樣問「這篇引用了哪些論文」一定會觸發 get_post_detail，多工具互用才會真的發生，
# 而不是因為 search_posts 什麼都給了、agent 永遠用不到其他工具。
DEFAULT_SEARCH_K = 5
DEFAULT_RELATED_K = 5
DENSE_ROLES = ("body", "supplement")  # 跟 arm_a_dense 的 A1 用同一組，get_related_posts 沿用

TOOL_DEFS = {
    
    "search_posts": {
        "name": "search_posts",
        "description": (
            "用語意+標註混合檢索（C 臂，ablation 裡表現最好的策略）在貼文資料庫裡找跟某個主題"
            "相關的貼文，回傳候選列表（含全文）。可能是空的——空的代表語料庫沒有相關內容，"
            "不代表搜尋失敗，不要因為空結果就重複呼叫。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "獨立、自我完整的查詢字串。不要用「它」「剛剛那個」這種代名詞，"
                    "要寫成就算脫離對話脈絡也能單獨理解的句子",
                },
                "k": {
                    "type": "integer",
                    "description": "回傳幾篇候選，一般問題用 5；需要較廣範圍（比較、統計類問題）可以用到 10",
                },
            },
            "required": ["query", "k"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    
    "get_post_detail": {
        "name": "get_post_detail",
        "description": (
            "取得某一篇貼文的結構化附加資訊：引用了哪些論文、有幾張圖、標註了哪些關鍵字、原始連結。"
            "貼文全文已經在 search_posts／get_related_posts 的結果裡了，這個工具不會重複附全文。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "post_id": {
                    "type": "string",
                    "description": "search_posts 或 get_related_posts 結果裡出現過的 post_id",
                }
            },
            "required": ["post_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    
    "get_related_posts": {
        "name": "get_related_posts",
        "description": (
            "根據某一篇已知貼文自己的語意向量，找出主題相近的其他貼文（不需要重新打字描述主題，"
            "純粹是向量鄰居查詢，速度很快）。只有在使用者明確想找延伸閱讀或類似主題時才用，"
            "不要每次回答都附上一串「相關貼文」。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "post_id": {"type": "string", "description": "要找誰的鄰居"},
                "k": {"type": "integer", "description": "回傳幾篇，一般用 5"},
            },
            "required": ["post_id", "k"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    
    "draft_post": {
        "name": "draft_post",
        "description": (
            "（僅限作者模式）撈出跟某個主題相關、已經寫過的貼文當風格與內容參考。"
            "這個工具只負責備料，不會幫你生成草稿——草稿要由你自己接著寫進回答裡，"
            "遵守 system prompt 裡的寫作規則。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "草稿主題"},
                "angle": {
                    "type": ["string", "null"],
                    "description": "想要的切角或重點，沒有特別要求就填 null",
                },
            },
            "required": ["topic", "angle"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}

# 雙角色的工具子集：reader 沒有 draft_post（讀者不該幫作者發新貼文的草稿）
PERSONA_TOOLS = {
    "reader": ("search_posts", "get_post_detail", "get_related_posts"),
    "author": ("search_posts", "get_post_detail", "get_related_posts", "draft_post"),
}


# %% Tool defs per persona
def tool_defs(persona: str) -> list[dict]:
    """
    依角色回傳可用的工具 schema 列表

    Parameters
    ----------
    persona: str
        'reader' 或 'author'

    Returns
    -------
    defs: list[dict]

    """
    return [TOOL_DEFS[name] for name in PERSONA_TOOLS[persona]]


# %% Tool implementations
# 每個實作函式簽章一致：(tool_input, registry) -> (payload, meta)
#   payload: 要序列化回傳給模型的結果
#   meta: {"standalone_query": str|None, "run_id": int|None}，給 agent/memory.py 落地用
def tool_search_posts(tool_input: dict, registry: CitationRegistry) -> tuple[dict, dict]:
    """
    search_posts 的實作：C 臂檢索 → 取全文 → 登記引用編號

    Parameters
    ----------
    tool_input: dict
        {"query": str, "k": int}

    registry: CitationRegistry

    Returns
    -------
    payload: dict
        {"results": [{"cite", "post_id", "date", "text"}, ...], "note": str（只有空結果才有）}

    meta: dict
        {"standalone_query": str, "run_id": int}

    """
    query = tool_input["query"]
    k = tool_input.get("k", DEFAULT_SEARCH_K)

    hits, run_id = retrieve_with_run(query, k=k)
    post_ids = [h["post_id"] for h in hits]

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            context = fetch_context(cur, post_ids)
    finally:
        conn.close()

    results = []
    for h in hits:
        entry = context.get(h["post_id"])
        if not entry:
            continue
        cite = registry.register(h["post_id"], entry["date"], entry["permalink"])
        results.append({"cite": cite, "post_id": h["post_id"], "date": entry["date"], "text": entry["text"]})

    payload = {"results": results}
    if not results:
        payload["note"] = "沒有找到相關貼文，代表語料庫裡沒有相關內容，不是搜尋失敗"
    return payload, {"standalone_query": query, "run_id": run_id}


def tool_get_post_detail(tool_input: dict, registry: CitationRegistry) -> tuple[dict, dict]:
    """
    get_post_detail 的實作：單篇的引用論文、圖片、關鍵字、permalink

    Parameters
    ----------
    tool_input: dict
        {"post_id": str}

    registry: CitationRegistry

    Returns
    -------
    payload: dict

    meta: dict
        這個工具不對應任何檢索，standalone_query/run_id 一律是 None

    """
    post_id = tool_input["post_id"]
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT to_char(p."timestamp", 'YYYY-MM-DD'), p.permalink FROM posts p WHERE p.id = %s""",
                (post_id,),
            )
            row = cur.fetchone()
            if row is None:
                return {"error": f"找不到 post_id {post_id}"}, {"standalone_query": None, "run_id": None}
            date, permalink = row

            cur.execute(
                """
                SELECT p.authors, p.year, p.title, pp.mention
                FROM post_papers pp JOIN papers p ON p.id = pp.paper_id
                WHERE pp.post_id = %s
                """,
                (post_id,),
            )
            cited_papers = [
                {"authors": authors, "year": year, "title": title, "mention": mention}
                for authors, year, title, mention in cur.fetchall()
            ]

            cur.execute("SELECT local_path, source FROM images WHERE root_post_id = %s", (post_id,))
            images = [{"local_path": path, "source": source} for path, source in cur.fetchall()]

            cur.execute(
                """
                SELECT k.word, k.category
                FROM post_keywords pk JOIN keywords k ON k.id = pk.keyword_id
                WHERE pk.post_id = %s ORDER BY k.category, k.word
                """,
                (post_id,),
            )
            keywords = [{"word": word, "category": category} for word, category in cur.fetchall()]
    finally:
        conn.close()

    cite = registry.register(post_id, date, permalink)
    payload = {
        "cite": cite,
        "post_id": post_id,
        "date": date,
        "permalink": permalink,
        "cited_papers": cited_papers,
        "images": images,
        "keywords": keywords,
    }
    return payload, {"standalone_query": None, "run_id": None}


def tool_get_related_posts(tool_input: dict, registry: CitationRegistry) -> tuple[dict, dict]:
    """
    get_related_posts 的實作：純 SQL 向量鄰居查詢，不經過 embedding API、不經過 Python 向量。
    `chunk_embeddings.embedding` 從 psycopg 取回來是字串，絕不能把它拉進 Python 再傳回 SQL——
    這裡用 CROSS JOIN 讓來源向量全程留在資料庫端。

    Parameters
    ----------
    tool_input: dict
        {"post_id": str, "k": int}

    registry: CitationRegistry

    Returns
    -------
    payload: dict
        {"related": [{"cite", "post_id", "date", "score", "text"}, ...], "error"/"note"（視情況）}

    meta: dict
        這個工具不對應 retrieval_runs，standalone_query/run_id 一律是 None

    """
    post_id = tool_input["post_id"]
    k = tool_input.get("k", DEFAULT_RELATED_K)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            config_id, _model, _query_task = get_embedding_config(cur)

            cur.execute(
                """
                SELECT 1 FROM chunks c JOIN chunk_embeddings ce ON ce.chunk_id = c.id
                WHERE c.post_id = %s AND c.role = 'body' AND ce.config_id = %s LIMIT 1
                """,
                (post_id, config_id),
            )
            if cur.fetchone() is None:
                return (
                    {"error": f"post_id {post_id} 沒有向量（可能不存在），查不到相關貼文"},
                    {"standalone_query": None, "run_id": None},
                )

            cur.execute(
                """
                WITH src AS (
                    SELECT ce.embedding AS vec
                    FROM chunks c JOIN chunk_embeddings ce ON ce.chunk_id = c.id
                    WHERE c.post_id = %(post_id)s AND c.role = 'body' AND ce.config_id = %(config_id)s
                    LIMIT 1
                ),
                ranked AS (
                    SELECT c.post_id,
                           1 - (ce.embedding <=> src.vec) AS score,
                           ROW_NUMBER() OVER (
                               PARTITION BY c.post_id
                               ORDER BY ce.embedding <=> src.vec ASC
                           ) AS rn
                    FROM chunk_embeddings ce
                    JOIN chunks c ON c.id = ce.chunk_id
                    CROSS JOIN src
                    WHERE ce.config_id = %(config_id)s
                      AND c.role = ANY(%(roles)s)
                      AND c.post_id <> %(post_id)s
                )
                SELECT r.post_id, r.score
                FROM ranked r
                WHERE r.rn = 1
                ORDER BY r.score DESC
                LIMIT %(k)s
                """,
                {"post_id": post_id, "config_id": config_id, "roles": list(DENSE_ROLES), "k": k},
            )
            neighbor_scores = {rel_id: score for rel_id, score in cur.fetchall()}
            context = fetch_context(cur, list(neighbor_scores.keys()))
    finally:
        conn.close()

    related = []
    for rel_id, score in neighbor_scores.items():
        entry = context.get(rel_id)
        if not entry:
            continue
        cite = registry.register(rel_id, entry["date"], entry["permalink"])
        related.append(
            {"cite": cite, "post_id": rel_id, "date": entry["date"], "score": round(score, 4), "text": entry["text"]}
        )
    related.sort(key=lambda item: item["score"], reverse=True)

    payload = {"related": related}
    if not related:
        payload["note"] = "沒有找到相關的其他貼文"
    return payload, {"standalone_query": None, "run_id": None}


def tool_draft_post(tool_input: dict, registry: CitationRegistry) -> tuple[dict, dict]:
    """
    draft_post 的實作：只備料，不生成。撈出主題相關的既有貼文當風格/內容參考，
    草稿由外層模型自己接著寫（system prompt 裡本來就有風格規則），好處是草稿能直接
    串流進答案，而不是等一次額外的巢狀 LLM 呼叫跑完才整塊吐出來。

    Parameters
    ----------
    tool_input: dict
        {"topic": str, "angle": str | None}

    registry: CitationRegistry

    Returns
    -------
    payload: dict

    meta: dict
        {"standalone_query": topic, "run_id": int}

    """
    topic = tool_input["topic"]
    angle = tool_input.get("angle")

    hits, run_id = retrieve_with_run(topic, k=DEFAULT_SEARCH_K)
    post_ids = [h["post_id"] for h in hits]

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            context = fetch_context(cur, post_ids)
    finally:
        conn.close()

    already_written = []
    for h in hits:
        entry = context.get(h["post_id"])
        if not entry:
            continue
        cite = registry.register(h["post_id"], entry["date"], entry["permalink"])
        already_written.append({"cite": cite, "post_id": h["post_id"], "date": entry["date"], "text": entry["text"]})

    payload = {
        "already_written": already_written,
        "note": (
            "這些是跟主題相關、已經寫過的貼文，當作風格與內容參考。草稿要由你自己接著寫，"
            "不是這個工具幫你生成的；可以重組既有內容、換個切角，但不能發明語料裡沒有的科學內容。"
        ),
    }
    if angle:
        payload["angle"] = angle
    return payload, {"standalone_query": topic, "run_id": run_id}


# %% Dispatch
TOOL_IMPLS = {
    "search_posts": tool_search_posts,
    "get_post_detail": tool_get_post_detail,
    "get_related_posts": tool_get_related_posts,
    "draft_post": tool_draft_post,
}


def execute_tool(name: str, tool_input: dict, registry: CitationRegistry) -> tuple[dict, dict]:
    """
    依工具名稱分派到對應實作

    Parameters
    ----------
    name: str

    tool_input: dict

    registry: CitationRegistry

    Returns
    -------
    payload: dict

    meta: dict

    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"error": f"未知的工具：{name}"}, {"standalone_query": None, "run_id": None}
    return impl(tool_input, registry)


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 3:
        print("用法：python -m agent.tools <tool_name> '<json 參數>'")
        print(f"可用工具：{list(TOOL_IMPLS)}")
        sys.exit(1)

    name, raw_input = sys.argv[1], sys.argv[2]
    registry = CitationRegistry()
    payload, meta = execute_tool(name, json.loads(raw_input), registry)
    print("=== payload ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("=== meta ===")
    print(meta)
    print("=== registry ===")
    print(registry.to_payload())
