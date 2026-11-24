# %% Packages
import json

from common.db import get_connection
from common.embedding import EMBEDDING_QUERY_TASK, embed_texts

# %% Global Variables
# A0：現狀 baseline（legacy_post，含噪音）；A1：角色分離後的純語意（body+supplement）。
# 查詢路徑完全一樣，只差篩哪些 role——這正是「一切皆 chunk」設計要達成的效果
# （見 HANDOFF.md 第 3 節決定 #1、db/01_schema.sql 的 chunks role 說明）
ARM_ROLES = {
    "A0": ("legacy_post",),
    "A1": ("body", "supplement"),
}


# %% Config
def get_embedding_config(cur):
    """
    拿現在唯一一組 embedding 設定。之後要做多組 ablation（換模型/維度）
    再加條件篩選，現在只有一組就不過度設計。

    Parameters
    ----------
    cur: psycopg.Cursor object

    Returns
    -------
    config_id: int
    model: str
    query_task: str

    """
    cur.execute("SELECT id, model, query_task FROM embedding_configs ORDER BY id LIMIT 1")
    return cur.fetchone()


# %% Search
def search_posts(cur, config_id: int, query_vec, roles: tuple[str, ...], k: int):
    """
    pgvector cosine 相似度搜尋，做 parent-document retrieval：
    命中的是 chunk（body/supplement/legacy_post），但回傳整篇貼文，
    一篇貼文有多個 chunk 命中時取分數最高的那個代表這篇貼文
    （見 HANDOFF.md 第 3 節決定 #4：「檢索命中 segment，回傳整篇 parent」）。
    `<=>` 是 pgvector 的 cosine distance，embedding 已 L2 normalize，
    所以 1 - distance 就是 cosine similarity。

    Parameters
    ----------
    cur: psycopg.Cursor object

    config_id: int

    query_vec: list[float]

    roles: tuple[str, ...]
        這個臂要搜哪些 role（A0 只搜 legacy_post，A1 搜 body+supplement）

    k: int
        回傳幾篇貼文

    Returns
    -------
    hits: list[tuple[str, int, float]]
        (post_id, chunk_id, score)，依 score 由高到低排序，每篇貼文只出現一次

    """
    cur.execute(
        """
        WITH ranked AS (
            SELECT
                c.post_id,
                c.id AS chunk_id,
                1 - (ce.embedding <=> %(qv)s::vector) AS score,
                ROW_NUMBER() OVER (
                    PARTITION BY c.post_id
                    ORDER BY ce.embedding <=> %(qv)s::vector ASC
                ) AS rn
            FROM chunk_embeddings ce
            JOIN chunks c ON c.id = ce.chunk_id
            WHERE ce.config_id = %(config_id)s AND c.role = ANY(%(roles)s)
        )
        SELECT post_id, chunk_id, score FROM ranked
        WHERE rn = 1
        ORDER BY score DESC
        LIMIT %(k)s
        """,
        {"qv": list(query_vec), "config_id": config_id, "roles": list(roles), "k": k},
    )
    return cur.fetchall()


# %% DB logging
def log_run(cur, arm: str, config: dict, question_id: int | None, hits: list[tuple[str, int, float]]) -> int:
    """
    把這次 A 臂的檢索結果記進 retrieval_runs/retrieval_hits，供之後算 recall/nDCG 用。
    跟 B 臂不同，A 臂有真正的相似度分數，score 不是 NULL。

    Parameters
    ----------
    cur: psycopg.Cursor object

    arm: str
        'A0' 或 'A1'

    config: dict

    question_id: int | None

    hits: list[tuple[str, int, float]]
        search_posts() 的回傳值

    Returns
    -------
    run_id: int

    """
    cur.execute(
        """
        INSERT INTO retrieval_runs (arm, config, question_id)
        VALUES (%s, %s, %s)
        RETURNING id
        """,
        (arm, json.dumps(config), question_id),
    )
    run_id = cur.fetchone()[0]

    for rank, (post_id, chunk_id, score) in enumerate(hits, start=1):
        cur.execute(
            """
            INSERT INTO retrieval_hits (run_id, rank, post_id, chunk_id, score)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (run_id, rank, post_id, chunk_id, score),
        )
    return run_id


# %% Main
def retrieve(query: str, arm: str = "A1", k: int = 5, question_id: int | None = None) -> list[dict]:
    """
    A 臂的檢索入口：embed 查詢 → pgvector 相似度搜尋 → 記錄 → 回傳

    Parameters
    ----------
    query: str
        使用者查詢

    arm: str
        'A0'（legacy_post baseline）或 'A1'（角色分離純語意），預設 'A1'

    k: int
        回傳幾篇，預設 5

    question_id: int | None
        要跑 eval 時傳 eval_questions.id，平常用就留 None

    Returns
    -------
    results: list[dict]
        [{"post_id": ..., "score": ..., "rank": ...}, ...]

    """
    roles = ARM_ROLES[arm]
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            config_id, model, query_task = get_embedding_config(cur)
            query_vec = embed_texts([query], EMBEDDING_QUERY_TASK)[0]

            hits = search_posts(cur, config_id, query_vec, roles, k)

            config = {"model": model, "config_id": config_id, "k": k, "roles": list(roles)}
            run_id = log_run(cur, arm, config, question_id, hits)
            conn.commit()

            results = [
                {"post_id": post_id, "score": score, "rank": i}
                for i, (post_id, _chunk_id, score) in enumerate(hits, start=1)
            ]
            print(f"[run {run_id}] ({arm}) 查詢「{query}」→ {len(results)} 篇")
            return results
    finally:
        conn.close()


if __name__ == "__main__":
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "季風跟 ENSO 有什麼關係"
    arm = sys.argv[2] if len(sys.argv) > 2 else "A1"
    for r in retrieve(query, arm=arm):
        print(f"  [{r['rank']}] {r['post_id']} — {r['score']:.4f}")
