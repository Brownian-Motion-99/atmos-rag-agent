# %% Packages
import json

from common.db import get_connection
from common.embedding import EMBEDDING_QUERY_TASK, embed_texts
from retrieval.arm_a_dense import get_embedding_config, search_posts
from retrieval.arm_b_annotation import build_catalog, select_posts

# %% Global Variables
# C 臂 = A1（角色分離語意）+ B（標註）用 RRF 融合，不做「B 篩、A 排」的預篩設計——
# B 臂對離題查詢會老實回傳空陣列（見 arm_b_annotation.py 測試），預篩的話 C 臂會被
# B 的召回率卡死；RRF 只看名次不看分數，任一邊弱掉或掛零都不會拖死另一邊。
RRF_K = 60  # RRF 標準值，排名越後面對融合分數的影響力自然遞減
SUB_K = 10  # 兩個子系統各自拉的候選數，比最終 k 大一些才有得融合
DENSE_ROLES = ("body", "supplement")  # 語意那一半用 A1，不用含噪音的 A0


# %% Fusion
def reciprocal_rank_fusion(ranked_lists: list[list[str]], rrf_k: int = RRF_K) -> list[tuple[str, float]]:
    """
    RRF：score(d) = Σ 1/(rrf_k + rank_in_list)，只看每個子系統給的名次，
    不看分數——這樣才能融合 A 臂的 cosine 相似度跟 B 臂（完全沒有分數、只有順序）。
    某個 post 只在其中一個 list 出現也沒關係，就只拿那個 list 貢獻的分數。

    Parameters
    ----------
    ranked_lists: list[list[str]]
        每個子系統依相關性排序的 post_id list

    rrf_k: int

    Returns
    -------
    fused: list[tuple[str, float]]
        (post_id, rrf_score)，依分數由高到低排序

    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, post_id in enumerate(ranked, start=1):
            scores[post_id] = scores.get(post_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# %% DB logging
def log_run(cur, config: dict, question_id: int | None, fused: list[tuple[str, float]]) -> int:
    """
    把這次 C 臂的融合結果記進 retrieval_runs/retrieval_hits。
    score 存的是 RRF 分數（跟 A 臂的 cosine 相似度不是同一種單位，只在同一個 run 內有意義）。

    Parameters
    ----------
    cur: psycopg.Cursor object

    config: dict

    question_id: int | None

    fused: list[tuple[str, float]]
        reciprocal_rank_fusion() 的回傳值，已經截到最終 k

    Returns
    -------
    run_id: int

    """
    cur.execute(
        """
        INSERT INTO retrieval_runs (arm, config, question_id)
        VALUES ('C', %s, %s)
        RETURNING id
        """,
        (json.dumps(config), question_id),
    )
    run_id = cur.fetchone()[0]

    for rank, (post_id, score) in enumerate(fused, start=1):
        cur.execute(
            """
            INSERT INTO retrieval_hits (run_id, rank, post_id, score)
            VALUES (%s, %s, %s, %s)
            """,
            (run_id, rank, post_id, score),
        )
    return run_id


# %% Main
def retrieve_with_run(
    query: str, k: int = 5, sub_k: int = SUB_K, question_id: int | None = None
) -> tuple[list[dict], int]:
    """
    retrieve() 的本體，額外回傳 run_id。拆出這支是因為 agent 端的 messages.run_id 要接回
    這次檢索對應的 retrieval_runs 列（見 agent/tools.py），但不想為了這一個欄位去動
    retrieve() 的簽章——eval/run_ablation.py 跟 agent/generate.py 都還在用原本的回傳形狀，
    維持不動才能保證 REPORT.md 的 0.822/0.746 不會因為這次重構而有疑慮。

    Parameters
    ----------
    query: str
        使用者查詢

    k: int
        最終回傳幾篇，預設 5

    sub_k: int
        A1、B 兩個子系統各自拉幾篇候選進來融合，預設 10（比 k 大，融合才有意義）

    question_id: int | None
        要跑 eval 時傳 eval_questions.id，平常用就留 None

    Returns
    -------
    results: list[dict]
        [{"post_id": ..., "score": ..., "rank": ...}, ...]

    run_id: int

    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # A1 子系統（純語意）
            config_id, model, query_task = get_embedding_config(cur)
            query_vec = embed_texts([query], EMBEDDING_QUERY_TASK)[0]
            dense_hits = search_posts(cur, config_id, query_vec, DENSE_ROLES, sub_k)
            dense_ranked = [post_id for post_id, _chunk_id, _score in dense_hits]

            # B 子系統（標註，LLM 讀目錄選文章）
            catalog_text, valid_ids = build_catalog(cur)
            selections = select_posts(query, catalog_text, sub_k)
            selections = [s for s in selections if s["post_id"] in valid_ids]
            annotation_ranked = [s["post_id"] for s in selections]

            fused = reciprocal_rank_fusion([dense_ranked, annotation_ranked])[:k]

            config = {
                "k": k,
                "sub_k": sub_k,
                "rrf_k": RRF_K,
                "dense_roles": list(DENSE_ROLES),
                "dense_config_id": config_id,
            }
            run_id = log_run(cur, config, question_id, fused)
            conn.commit()

            results = [
                {"post_id": post_id, "score": score, "rank": i}
                for i, (post_id, score) in enumerate(fused, start=1)
            ]
            print(
                f"[run {run_id}] (C) 查詢「{query}」→ {len(results)} 篇 "
                f"（dense {len(dense_ranked)} 篇、annotation {len(annotation_ranked)} 篇參與融合）"
            )
            return results, run_id
    finally:
        conn.close()


def retrieve(query: str, k: int = 5, sub_k: int = SUB_K, question_id: int | None = None) -> list[dict]:
    """
    C 臂的檢索入口：A1（語意）+ B（標註）各自產生候選排序 → RRF 融合 → 記錄 → 回傳。
    不需要 run_id 的既有呼叫者（eval/run_ablation.py、agent/generate.py）都走這支；
    需要 run_id 的（agent/tools.py）改呼叫 retrieve_with_run()。

    Parameters
    ----------
    query: str
        使用者查詢

    k: int
        最終回傳幾篇，預設 5

    sub_k: int
        A1、B 兩個子系統各自拉幾篇候選進來融合，預設 10（比 k 大，融合才有意義）

    question_id: int | None
        要跑 eval 時傳 eval_questions.id，平常用就留 None

    Returns
    -------
    results: list[dict]
        [{"post_id": ..., "score": ..., "rank": ...}, ...]

    """
    results, _run_id = retrieve_with_run(query, k=k, sub_k=sub_k, question_id=question_id)
    return results


if __name__ == "__main__":
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "季風跟 ENSO 有什麼關係"
    for r in retrieve(query):
        print(f"  [{r['rank']}] {r['post_id']} — RRF {r['score']:.4f}")
