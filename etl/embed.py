# %% Packages
import numpy as np

from common.db import get_connection
from common.embedding import (
    EMBEDDING_DIM,
    EMBEDDING_DOC_TASK,
    EMBEDDING_MODEL,
    EMBEDDING_QUERY_TASK,
    embed_texts,
)

# %% Global Variables
# 哪些 role 要 embed，見 db/01_schema.sql 的角色分離表；image_caption 還沒生出來（要 vision
# model，是另一個 ETL 步驟），目前這裡跑起來會自然是 0 筆，之後補上也只是重跑這支就會抓到
EMBEDDABLE_ROLES = ("body", "supplement", "image_caption", "legacy_post")

# free tier 對 embed_content 的限制是「100 次/分鐘」，但疑似整批 contents 裡每一筆文字都算一次
# 配額（送 100 筆文字的一次呼叫就直接頂滿），批次要縮小，靠 common.embedding 的重試撐過去
BATCH_SIZE = 50


# %% Config
def get_or_create_embedding_config(cur) -> int:
    """
    取得或建立這組 embedding 設定的代理鍵（model, dim, doc_task 三者才構成一組設定，
    query_task 跟著同一列走，查詢端才不會配錯 task type，見 db/01_schema.sql）

    Parameters
    ----------
    cur: psycopg.Cursor object

    Returns
    -------
    config_id: int

    """
    cur.execute(
        """
        INSERT INTO embedding_configs (model, dim, doc_task, query_task, normalized)
        VALUES (%s, %s, %s, %s, TRUE)
        ON CONFLICT (model, dim, doc_task) DO UPDATE SET model = EXCLUDED.model
        RETURNING id
        """,
        (EMBEDDING_MODEL, EMBEDDING_DIM, EMBEDDING_DOC_TASK, EMBEDDING_QUERY_TASK),
    )
    return cur.fetchone()[0]


# %% DB
def fetch_chunks_to_embed(cur, config_id: int):
    """
    取還沒有這組 config 的 embedding 的可 embed chunk

    Parameters
    ----------
    cur: psycopg.Cursor object

    config_id: int

    Returns
    -------
    chunks: list[tuple[int, str]]
        (chunk_id, text)

    """
    cur.execute(
        """
        SELECT c.id, c.text
        FROM chunks c
        WHERE c.role = ANY(%s)
        AND NOT EXISTS (
            SELECT 1 FROM chunk_embeddings ce
            WHERE ce.chunk_id = c.id AND ce.config_id = %s
        )
        ORDER BY c.id
        """,
        (list(EMBEDDABLE_ROLES), config_id),
    )
    return cur.fetchall()


def write_embeddings(cur, config_id: int, chunk_ids: list[int], embeddings: list[np.ndarray]):
    """
    把 embedding 寫進 chunk_embeddings

    Parameters
    ----------
    cur: psycopg.Cursor object

    config_id: int

    chunk_ids: list[int]

    embeddings: list[np.ndarray]

    Returns
    -------
    None

    """
    for chunk_id, emb in zip(chunk_ids, embeddings):
        cur.execute(
            """
            INSERT INTO chunk_embeddings (chunk_id, config_id, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (chunk_id, config_id) DO NOTHING
            """,
            (chunk_id, config_id, list(emb)),
        )


# %% Main
def main():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            config_id = get_or_create_embedding_config(cur)
            conn.commit()

            chunks = fetch_chunks_to_embed(cur, config_id)
            print(f"config_id={config_id}，共 {len(chunks)} 個 chunk 待 embed")

            for i in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[i : i + BATCH_SIZE]
                chunk_ids = [c[0] for c in batch]
                texts = [c[1] for c in batch]

                embeddings = embed_texts(texts, EMBEDDING_DOC_TASK)
                write_embeddings(cur, config_id, chunk_ids, embeddings)
                conn.commit()
                print(f"  已處理 {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)}")
    finally:
        conn.close()
        print("連線已關閉")


if __name__ == "__main__":
    main()
