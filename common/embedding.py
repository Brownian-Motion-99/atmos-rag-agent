# %% Packages
import os
import re
import time

import numpy as np
from google import genai
from google.genai.errors import APIError
from google.genai.types import EmbedContentConfig

client = genai.Client()  # 自動讀取 GEMINI_API_KEY

# %% Global Variables
# embedding 只留給 Gemini（Anthropic 沒有公開 embedding API），見 HANDOFF.md 第 3 節
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "1536"))
EMBEDDING_DOC_TASK = os.environ.get("EMBEDDING_DOC_TASK", "RETRIEVAL_DOCUMENT")
EMBEDDING_QUERY_TASK = os.environ.get("EMBEDDING_QUERY_TASK", "RETRIEVAL_QUERY")

# free tier 對 embed_content 的限制是「100 次/分鐘」，但疑似整批 contents 裡每一筆文字都算一次
# 配額（送 100 筆文字的一次呼叫就直接頂滿），批次要縮小，靠重試撐過去，不是縮短呼叫次數
RATE_LIMIT_RETRY_DEFAULT = 30
MAX_RATE_LIMIT_RETRIES = 10


# %% Embedding
def embed_texts(texts: list[str], task_type: str) -> list[np.ndarray]:
    """
    呼叫 Gemini 把一批文字轉成 embedding，L2 normalize（沿用
    rag/embedding-brownian-motion/embedding.py 的慣例）。
    doc/query 要分開傳 task_type——embedding_configs 把兩者綁同一列正是為了這件事
    （見 db/01_schema.sql），餵錯 task_type 兩邊向量空間就不對稱、相似度會算錯。

    Parameters
    ----------
    texts: list[str]

    task_type: str
        EMBEDDING_DOC_TASK（建索引用）或 EMBEDDING_QUERY_TASK（查詢用）

    Returns
    -------
    embeddings: list[np.ndarray]

    """
    for attempt in range(1, MAX_RATE_LIMIT_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIM,
                ),
            )
            break
        except APIError as e:
            if e.code != 429:
                raise
            m = re.search(r"retry in ([\d.]+)s", str(e.message))
            wait = float(m.group(1)) + 1 if m else RATE_LIMIT_RETRY_DEFAULT
            print(f"  [rate limit] 第 {attempt} 次，等 {wait:.0f}s 後重試")
            time.sleep(wait)
    else:
        raise RuntimeError(f"rate limit 重試 {MAX_RATE_LIMIT_RETRIES} 次仍然失敗")

    embeddings = []
    for emb in response.embeddings:
        vec = np.asarray(emb.values)
        vec /= np.sqrt(np.sum(np.square(vec)))
        embeddings.append(vec)
    return embeddings
