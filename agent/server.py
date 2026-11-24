# %% Packages
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.loop import run_turn
from agent.memory import create_conversation, get_conversation
from common.db import get_connection

app = FastAPI()

# %% Global Variables
VALID_PERSONAS = ("reader", "author")


# %% Request/Response models
class ChatRequest(BaseModel):
    conversation_id: str | None = None
    persona: str = "reader"  # 只在建立新對話時用到，既有對話一律以 DB 裡的 persona 為準
    user_key: str | None = None
    text: str


# %% SSE
def sse_frame(event: dict) -> str:
    """
    把一個事件 dict 包成一個 SSE frame。`data:` 一定要是單行 JSON——答案 token 常常含換行，
    如果直接把原始文字塞進 data 行，裡面的 `\\n` 會被 SSE 協定解讀成 frame 結束，整個事件被截斷。
    `json.dumps()` 會把字串裡的換行跳脫成 `\\n`（兩個字元），不是真的換行，所以天生就是單行。

    Parameters
    ----------
    event: dict
        agent.loop.run_turn() yield 出來的事件，一定要有 "type" 鍵

    Returns
    -------
    frame: str

    """
    event_type = event.get("type", "message")
    data = json.dumps(event, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n"


def sse_frames(events):
    """
    把 run_turn() 的事件迭代器轉成 SSE frame 的迭代器

    Parameters
    ----------
    events: Iterator[dict]

    Yields
    ------
    frame: str

    """
    for event in events:
        yield sse_frame(event)


# %% Routes
@app.get("/health")
def health():
    """
    存活檢查，順便驗證 DB 連得上
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
    finally:
        conn.close()
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    """
    對話入口，回傳 SSE 串流。

    **這個函式必須是 `def`（同步），不能是 `async def`**：Starlette 會把同步 generator
    丟到 threadpool 執行，同步的 psycopg3 連線跟同步的 Anthropic client 才能原樣運作；
    如果宣告成 `async def` 卻在裡面呼叫這些阻塞函式，會卡住整個 event loop，
    「串流」會變成等全部跑完才一次吐出來，表面上看起來是 SSE，實際上完全沒有串流效果。

    `persona` 只有在建立新對話（沒有帶 conversation_id）時才會用到；已存在的對話一律讀
    `conversations.persona`，不接受請求覆寫——不然同一個對話會有兩個可能不一致的 persona
    來源（schema 把 persona 定在對話上，不是定在每一次請求上）。

    Parameters
    ----------
    req: ChatRequest

    Returns
    -------
    response: StreamingResponse
        media_type="text/event-stream"

    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            if req.conversation_id:
                conversation = get_conversation(cur, req.conversation_id)
                if conversation is None:
                    raise HTTPException(status_code=404, detail=f"conversation {req.conversation_id} 不存在")
                conversation_id = req.conversation_id
            else:
                if req.persona not in VALID_PERSONAS:
                    raise HTTPException(status_code=400, detail=f"未知的 persona：{req.persona}")
                conversation_id = create_conversation(cur, persona=req.persona, user_key=req.user_key)
                conn.commit()
    finally:
        conn.close()

    return StreamingResponse(sse_frames(run_turn(conversation_id, req.text)), media_type="text/event-stream")


@app.get("/conversations/{conversation_id}")
def get_transcript(conversation_id: str):
    """
    回傳一個對話的完整 transcript（含 tool 列），demo/debug 時直接看這支最清楚

    Parameters
    ----------
    conversation_id: str

    Returns
    -------
    transcript: dict
        {"conversation": {...}, "messages": [...]}

    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            conversation = get_conversation(cur, conversation_id)
            if conversation is None:
                raise HTTPException(status_code=404, detail=f"conversation {conversation_id} 不存在")

            cur.execute(
                """
                SELECT seq, role, content, tool_name, tool_payload, standalone_query, run_id,
                       to_char(created_at, 'YYYY-MM-DD"T"HH24:MI:SS')
                FROM messages WHERE conversation_id = %s ORDER BY seq
                """,
                (conversation_id,),
            )
            messages = [
                {
                    "seq": seq,
                    "role": role,
                    "content": content,
                    "tool_name": tool_name,
                    "tool_payload": tool_payload,
                    "standalone_query": standalone_query,
                    "run_id": run_id,
                    "created_at": created_at,
                }
                for seq, role, content, tool_name, tool_payload, standalone_query, run_id, created_at in cur.fetchall()
            ]
    finally:
        conn.close()
    return {"conversation": conversation, "messages": messages}


if __name__ == "__main__":
    import uvicorn

    # 用 `python -m agent.server` 而不是 `uvicorn agent.server:app`：agent/ 是 namespace
    # package（沒有 __init__.py），`python -m` 才保證 repo root 在 sys.path 上，import 得到 agent.*
    uvicorn.run(app, host="127.0.0.1", port=8000)
