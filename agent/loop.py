# %% Packages
import json
from collections.abc import Iterator

from anthropic import Anthropic

from agent.citations import CitationRegistry
from agent.memory import append_message, create_conversation, get_conversation, last_citation_map, load_history, touch
from agent.prompts import build_system_prompt
from agent.tools import execute_tool, tool_defs
from common.db import get_connection

client = Anthropic()  # 自動讀取 ANTHROPIC_API_KEY

# %% Global Variables
# 跟 agent/generate.py 一致（吃推理/組織能力的強模型）；B 臂選文仍用 haiku，那是
# arm_b_annotation.py 內部的事，不受這裡影響
AGENT_MODEL = "claude-sonnet-5"
MAX_ROUNDS = 4  # 最多 4 次 LLM 呼叫（執行工具 → 再決策算一輪）
MAX_TOOL_CALLS = 6  # 單輪對話的工具呼叫總上限，防止模型陷入重複呼叫
# 2000 實測不夠用：作者模式「先報覆蓋度（列出好幾篇的日期）再擬一篇新稿」這種複合請求
# 會在長度耗盡時硬生生斷句（例如斷在「…放在一」），調高到 4096 留足夠的餘裕
MAX_TOKENS = 4096

TOOL_LABELS_BEGIN = {
    "search_posts": "正在檢索…",
    "get_post_detail": "正在取出貼文細節…",
    "get_related_posts": "正在找相關貼文…",
    "draft_post": "正在整理寫作素材…",
}


# %% Status labels
def label_call(name: str, tool_input: dict) -> str:
    """
    工具參數解析完之後的狀態文字（比 TOOL_LABELS_BEGIN 更具體，因為帶了參數）

    Parameters
    ----------
    name: str

    tool_input: dict

    Returns
    -------
    label: str

    """
    if name == "search_posts":
        return f"正在檢索「{tool_input.get('query', '')}」…"
    if name == "get_post_detail":
        return f"正在取出 {tool_input.get('post_id', '')} 的細節…"
    if name == "get_related_posts":
        return f"正在找 {tool_input.get('post_id', '')} 的相關貼文…"
    if name == "draft_post":
        return f"正在整理「{tool_input.get('topic', '')}」的寫作素材…"
    return f"正在呼叫 {name}…"


def label_result(name: str, payload: dict) -> str:
    """
    工具結果回來之後的狀態文字

    Parameters
    ----------
    name: str

    payload: dict

    Returns
    -------
    label: str

    """
    if "error" in payload:
        return payload["error"]
    if name == "search_posts":
        n = len(payload.get("results", []))
        return f"找到 {n} 篇" if n else "沒有找到相關貼文"
    if name == "get_post_detail":
        n_papers = len(payload.get("cited_papers", []))
        n_images = len(payload.get("images", []))
        return f"取得 {n_papers} 篇引用論文、{n_images} 張圖"
    if name == "get_related_posts":
        n = len(payload.get("related", []))
        return f"找到 {n} 篇相關貼文" if n else "沒有找到相關貼文"
    if name == "draft_post":
        n = len(payload.get("already_written", []))
        return f"找到 {n} 篇可參考的既有貼文"
    return "完成"


# %% Main loop
def run_turn(conversation_id: str, user_text: str) -> Iterator[dict]:
    """
    Agent 的決策迴圈：LLM 看歷史+工具決定下一步 → 需要就執行工具、把結果餵回去 → 重複，
    直到產生最終答案。過程中每一步都 yield 一個事件，供 CLI 直接印、或 FastAPI 轉成 SSE。

    一輪一條連線用於落地對話（tool 執行各自開自己的連線，跟專案裡其他模組的慣例一致），
    每寫一列就 commit，不把整輪包成單一交易——LLM 一輪要跑幾十秒，長交易會把連線跟
    conversation 列的鎖整段佔住，中途斷線也會把已經做過的工具呼叫軌跡一起弄丟。

    Parameters
    ----------
    conversation_id: str
        agent.memory.create_conversation() 建立的對話 id

    user_text: str
        使用者這一輪的原始發話

    Yields
    ------
    event: dict
        {"type": "start"|"tool_begin"|"tool_call"|"tool_result"|"token"|"notice"|"citations"|"done"|"error", ...}

    """
    conn = get_connection()
    cur = conn.cursor()
    try:
        conversation = get_conversation(cur, conversation_id)
        if conversation is None:
            yield {"type": "error", "message": f"conversation {conversation_id} 不存在"}
            return
        persona = conversation["persona"]

        system_prompt = build_system_prompt(persona)
        tools = tool_defs(persona)
        registry = CitationRegistry(initial=last_citation_map(cur, conversation_id))

        history = load_history(cur, conversation_id)
        messages = history + [{"role": "user", "content": user_text}]

        append_message(cur, conversation_id, "user", content=user_text)
        conn.commit()

        yield {"type": "start", "conversation_id": conversation_id, "persona": persona}

        answer_parts: list[str] = []
        n_tool_calls = 0
        rounds_used = 0

        try:
            for round_i in range(MAX_ROUNDS):
                rounds_used = round_i + 1
                forced_final = round_i == MAX_ROUNDS - 1 or n_tool_calls >= MAX_TOOL_CALLS

                stream_kwargs = {"tools": tools}
                if forced_final:
                    stream_kwargs["tool_choice"] = {"type": "none"}
                    yield {"type": "notice", "text": "工具呼叫已達上限，接下來直接根據目前資訊作答"}

                with client.messages.stream(
                    model=AGENT_MODEL,
                    max_tokens=MAX_TOKENS,
                    system=system_prompt,
                    messages=messages,
                    **stream_kwargs,
                ) as stream:
                    for event in stream:
                        # 平行工具呼叫時一則 assistant 訊息可能帶多個 tool_use block，
                        # content_block_start 只給得到工具名稱，參數要等 get_final_message() 才完整
                        if event.type == "content_block_start" and event.content_block.type == "tool_use":
                            yield {
                                "type": "tool_begin",
                                "tool": event.content_block.name,
                                "label": TOOL_LABELS_BEGIN.get(event.content_block.name, "正在使用工具…"),
                            }
                        # 只轉送文字 delta，thinking_delta 不可以當答案 token 流給使用者
                        elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                            answer_parts.append(event.delta.text)
                            yield {"type": "token", "text": event.delta.text}
                    final = stream.get_final_message()

                # 原封不動 append 回去，不可以自己重組成純文字訊息——
                # Sonnet 5 預設會有 thinking block，同一輪內必須原樣回送
                messages.append({"role": "assistant", "content": final.content})

                if final.stop_reason != "tool_use":
                    break

                tool_use_blocks = [b for b in final.content if b.type == "tool_use"]
                tool_results = []
                for block in tool_use_blocks:
                    yield {"type": "tool_call", "tool": block.name, "input": block.input, "label": label_call(block.name, block.input)}

                    payload, meta = execute_tool(block.name, block.input, registry)
                    n_tool_calls += 1

                    append_message(
                        cur,
                        conversation_id,
                        "tool",
                        content=label_result(block.name, payload),
                        tool_name=block.name,
                        tool_payload={"input": block.input, "output": payload, "user_text": user_text},
                        standalone_query=meta.get("standalone_query"),
                        run_id=meta.get("run_id"),
                    )
                    conn.commit()

                    yield {"type": "tool_result", "tool": block.name, "label": label_result(block.name, payload)}

                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(payload, ensure_ascii=False)}
                    )

                # 所有 tool_result 要放進同一則 user 訊息，拆開會讓模型學會不要平行呼叫
                messages.append({"role": "user", "content": tool_results})
        finally:
            # 串流中途被打斷（呼叫端提早收工、連線斷掉）也要留下部分答案，
            # 不然下次 load_history() 會看到連續兩則 user 訊息、模型會重答舊問題
            answer = "".join(answer_parts)
            citations = registry.cited(answer)
            append_message(
                cur,
                conversation_id,
                "assistant",
                content=answer,
                tool_payload={"citations": registry.to_payload(), "rounds": rounds_used},
            )
            touch(cur, conversation_id)
            conn.commit()

        yield {"type": "citations", "items": citations}
        yield {"type": "done", "rounds": rounds_used, "tool_calls": n_tool_calls}
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    import sys

    persona = "reader"
    args = sys.argv[1:]
    if args and args[0] in ("reader", "author"):
        persona, *args = args

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cid = create_conversation(cur, persona=persona)
            conn.commit()
    finally:
        conn.close()
    print(f"（新對話 {cid}，persona={persona}）\n")

    queries = args if args else ["什麼是 WTG 近似？"]
    for query in queries:
        print(f">>> {query}")
        for event in run_turn(cid, query):
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
            elif event["type"] in ("tool_begin", "tool_call", "tool_result", "notice"):
                print(f"\n[{event['type']}] {event.get('label', event.get('text', ''))}")
            elif event["type"] == "citations":
                if event["items"]:
                    print("\n\n引用來源：")
                    for c in event["items"]:
                        print(f"  [{c['cite']}] {c.get('date', '?')} {c.get('permalink', '')}")
            elif event["type"] == "done":
                print(f"\n（完成，{event['rounds']} 輪、{event['tool_calls']} 次工具呼叫）")
            elif event["type"] == "error":
                print(f"\n[error] {event['message']}")
        print("\n" + "=" * 60)
