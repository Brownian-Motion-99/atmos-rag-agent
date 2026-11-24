# %% Packages
import argparse
import json
import sys

import httpx

# %% Global Variables
# 刻意不 import 任何 agent.* 模組——這支 CLI 只透過 HTTP 跟 agent/server.py 溝通，
# 目的是拿它來證明「HTTP 契約真的可用」，而不是繞過網路直接呼叫 Python 函式
DIM = "\033[2m"
RESET = "\033[0m"

TOOL_EVENT_TYPES = ("tool_begin", "tool_call", "tool_result", "notice")


# %% SSE parsing
def parse_sse(response: httpx.Response):
    """
    把 httpx 的串流回應逐行解析成 (event_type, data) pair。
    SSE frame 格式是「event: X\\ndata: Y\\n\\n」，用空行當 frame 的結束符號。

    Parameters
    ----------
    response: httpx.Response
        httpx.stream() 回傳的 response（要在 `with` 區塊內傳進來，連線還開著）

    Yields
    ------
    event_type: str
    data: str
        JSON 字串，還沒解析

    """
    event_type = None
    data_lines: list[str] = []
    for line in response.iter_lines():
        if line == "":
            if event_type is not None:
                yield event_type, "\n".join(data_lines)
            event_type, data_lines = None, []
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].strip())


# %% Main
def main():
    parser = argparse.ArgumentParser(description="atmos-rag-agent 的命令列 client")
    parser.add_argument("--persona", default="reader", choices=["reader", "author"])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    conversation_id = None
    print(f"（連線到 {args.url}，persona={args.persona}；Ctrl+C 離開）\n")

    try:
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text:
                continue

            payload = {"text": text, "persona": args.persona}
            if conversation_id:
                payload["conversation_id"] = conversation_id

            try:
                with httpx.stream("POST", f"{args.url}/chat", json=payload, timeout=120.0) as response:
                    response.raise_for_status()
                    for event_type, data in parse_sse(response):
                        if not data:
                            continue
                        event = json.loads(data)

                        if event_type == "start":
                            conversation_id = event["conversation_id"]
                        elif event_type == "token":
                            print(event["text"], end="", flush=True)
                        elif event_type in TOOL_EVENT_TYPES:
                            label = event.get("label", event.get("text", ""))
                            print(f"{DIM}[{event_type}] {label}{RESET}")
                        elif event_type == "citations":
                            if event["items"]:
                                print("\n\n引用來源：")
                                for c in event["items"]:
                                    print(f"  [{c['cite']}] {c.get('date', '?')} {c.get('permalink', '')}")
                        elif event_type == "done":
                            print(f"\n{DIM}（完成，{event['rounds']} 輪、{event['tool_calls']} 次工具呼叫）{RESET}")
                        elif event_type == "error":
                            print(f"\n[error] {event['message']}")
            except httpx.HTTPStatusError as e:
                print(f"[HTTP {e.response.status_code}] {e.response.text}")
            print()
    except KeyboardInterrupt:
        print("\n再見")
        sys.exit(0)


if __name__ == "__main__":
    main()
