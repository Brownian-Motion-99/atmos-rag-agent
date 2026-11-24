# %% Packages
import re

# %% Global Variables
# 答案裡的引用標號。單次 RAG 與對話式 agent 共用同一條規則，差別只在編號是誰配的：
#   - 單次 RAG：編號 = context 區塊的順序（也就是檢索名次），程式組 context 時就定了
#   - 對話式 agent：編號由 CitationRegistry 配，跟著 post_id 走，跨多次工具呼叫、跨多輪對話都不變
_CITE_RE = re.compile(r"\[(\d+)\]")


# %% Parsing
def cited_indices(answer: str) -> set[int]:
    """
    抓出答案裡真的被引用到的標號。

    之所以要做這件事：C 臂拒答不了（A1 子系統永遠會回傳 k 篇，見 REPORT.md 第 5 節），
    所以「檢索到的」不等於「用到的」。只列出答案裡真的出現過的標號，離題問題才不會
    出現「老實說沒寫過」但下面又列了 5 篇不相關貼文的矛盾畫面。

    Parameters
    ----------
    answer: str
        模型產生的答案全文

    Returns
    -------
    indices: set[int]

    """
    return {int(n) for n in _CITE_RE.findall(answer)}


# %% Registry
class CitationRegistry:
    """
    對話式 agent 的引用編號登記簿。

    兩個設計重點：

    1. **編號跟著 post_id 走**。同一篇貼文不管在第幾次工具呼叫裡出現，拿到的都是同一個編號，
       所以模型在同一輪裡呼叫兩次 search_posts 時不會把同一篇貼文編成兩個號碼。

    2. **範圍是整段對話，不是單輪**。因為工具結果不會跨輪重播（見 agent/memory.py），
       如果每輪重新編號，使用者追問「第 2 篇再講詳細一點」時那個編號就失去意義了。
       代價是長對話會編到兩位數，可接受。
    """

    def __init__(self, initial: dict[str, dict] | None = None):
        """
        Parameters
        ----------
        initial: dict[str, dict] | None
            {post_id: {"cite": int, "date": str, "permalink": str}}，從上一輪的 assistant 訊息
            還原，讓編號跨輪延續；連 date/permalink 一起還原，是因為舊編號對應的貼文這輪
            不見得會被任何工具重新查到，若只還原編號會讓 to_payload() 在這輪結束時遺失它的 meta

        """
        initial = initial or {}
        self._cite_of: dict[str, int] = {post_id: meta["cite"] for post_id, meta in initial.items()}
        self._meta: dict[str, dict] = {
            post_id: {"date": meta["date"], "permalink": meta["permalink"]} for post_id, meta in initial.items()
        }
        self._next = max(self._cite_of.values(), default=0) + 1

    def register(self, post_id: str, date: str, permalink: str) -> int:
        """
        登記一篇貼文並取得它的引用編號；已經登記過的回傳原本的編號

        Parameters
        ----------
        post_id: str

        date: str
            YYYY-MM-DD

        permalink: str

        Returns
        -------
        cite: int

        """
        if post_id not in self._cite_of:
            self._cite_of[post_id] = self._next
            self._next += 1
        self._meta[post_id] = {"date": date, "permalink": permalink}
        return self._cite_of[post_id]

    def post_id_for(self, cite: int) -> str | None:
        """
        反查某個編號對應哪一篇貼文

        Parameters
        ----------
        cite: int

        Returns
        -------
        post_id: str | None

        """
        for post_id, n in self._cite_of.items():
            if n == cite:
                return post_id
        return None

    def cited(self, answer: str) -> list[dict]:
        """
        只回傳答案裡真的出現過 [n] 的來源，依編號排序。

        本輪沒有經手過的貼文（例如上一輪才登記、這輪完全沒再查）就算答案裡出現了它的編號，
        也沒有 date/permalink 可以附，這種情況只回傳編號與 post_id。

        Parameters
        ----------
        answer: str

        Returns
        -------
        citations: list[dict]
            [{"cite": int, "post_id": str, "date": str, "permalink": str}, ...]

        """
        used = cited_indices(answer)
        items = [
            {"cite": n, "post_id": post_id, **self._meta.get(post_id, {})}
            for post_id, n in self._cite_of.items()
            if n in used
        ]
        return sorted(items, key=lambda item: item["cite"])

    def to_payload(self) -> dict[str, dict]:
        """
        匯出完整登記簿（cite + date + permalink），存進 assistant 訊息的 tool_payload 讓
        下一輪可以原封不動還原（見 __init__ 為什麼連 meta 一起存）

        Returns
        -------
        payload: dict[str, dict]
            {post_id: {"cite": int, "date": str, "permalink": str}}

        """
        return {
            post_id: {"cite": n, **self._meta.get(post_id, {"date": None, "permalink": None})}
            for post_id, n in self._cite_of.items()
        }
