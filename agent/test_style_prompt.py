# %% Packages
from pathlib import Path

from agent.generate import generate_answer

# %% Global Variables
# 三組問題直接取自 ~/Sideprojects/rag/api-brownian-motion/testing/strategies.ipynb，
# 用來比對風格 prompt（agent/generate.py 的 SYSTEM_PROMPT）套用到現在的 RAG 生成管線後，
# 在不同相關程度的問題上表現如何；分類對應到 eval_questions.coverage 的
# on_topic / partial / off_topic 三分法，但這組問題獨立於黃金測試集之外，可以拿來交叉驗證
QUESTION_SETS = {
    "profession-related（高度相關，對應 on_topic）": [
        "MJO 傳播到印度洋跟太平洋的時候，行為會有什麼不一樣？",
        "你覺得現在的 GCM 為什麼普遍抓不好 MJO 的傳播速度？",
        "Rossby wave 跟 Kelvin wave 在赤道附近的行為差在哪裡？",
        "斜壓不穩定跟正壓不穩定，實際上在解讀天氣系統的時候要怎麼分辨？",
        "土壤濕度的異常真的會回饋到之後的降水嗎？這個機制大概是怎麼運作的？",
        "陸氣交互作用在季節預報裡，實際上能提供多少額外的可預報度？",
        "GCM 裡面的參數化方案，為什麼常常是誤差的主要來源？",
        "提高模式解析度，對改善 MJO 模擬到底有沒有幫助，還是效益已經到頂了？",
    ],
    "partly-related（部分相關，對應 partial）": [
        "平常做研究的時候，一天大概都在幹嘛？",
        "發現自己算出來的結果怪怪的時候，你都怎麼抓問題？",
        "如果要跟完全不懂氣候的人解釋聖嬰現象，你會怎麼講？",
        "一般人常常誤會的氣候科學觀念，有哪些你聽了會很想糾正？",
        "學生最常在作業或考試裡犯的錯誤，通常是哪一類？",
        "帶學生做數值方法相關的作業時，你覺得最難教會的觀念是什麼？",
    ],
    "profession-unrelated（完全不相關，對應 off_topic）": [
        "聽說台積電有些缺爛到大家搶著跑，你有推薦不要踩的雷嗎？",
        "半導體業裡面，什麼樣的職缺一看就是坑，怎麼從面試看出來？",
        "打野節奏抓不到的時候，是心態問題還是意識問題？",
        "中路被單殺之後心態要怎麼調整，才不會一路連跪？",
        "新竹人騎貢丸上班到底是真的還是都市傳說？",
        "貢丸當交通工具的話，你覺得最大的優點是續航力還是靈活度？",
    ],
}

# 寫到 _raw，不要直接覆寫 style_prompt_test.md——那份是連統計/觀察章節一起的人工整理報告，
# 重跑這支腳本只會重新產生逐題問答的原始 transcript，不應該把手工寫的分析段落一起洗掉
OUTPUT_PATH = Path(__file__).parent / "style_prompt_test_raw.md"


# %% Main
def run_set(set_name: str, questions: list[str]) -> list[str]:
    """
    把一組問題逐題跑過 generate_answer()，組成這組的 markdown 區塊

    Parameters
    ----------
    set_name: str
        問題組的標題（含 coverage 對應說明）

    questions: list[str]

    Returns
    -------
    lines: list[str]
        這組的 markdown 內容，逐行

    """
    lines = [f"## {set_name}\n"]
    for q in questions:
        print(f"[{set_name}] {q}")
        result = generate_answer(q)
        lines.append(f"### 問題：{q}\n")
        lines.append(f"{result['answer']}\n")
        if result["citations"]:
            cite_text = "、".join(f"[{c['rank']}] {c['date']}" for c in result["citations"])
            lines.append(f"> 引用：{cite_text}\n")
        else:
            lines.append("> 引用：（無，拒答或沒有被引用的檢索結果）\n")
    return lines


def main():
    out = [
        "# 風格 Prompt 套用測試\n",
        "把 `~/Sideprojects/rag/api-brownian-motion/testing/strategies.ipynb` 測出來效果最佳的"
        "風格模仿 prompt 套用到現在的生成管線（C 臂檢索 + `claude-sonnet-5` 生成）後，"
        "比照該 notebook 原本的三組測試問題跑一次，記錄結果（原始 transcript，統計與討論見"
        "手工整理的 `agent/style_prompt_test.md`）。\n",
        "執行方式：`python -m agent.test_style_prompt`，會覆寫 `agent/style_prompt_test_raw.md`。\n",
        "---\n",
    ]
    for set_name, questions in QUESTION_SETS.items():
        out.extend(run_set(set_name, questions))
        out.append("---\n")

    OUTPUT_PATH.write_text("\n".join(out), encoding="utf-8")
    print(f"已寫入 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
