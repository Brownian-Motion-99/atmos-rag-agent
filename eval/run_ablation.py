# %% Packages
import math

from common.db import get_connection
from retrieval.arm_a_dense import retrieve as retrieve_a
from retrieval.arm_b_annotation import retrieve as retrieve_b
from retrieval.arm_c_hybrid import retrieve as retrieve_c

# %% Global Variables
ARMS = ("A0", "A1", "B", "C")
K = 10  # 拉夠多候選才有得算 recall/nDCG，golden 集最大也才 5 筆


# %% Running
def fetch_questions(cur) -> list[tuple[int, str, str, str]]:
    """
    (id, question, qtype, coverage)，依 id 排序
    """
    cur.execute("SELECT id, question, qtype, coverage FROM eval_questions ORDER BY id")
    return cur.fetchall()


def run_arm(cur, arm: str, question: str, qid: int) -> int:
    """
    呼叫對應臂的 retrieve()，執行完直接查剛寫入的 run_id
    （四個臂的 retrieve() 都只回傳結果 list，不回傳 run_id，但同一支腳本序列執行、
    不會有併發寫入，查 MAX(id) 絕對對應到剛剛那次呼叫）

    Parameters
    ----------
    cur: psycopg.Cursor object

    arm: str
        'A0' / 'A1' / 'B' / 'C'

    question: str

    qid: int
        eval_questions.id

    Returns
    -------
    run_id: int

    """
    if arm in ("A0", "A1"):
        retrieve_a(question, arm=arm, k=K, question_id=qid)
    elif arm == "B":
        retrieve_b(question, k=K, question_id=qid)
    elif arm == "C":
        retrieve_c(question, k=K, sub_k=K, question_id=qid)
    else:
        raise ValueError(arm)

    cur.execute(
        "SELECT id FROM retrieval_runs WHERE arm = %s AND question_id = %s ORDER BY id DESC LIMIT 1",
        (arm, qid),
    )
    return cur.fetchone()[0]


def run_all(questions: list[tuple[int, str, str, str]]) -> dict[tuple[int, str], int]:
    """
    把 30 題 × 4 臂都跑過一次，回傳 {(question_id, arm): run_id}

    Parameters
    ----------
    questions: list[tuple[int, str, str, str]]
        fetch_questions() 的回傳值

    Returns
    -------
    run_ids: dict[tuple[int, str], int]

    """
    run_ids: dict[tuple[int, str], int] = {}
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            for qid, question, qtype, coverage in questions:
                for arm in ARMS:
                    run_id = run_arm(cur, arm, question, qid)
                    conn.commit()
                    run_ids[(qid, arm)] = run_id
                print(f"  Q{qid} [{qtype}/{coverage}] 完成四臂")
    finally:
        conn.close()
    return run_ids


# %% Metrics
def fetch_golden(cur, qid: int) -> dict[str, int]:
    """
    {post_id: relevance}
    """
    cur.execute("SELECT post_id, relevance FROM eval_golden WHERE question_id = %s", (qid,))
    return dict(cur.fetchall())


def fetch_hits(cur, run_id: int) -> list[str]:
    """
    依 rank 排序的 post_id list
    """
    cur.execute("SELECT post_id FROM retrieval_hits WHERE run_id = %s ORDER BY rank", (run_id,))
    return [row[0] for row in cur.fetchall()]


def dcg(relevances: list[int]) -> float:
    return sum(rel / math.log2(i + 1) for i, rel in enumerate(relevances, start=1) if rel > 0)


def compute_metrics(hits: list[str], golden: dict[str, int]) -> dict:
    """
    golden 為空（4 題故意的空集合）時 recall/ndcg 回傳 None，
    改記錄「這個臂有沒有老實回傳空集合」（honesty，只有 B/C 可能做到）

    Parameters
    ----------
    hits: list[str]
        run_arm() 那次呼叫的檢索結果（依 rank 排序的 post_id）

    golden: dict[str, int]
        fetch_golden() 的回傳值

    Returns
    -------
    metrics: dict
        {"recall": float|None, "ndcg": float|None, "n_hits": int, "n_golden": int}

    """
    if not golden:
        return {"recall": None, "ndcg": None, "n_hits": len(hits), "n_golden": 0}

    hit_relevances = [golden.get(p, 0) for p in hits]
    n_relevant_hit = sum(1 for r in hit_relevances if r > 0)
    recall = n_relevant_hit / len(golden)

    ideal = sorted(golden.values(), reverse=True)[: len(hits)] if hits else sorted(golden.values(), reverse=True)
    idcg = dcg(ideal)
    ndcg = dcg(hit_relevances) / idcg if idcg > 0 else None

    return {"recall": recall, "ndcg": ndcg, "n_hits": len(hits), "n_golden": len(golden)}


def collect_metrics(cur, questions, run_ids) -> list[dict]:
    """
    每個 (question, arm) 組合算一次 metrics，攤平成一個 list 方便後面彙總
    """
    rows = []
    for qid, question, qtype, coverage in questions:
        golden = fetch_golden(cur, qid)
        for arm in ARMS:
            hits = fetch_hits(cur, run_ids[(qid, arm)])
            m = compute_metrics(hits, golden)
            rows.append({"qid": qid, "qtype": qtype, "coverage": coverage, "arm": arm, **m})
    return rows


# %% Aggregation / Report
def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def print_report(rows: list[dict]):
    scored = [r for r in rows if r["n_golden"] > 0]
    empty = [r for r in rows if r["n_golden"] == 0]

    print("\n=== 整體（26 題有 golden 的平均） ===")
    print(f"{'arm':<4} {'recall@10':<12} {'nDCG@10':<10} {'n':<4}")
    for arm in ARMS:
        arm_rows = [r for r in scored if r["arm"] == arm]
        print(f"{arm:<4} {mean([r['recall'] for r in arm_rows]):<12.3f} "
              f"{mean([r['ndcg'] for r in arm_rows]):<10.3f} {len(arm_rows):<4}")

    print("\n=== 依 qtype 拆解（recall@10 / nDCG@10） ===")
    qtypes = sorted({r["qtype"] for r in scored})
    header = f"{'qtype':<12}" + "".join(f"{arm:>18}" for arm in ARMS)
    print(header)
    for qtype in qtypes:
        line = f"{qtype:<12}"
        for arm in ARMS:
            sub = [r for r in scored if r["qtype"] == qtype and r["arm"] == arm]
            r_mean, n_mean = mean([r["recall"] for r in sub]), mean([r["ndcg"] for r in sub])
            line += f"{r_mean:>8.2f}/{n_mean:<8.2f}"
        print(line)

    print("\n=== 依 coverage 拆解（recall@10 / nDCG@10） ===")
    coverages = sorted({r["coverage"] for r in scored})
    print(header)
    for coverage in coverages:
        line = f"{coverage:<12}"
        for arm in ARMS:
            sub = [r for r in scored if r["coverage"] == coverage and r["arm"] == arm]
            if not sub:
                line += f"{'--':>8}/{'--':<8}  "
                continue
            r_mean, n_mean = mean([r["recall"] for r in sub]), mean([r["ndcg"] for r in sub])
            line += f"{r_mean:>8.2f}/{n_mean:<8.2f}"
        print(line)

    print("\n=== 空集合題（golden 0 筆，測試「誠實回答不知道」） ===")
    print(f"{'qid':<5}{'arm':<4}  n_hits")
    for r in sorted(empty, key=lambda r: (r["qid"], r["arm"])):
        print(f"{r['qid']:<5}{r['arm']:<4}  {r['n_hits']}")


# %% Main
def main():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            questions = fetch_questions(cur)
    finally:
        conn.close()

    print(f"共 {len(questions)} 題，開始跑 {len(ARMS)} 臂...")
    run_ids = run_all(questions)

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            rows = collect_metrics(cur, questions, run_ids)
    finally:
        conn.close()

    print_report(rows)
    return rows


if __name__ == "__main__":
    main()
