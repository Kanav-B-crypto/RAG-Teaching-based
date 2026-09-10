"""
evaluate.py — Measure retrieval accuracy against the eval set.

For every question in eval/eval_set.json it runs the retriever and checks
whether a returned chunk covers the known answer location:

  hit = same video AND the chunk covers at least half of the answer's
        time range (so a neighbouring chunk that only shares a few
        seconds of overlap doesn't count)

Metrics (higher is better):
  Hit@1   answer is the #1 result
  Hit@3   answer is in the top 3
  Hit@5   answer is in the top 5 - what the LLM actually receives
  MRR     average of 1/rank of the first correct chunk (1st = 1, 2nd =
          0.5, 3rd = 0.33, not found in top 10 = 0)
  Video@5 the right VIDEO appears in the top 5 (looser check)

It runs the whole set once per keyword weight, so you can see whether the
title-keyword bonus helps (weight 0 = pure vector search).

Input :  eval/eval_set.json   (from make_eval_set.py, reviewed by you)
Output:  printed report + eval/last_results.json (per-question detail)

Run:  python evaluate.py
"""

import json
from pathlib import Path

from retrieve import KEYWORD_WEIGHT, Retriever, mmss

EVAL_FILE = Path("eval/eval_set.json")
RESULTS_FILE = Path("eval/last_results.json")

WEIGHTS = [0.0, 0.15, 0.3]      # keyword weights to compare
K = 10                          # how deep to look when computing MRR
MIN_COVERAGE = 0.5              # share of the answer range a chunk must cover


def to_seconds(t):
    """Accept 250, 250.0, "4:10" or "1:04:10"."""
    if isinstance(t, (int, float)):
        return float(t)
    seconds = 0.0
    for part in str(t).strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def load_eval_set(retriever):
    video_by_day = {day: vid for vid, day in retriever.days.items()}
    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))

    clean = []
    for it in items:
        qid = it.get("id", "?")
        if it["day"] not in video_by_day:
            raise ValueError(f"{qid}: no video for day {it['day']}")
        start, end = to_seconds(it["start"]), to_seconds(it["end"])
        if end <= start:
            raise ValueError(f"{qid}: end {it['end']} is not after "
                             f"start {it['start']}")
        clean.append({**it, "video_id": video_by_day[it["day"]],
                      "start_s": start, "end_s": end})
    return clean


def first_hit_rank(results, item):
    span = item["end_s"] - item["start_s"]
    for rank, r in enumerate(results, 1):
        m = r["metadata"]
        if m["video_id"] != item["video_id"]:
            continue
        overlap = min(item["end_s"], m["end"]) - max(item["start_s"], m["start"])
        if overlap / span >= MIN_COVERAGE:
            return rank
    return None


def first_video_rank(results, item):
    for rank, r in enumerate(results, 1):
        if r["metadata"]["video_id"] == item["video_id"]:
            return rank
    return None


def run(retriever, items, weight):
    rows = []
    for it in items:
        results = retriever.search(it["question"], k=K,
                                   keyword_weight=weight)
        rows.append({
            "id": it.get("id"),
            "question": it["question"],
            "source": it.get("source", "manual"),
            "expected": f"Day {it['day']} {mmss(it['start_s'])}-"
                        f"{mmss(it['end_s'])}",
            "rank": first_hit_rank(results, it),
            "video_rank": first_video_rank(results, it),
            "top3": [f"Day {r['metadata']['day']} "
                     f"{mmss(r['metadata']['start'])}-"
                     f"{mmss(r['metadata']['end'])}" for r in results[:3]],
        })
    return rows


def metrics(rows):
    n = len(rows)
    hit = lambda k: sum(1 for r in rows if r["rank"] and r["rank"] <= k) / n
    return {
        "n": n,
        "hit@1": hit(1),
        "hit@3": hit(3),
        "hit@5": hit(5),
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        "video@5": sum(1 for r in rows
                       if r["video_rank"] and r["video_rank"] <= 5) / n,
    }


def print_table(title, table):
    print(title)
    print(f"  {'':<22}{'Hit@1':>7}{'Hit@3':>7}{'Hit@5':>7}"
          f"{'MRR':>7}{'Video@5':>9}")
    for label, m in table:
        print(f"  {label:<22}{m['hit@1']:>7.0%}{m['hit@3']:>7.0%}"
              f"{m['hit@5']:>7.0%}{m['mrr']:>7.2f}{m['video@5']:>9.0%}")
    print()


if __name__ == "__main__":
    retriever = Retriever()
    items = load_eval_set(retriever)
    counts = {}
    for it in items:
        src = it.get("source", "manual")
        counts[src] = counts.get(src, 0) + 1
    sources = sorted(counts)
    summary = ", ".join(f"{s}: {counts[s]}" for s in sources)
    print(f"Eval set: {len(items)} questions ({summary})\n")

    all_rows = {w: run(retriever, items, w) for w in WEIGHTS}

    print_table("All questions", [
        (f"keyword weight {w:.2f}" + (" *" if w == KEYWORD_WEIGHT else ""),
         metrics(rows)) for w, rows in all_rows.items()])

    if len(sources) > 1:            # generated vs your own questions
        current = all_rows.get(KEYWORD_WEIGHT, all_rows[WEIGHTS[0]])
        print_table("By question source (current weight)", [
            (f"{s} (n={sum(1 for r in current if r['source'] == s)})",
             metrics([r for r in current if r["source"] == s]))
            for s in sources])

    print("* = weight currently set in retrieve.py\n")

    rows = all_rows.get(KEYWORD_WEIGHT, all_rows[WEIGHTS[0]])
    misses = [r for r in rows if not r["rank"] or r["rank"] > 5]
    print(f"--- misses at current weight ({len(misses)}): answer not in "
          f"the top 5 ---")
    for r in misses:
        where = f"rank {r['rank']}" if r["rank"] else f"not in top {K}"
        print(f"{r['id']}: {r['question']}")
        print(f"   expected {r['expected']}   ({where})")
        print(f"   got      {' | '.join(r['top3'])}")

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print(f"\nPer-question detail saved to {RESULTS_FILE}")