"""Phase 7 step 2: evaluate exact dense retrieval (recall@k) for Arm A vs Arm B1.

RUN:  uv run python scripts/eval_retrieval.py

Measures, across k in {1, 3, 5, 10, 20}:
  - doc_recall@k:      did top-k contain ANY chunk from the gold filing?
  - span_recall@k:     fraction of all 469 gold spans found whole in top-k
                       (also broken down by table spans vs prose spans)
  - question_recall@k: fraction of all 393 questions where ALL of its gold
                       spans were found in top-k (strict)
  - ceiling:           Phase 6 containment ceiling (the hard upper bound)

Every span match requires BOTH:
  1. chunk["source"] == gold file_name (no accidental cross-company matches)
  2. raglab.scoring.span_in(span, Haystack(chunk["text"])) is True
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document

from raglab.retrieve import DEFAULT_MODEL, load_index, load_questions
from raglab.scoring import Haystack, gold_rows, load_gold, score, span_in

ARMS = ("A_2400_ov360", "B1_3200_ov889")
KS = (1, 3, 5, 10, 20)
MAX_K = max(KS)
OUT_PATH = Path("data/scores/dense_qwen3_eval.json")


def eval_arm(arm: str, questions: list[dict], q_vecs, qa) -> dict:
    idx = load_index(arm)
    top_i, _ = idx.search(q_vecs, k=MAX_K)

    # Containment ceiling on the exact chunks in this index (hard upper bound).
    docs = [
        Document(
            page_content=c["text"],
            metadata={
                "source": c["source"],
                "page_index": c["page_index"],
                "chunk_index": c["chunk_index"],
            },
        )
        for c in idx.chunks
    ]
    ceil_df = score(docs)
    ceil_span = float(ceil_df["contained"].mean())
    ceil_table = float(ceil_df.loc[ceil_df["is_table"], "contained"].mean())
    ceil_prose = float(ceil_df.loc[~ceil_df["is_table"], "contained"].mean())
    ceil_q = float(ceil_df.groupby("qid")["contained"].all().mean())

    # First-hit ranks (1-based) within top-MAX_K for every question and span.
    doc_ranks: list[int | None] = []
    q_all_ranks: list[int | None] = []
    span_records: list[tuple[bool, int | None]] = []  # (is_table, first_rank)

    for qid, qrow in enumerate(qa.itertuples(index=False)):
        gold_src = qrow.file_name
        retrieved = [idx.chunks[int(ci)] for ci in top_i[qid]]

        # Document-level first hit rank
        d_rank = next(
            (r for r, c in enumerate(retrieved, 1) if c["source"] == gold_src),
            None,
        )
        doc_ranks.append(d_rank)

        # Build Haystacks only for top-MAX_K chunks from the gold filing
        gold_hits = [
            (r, Haystack(c["text"]))
            for r, c in enumerate(retrieved, 1)
            if c["source"] == gold_src
        ]

        q_span_ranks: list[int | None] = []
        for span in qrow.source_text:
            is_table = bool(gold_rows(span))
            s_rank = next(
                (r for r, hay in gold_hits if span_in(span, hay)),
                None,
            )
            span_records.append((is_table, s_rank))
            q_span_ranks.append(s_rank)

        # Question is solved at k iff EVERY one of its spans was hit by rank k
        q_all_ranks.append(None if any(r is None for r in q_span_ranks) else max(q_span_ranks))

    def rate(ranks: list[int | None], k: int) -> float:
        return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)

    table_ranks = [r for is_t, r in span_records if is_t]
    prose_ranks = [r for is_t, r in span_records if not is_t]
    all_span_ranks = [r for _, r in span_records]

    metrics = {}
    for k in KS:
        metrics[str(k)] = {
            "doc_recall": rate(doc_ranks, k),
            "span_recall": rate(all_span_ranks, k),
            "table_recall": rate(table_ranks, k),
            "prose_recall": rate(prose_ranks, k),
            "question_recall": rate(q_all_ranks, k),
        }

    return {
        "arm": arm,
        "chunks": len(idx.chunks),
        "ceiling": {
            "span": ceil_span,
            "table": ceil_table,
            "prose": ceil_prose,
            "question": ceil_q,
        },
        "recall_at_k": metrics,
    }


def print_table(results: list[dict]) -> None:
    for res in results:
        c = res["ceiling"]
        print(f"\n=== {res['arm']} ({res['chunks']:,} chunks) ===")
        print(f"{'k':>4}  {'doc':>7}  {'span':>7}  {'table':>7}  {'prose':>7}  {'question':>9}")
        print("-" * 52)
        for k in KS:
            m = res["recall_at_k"][str(k)]
            print(
                f"{k:>4}  {m['doc_recall']*100:6.1f}%  {m['span_recall']*100:6.1f}%  "
                f"{m['table_recall']*100:6.1f}%  {m['prose_recall']*100:6.1f}%  "
                f"{m['question_recall']*100:8.1f}%"
            )
        print("-" * 52)
        print(
            f"{'ceil':>4}  {'100.0%':>7}  {c['span']*100:6.1f}%  "
            f"{c['table']*100:6.1f}%  {c['prose']*100:6.1f}%  {c['question']*100:8.1f}%"
        )
        m20 = res["recall_at_k"]["20"]
        print(
            f"capture@20 (recall@20 / ceiling): "
            f"span={m20['span_recall']/c['span']*100:.1f}%  "
            f"question={m20['question_recall']/c['question']*100:.1f}%"
        )


def main() -> None:
    questions, q_vecs, qmeta = load_questions(DEFAULT_MODEL)
    qa = load_gold("finqa").reset_index(drop=True)

    # Contract check: row i of q.npy must be row i of qa.parquet
    assert len(qa) == len(questions), f"qa {len(qa)} != questions {len(questions)}"
    for i, q in enumerate(questions):
        assert qa.iloc[i]["file_name"] == q["file_name"], f"qid {i} file_name mismatch"
        assert qa.iloc[i]["question"] == q["question"], f"qid {i} question mismatch"

    results = [eval_arm(arm, questions, q_vecs, qa) for arm in ARMS]
    print_table(results)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"model": qmeta["model"], "arms": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
