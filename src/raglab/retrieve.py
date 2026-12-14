"""Exact brute-force dense vector retriever over sharded .npy indexes.

Why exact search instead of FAISS / HNSW / OpenSearch right now:
  ANN indexes intentionally trade recall for speed. Measuring recall@k on an
  ANN index mixes parser/chunking quality with ANN approximation loss into one
  unseparable number. Exact brute-force establishes the true ceiling first.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_MODEL = "Qwen3-Embedding-0.6B"


@dataclass
class VectorIndex:
    """In-memory exact index for one arm: aligned chunks + float32 unit vectors."""

    arm: str
    model_slug: str
    meta: dict
    chunks: list[dict]
    vectors: np.ndarray  # shape (N, dims), float32, L2-normalized

    def search(self, queries: np.ndarray, k: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Exact top-k cosine similarity search for one or many query vectors."""
        return search(self.vectors, queries, k)


def load_index(
    arm: str,
    model_slug: str = DEFAULT_MODEL,
    data_dir: Path = DATA_DIR,
) -> VectorIndex:
    """Load an arm's chunks and sharded vectors, enforcing the meta.json contract."""
    vec_dir = data_dir / "vectors" / arm / model_slug
    chunk_path = data_dir / "chunks" / f"{arm}.jsonl.gz"

    meta = json.loads((vec_dir / "meta.json").read_text(encoding="utf-8"))
    if not meta.get("normalize"):
        raise ValueError(
            f"{arm}: meta.json has normalize={meta.get('normalize')!r}; "
            "dot product equals cosine similarity only for unit vectors"
        )

    # Load shards by explicit index 0..shards-1 rather than globbing: a missing
    # shard must crash here instead of silently shifting every row index after it.
    n_shards = int(meta["shards"])
    shards = []
    for s in range(n_shards):
        p = vec_dir / f"shard-{s:05d}.npy"
        if not p.exists():
            raise FileNotFoundError(f"missing shard {p} (meta.json expects {n_shards})")
        shards.append(np.load(p))

    # Cast fp16 -> fp32 once at load time: on CPU, fp16 matmul is both slower
    # (no native AVX fp16 path) and loses accumulation precision over 1024 dims.
    vectors = np.concatenate(shards, axis=0).astype(np.float32)

    with gzip.open(chunk_path, "rt", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    expected = (int(meta["chunks"]), int(meta["dims"]))
    if vectors.shape != expected:
        raise ValueError(f"{arm}: vector shape {vectors.shape} != meta.json {expected}")
    if len(chunks) != expected[0]:
        raise ValueError(f"{arm}: {len(chunks)} chunks != {expected[0]} vectors")
    if any(c.get("i") != idx for idx, c in enumerate(chunks)):
        raise ValueError(f"{arm}: chunk 'i' field is out of sync with line position")

    return VectorIndex(
        arm=arm,
        model_slug=model_slug,
        meta=meta,
        chunks=chunks,
        vectors=vectors,
    )


def load_questions(
    model_slug: str = DEFAULT_MODEL,
    data_dir: Path = DATA_DIR,
) -> tuple[list[dict], np.ndarray, dict]:
    """Load the 393 FinQA questions and their pre-computed query vectors."""
    q_dir = data_dir / "vectors" / "questions" / model_slug
    meta = json.loads((q_dir / "meta.json").read_text(encoding="utf-8"))
    q_vecs = np.load(q_dir / "q.npy").astype(np.float32)

    q_path = data_dir / "questions" / "finqa.jsonl"
    with q_path.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    expected = (int(meta["questions"]), int(meta["dims"]))
    if q_vecs.shape != expected:
        raise ValueError(f"q.npy shape {q_vecs.shape} != meta.json {expected}")
    if [q["qid"] for q in questions] != list(range(len(questions))):
        raise ValueError("questions/finqa.jsonl qids must be 0..n-1 in order")

    return questions, q_vecs, meta


def search(
    vectors: np.ndarray,
    queries: np.ndarray,
    k: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k dot-product (= cosine on unit vectors) search.

    Args:
        vectors: (N, D) float32 unit-normalized corpus matrix.
        queries: (Q, D) or (D,) float32 unit-normalized query vector(s).
        k: number of top chunks to return per query.

    Returns:
        (indices, scores), each shape (Q, k) sorted by descending score.
    """
    squeeze = queries.ndim == 1
    q = queries[None, :] if squeeze else queries
    if q.shape[1] != vectors.shape[1]:
        raise ValueError(f"dim mismatch: queries {q.shape[1]} != vectors {vectors.shape[1]}")
    k = min(k, vectors.shape[0])

    # One BLAS matmul: scores[i, j] = cosine similarity between query i and chunk j
    scores = q @ vectors.T

    # O(N) partial selection of top-k (negated because argpartition finds smallest),
    # then exact descending sort of only the k winners.
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part_scores = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-part_scores, axis=1)

    top_idx = np.take_along_axis(part, order, axis=1)
    top_scores = np.take_along_axis(part_scores, order, axis=1)

    if squeeze:
        return top_idx[0], top_scores[0]
    return top_idx, top_scores
