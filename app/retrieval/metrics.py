from __future__ import annotations

from math import log2
from typing import Dict, Iterable, List, Sequence, Set


def recall_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    top_k = list(retrieved_doc_ids[:k])
    hits = len(set(top_k).intersection(relevant_doc_ids))
    return hits / len(relevant_doc_ids)


def hit_rate_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    top_k = set(retrieved_doc_ids[:k])
    return 1.0 if top_k.intersection(relevant_doc_ids) else 0.0


def reciprocal_rank(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def dcg_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        rel = 1.0 if doc_id in relevant_doc_ids else 0.0
        if rel > 0:
            dcg += rel / log2(i + 1)
    return dcg


def ndcg_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int) -> float:
    ideal_hits = min(len(relevant_doc_ids), k)
    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0

    dcg = dcg_at_k(retrieved_doc_ids, relevant_doc_ids, k)
    return dcg / idcg


def mean_metric(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0