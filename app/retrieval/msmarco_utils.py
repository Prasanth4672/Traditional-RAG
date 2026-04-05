from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

from app.core.models import CorpusDocument, QrelItem, QueryItem


def build_qrels_lookup(qrels: List[QrelItem]) -> Dict[str, List[QrelItem]]:
    grouped: Dict[str, List[QrelItem]] = {}
    for item in qrels:
        grouped.setdefault(item.query_id, []).append(item)
    return grouped


def build_positive_doc_lookup(qrels: List[QrelItem]) -> Dict[str, Set[str]]:
    lookup: Dict[str, Set[str]] = {}
    for item in qrels:
        if item.score > 0:
            lookup.setdefault(item.query_id, set()).add(item.doc_id)
    return lookup


def build_positive_pairs(
    queries: Dict[str, QueryItem],
    corpus: Dict[str, CorpusDocument],
    qrels: List[QrelItem],
) -> List[dict]:
    pairs: List[dict] = []

    for rel in qrels:
        if rel.score <= 0:
            continue

        query = queries.get(rel.query_id)
        doc = corpus.get(rel.doc_id)

        if query is None or doc is None:
            continue

        pairs.append(
            {
                "query_id": query.query_id,
                "query_text": query.text,
                "doc_id": doc.doc_id,
                "title": doc.title or "",
                "doc_text": doc.text,
                "score": rel.score,
            }
        )

    return pairs


def sample_random_negatives(
    query_id: str,
    corpus: Dict[str, CorpusDocument],
    positive_doc_ids: Set[str],
    num_negatives: int,
    rng: random.Random,
) -> List[str]:
    available_doc_ids = [doc_id for doc_id in corpus.keys() if doc_id not in positive_doc_ids]

    if not available_doc_ids:
        return []

    if num_negatives >= len(available_doc_ids):
        return available_doc_ids

    return rng.sample(available_doc_ids, num_negatives)


def build_triplets(
    queries: Dict[str, QueryItem],
    corpus: Dict[str, CorpusDocument],
    qrels: List[QrelItem],
    negatives_per_query: int = 3,
    seed: int = 42,
) -> List[dict]:
    """
    Build simple retriever training triplets:
    query, positive_doc, negative_docs[]

    This is a baseline generator using random negatives.
    Later you can replace this with BM25 hard negatives or dense hard negatives.
    """
    rng = random.Random(seed)
    positives_lookup = build_positive_doc_lookup(qrels)
    triplets: List[dict] = []

    for query_id, positive_doc_ids in positives_lookup.items():
        query = queries.get(query_id)
        if query is None:
            continue

        negative_doc_ids = sample_random_negatives(
            query_id=query_id,
            corpus=corpus,
            positive_doc_ids=positive_doc_ids,
            num_negatives=negatives_per_query,
            rng=rng,
        )

        negative_docs = []
        for neg_id in negative_doc_ids:
            doc = corpus.get(neg_id)
            if doc is None:
                continue
            negative_docs.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title or "",
                    "doc_text": doc.text,
                }
            )

        for pos_id in positive_doc_ids:
            pos_doc = corpus.get(pos_id)
            if pos_doc is None:
                continue

            triplets.append(
                {
                    "query_id": query.query_id,
                    "query_text": query.text,
                    "positive_doc": {
                        "doc_id": pos_doc.doc_id,
                        "title": pos_doc.title or "",
                        "doc_text": pos_doc.text,
                    },
                    "negative_docs": negative_docs,
                }
            )

    return triplets


def export_jsonl(rows: Iterable[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")