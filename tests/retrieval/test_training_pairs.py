from __future__ import annotations

from app.core.models import CorpusDocument, QrelItem, QueryItem
from app.retrieval.msmarco_utils import build_positive_pairs, build_triplets


def test_build_positive_pairs() -> None:
    queries = {
        "Q1": QueryItem(query_id="Q1", text="what causes rainbows"),
    }
    corpus = {
        "D1": CorpusDocument(doc_id="D1", title="Rainbow", text="Rainbows are caused by light and water droplets."),
        "D2": CorpusDocument(doc_id="D2", title="Cloud", text="Clouds form by condensation."),
    }
    qrels = [
        QrelItem(query_id="Q1", doc_id="D1", score=1),
    ]

    pairs = build_positive_pairs(queries, corpus, qrels)

    assert len(pairs) == 1
    assert pairs[0]["query_id"] == "Q1"
    assert pairs[0]["doc_id"] == "D1"


def test_build_triplets() -> None:
    queries = {
        "Q1": QueryItem(query_id="Q1", text="what causes rainbows"),
    }
    corpus = {
        "D1": CorpusDocument(doc_id="D1", title="Rainbow", text="Rainbows are caused by light and water droplets."),
        "D2": CorpusDocument(doc_id="D2", title="Cloud", text="Clouds form by condensation."),
        "D3": CorpusDocument(doc_id="D3", title="Wind", text="Wind moves air."),
    }
    qrels = [
        QrelItem(query_id="Q1", doc_id="D1", score=1),
    ]

    triplets = build_triplets(
        queries=queries,
        corpus=corpus,
        qrels=qrels,
        negatives_per_query=2,
        seed=123,
    )

    assert len(triplets) == 1
    assert triplets[0]["query_id"] == "Q1"
    assert triplets[0]["positive_doc"]["doc_id"] == "D1"
    assert len(triplets[0]["negative_docs"]) == 2