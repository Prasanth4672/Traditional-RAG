from __future__ import annotations

import json
from pathlib import Path

from app.evaluation.dataset import MSMARCODatasetLoader, build_positive_pairs


def test_msmarco_loader(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "msmarco"
    qrels_dir = dataset_dir / "qrels"
    qrels_dir.mkdir(parents=True)

    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    train_qrels_path = qrels_dir / "train.tsv"
    dev_qrels_path = qrels_dir / "dev.tsv"
    test_qrels_path = qrels_dir / "test.tsv"

    corpus_rows = [
        {"_id": "D1", "title": "Rainbow", "text": "Rainbows are caused by light interacting with water droplets."},
        {"_id": "D2", "title": "Cloud", "text": "Clouds form when water vapor cools and condenses."},
    ]
    query_rows = [
        {"_id": "Q1", "text": "what causes rainbows"},
        {"_id": "Q2", "text": "how are clouds formed"},
    ]

    with corpus_path.open("w", encoding="utf-8") as f:
        for row in corpus_rows:
            f.write(json.dumps(row) + "\n")

    with queries_path.open("w", encoding="utf-8") as f:
        for row in query_rows:
            f.write(json.dumps(row) + "\n")

    train_qrels_path.write_text("Q1\tD1\t1\nQ2\tD2\t1\n", encoding="utf-8")
    dev_qrels_path.write_text("Q1\tD1\t1\n", encoding="utf-8")
    test_qrels_path.write_text("Q2\tD2\t1\n", encoding="utf-8")

    loader = MSMARCODatasetLoader(dataset_dir)
    bundle = loader.load()

    assert len(bundle.corpus) == 2
    assert len(bundle.queries) == 2
    assert len(bundle.qrels_train) == 2
    assert len(bundle.qrels_dev) == 1
    assert len(bundle.qrels_test) == 1

    pairs = build_positive_pairs(bundle.queries, bundle.corpus, bundle.qrels_train)
    assert len(pairs) == 2
    assert pairs[0]["query_id"] in {"Q1", "Q2"}