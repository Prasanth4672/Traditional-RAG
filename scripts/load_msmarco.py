from __future__ import annotations

import argparse
from pathlib import Path

from app.evaluation.dataset import MSMARCODatasetLoader, build_positive_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Load MS MARCO / BEIR-style dataset")
    parser.add_argument(
        "--data-dir", # "path to/msmarco"
        type=str,
        required=True,
        help="Path to dataset root containing corpus.jsonl, queries.jsonl, qrels/",
    )
    parser.add_argument(
        "--max-corpus",
        type=int,
        default=None,
        help="Optional cap for corpus rows",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional cap for query rows",
    )
    args = parser.parse_args()

    loader = MSMARCODatasetLoader(Path(args.data_dir))
    bundle = loader.load(
        load_train=True,
        load_dev=True,
        load_test=True,
        max_corpus=args.max_corpus,
        max_queries=args.max_queries,
    )

    print("\n=== Dataset Summary ===")
    print(f"Corpus size      : {len(bundle.corpus):,}")
    print(f"Queries size     : {len(bundle.queries):,}")
    print(f"Train qrels      : {len(bundle.qrels_train):,}")
    print(f"Dev qrels        : {len(bundle.qrels_dev):,}")
    print(f"Test qrels       : {len(bundle.qrels_test):,}")

    if bundle.corpus:
        first_doc = next(iter(bundle.corpus.values()))
        print("\n=== Sample Corpus Document ===")
        print(f"doc_id           : {first_doc.doc_id}")
        print(f"title            : {first_doc.title}")
        print(f"text preview     : {first_doc.text[:200]}")

    if bundle.queries:
        first_query = next(iter(bundle.queries.values()))
        print("\n=== Sample Query ===")
        print(f"query_id         : {first_query.query_id}")
        print(f"text             : {first_query.text}")

    train_pairs = build_positive_pairs(
        queries=bundle.queries,
        corpus=bundle.corpus,
        qrels=bundle.qrels_train,
    )
    print(f"\nPositive train pairs built: {len(train_pairs):,}")

    if train_pairs:
        sample = train_pairs[0]
        print("\n=== Sample Training Pair ===")
        print(f"query_id         : {sample['query_id']}")
        print(f"query_text       : {sample['query_text']}")
        print(f"doc_id           : {sample['doc_id']}")
        print(f"title            : {sample['title']}")
        print(f"doc_text preview : {sample['doc_text'][:200]}")
        print(f"score            : {sample['score']}")


if __name__ == "__main__":
    main()