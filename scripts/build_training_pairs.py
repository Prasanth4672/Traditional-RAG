from __future__ import annotations

import argparse
from pathlib import Path

from app.evaluation.dataset import MSMARCODatasetLoader
from app.retrieval.msmarco_utils import build_positive_pairs, build_triplets, export_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Build retriever training data from MS MARCO")
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to dataset root containing corpus.jsonl, queries.jsonl, qrels/",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where training files will be written",
    )
    parser.add_argument(
        "--negatives-per-query",
        type=int,
        default=3,
        help="Number of random negatives per query for triplets",
    )
    parser.add_argument(
        "--max-corpus",
        type=int,
        default=None,
        help="Optional corpus cap for testing",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional query cap for testing",
    )
    args = parser.parse_args()

    loader = MSMARCODatasetLoader(Path(args.data_dir))
    bundle = loader.load(
        load_train=True,
        load_dev=False,
        load_test=False,
        max_corpus=args.max_corpus,
        max_queries=args.max_queries,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Building positive pairs...")
    positive_pairs = build_positive_pairs(
        queries=bundle.queries,
        corpus=bundle.corpus,
        qrels=bundle.qrels_train,
    )
    positive_pairs_path = output_dir / "train_positive_pairs.jsonl"
    export_jsonl(positive_pairs, positive_pairs_path)
    print(f"Saved positive pairs: {positive_pairs_path} ({len(positive_pairs):,} rows)")

    print("Building triplets...")
    triplets = build_triplets(
        queries=bundle.queries,
        corpus=bundle.corpus,
        qrels=bundle.qrels_train,
        negatives_per_query=args.negatives_per_query,
    )
    triplets_path = output_dir / "train_triplets.jsonl"
    export_jsonl(triplets, triplets_path)
    print(f"Saved triplets: {triplets_path} ({len(triplets):,} rows)")

    if positive_pairs:
        sample = positive_pairs[0]
        print("\nSample positive pair:")
        print(f"query_id   : {sample['query_id']}")
        print(f"doc_id     : {sample['doc_id']}")
        print(f"query_text : {sample['query_text'][:120]}")
        print(f"doc_text   : {sample['doc_text'][:160]}")

    if triplets:
        sample = triplets[0]
        print("\nSample triplet:")
        print(f"query_id        : {sample['query_id']}")
        print(f"positive_doc_id : {sample['positive_doc']['doc_id']}")
        print(f"num_negatives   : {len(sample['negative_docs'])}")


if __name__ == "__main__":
    main()