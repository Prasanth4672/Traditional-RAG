from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Set

from tqdm import tqdm

from app.core.models import QrelItem
from app.evaluation.dataset import MSMARCODatasetLoader
from app.providers.embeddings.sentence_transformers_provider import SentenceTransformerEmbeddingProvider
from app.providers.vectorstores.faiss_provider import FAISSVectorStore
from app.retrieval.base import RetrievalRequest
from app.retrieval.dense import DenseFAISSRetriever
from app.retrieval.metrics import hit_rate_at_k, mean_metric, ndcg_at_k, reciprocal_rank
from app.retrieval.msmarco_utils import build_positive_doc_lookup


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dense FAISS retrieval on MS MARCO")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--index-dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "test"])
    parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-corpus", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args()

    loader = MSMARCODatasetLoader(Path(args.data_dir))
    bundle = loader.load(
        load_train=False,
        load_dev=args.split == "dev",
        load_test=args.split == "test",
        max_corpus=args.max_corpus,
        max_queries=args.max_queries,
    )

    embedding_provider = SentenceTransformerEmbeddingProvider(model_name=args.model_name)
    vector_store = FAISSVectorStore.load(
        index_path=Path(args.index_dir) / "faiss.index",
        metadata_path=Path(args.index_dir) / "faiss_meta.json",
    )

    retriever = DenseFAISSRetriever(
        corpus=bundle.corpus,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        retriever_name=f"dense_faiss:{args.model_name}",
    )

    qrels = bundle.qrels_dev if args.split == "dev" else bundle.qrels_test
    positives_lookup = build_positive_doc_lookup(qrels)

    mrr_scores = []
    hit_scores = []
    ndcg_scores = []

    for query_id, relevant_doc_ids in tqdm(positives_lookup.items(), desc=f"Evaluating {args.split}"):
        query = bundle.queries.get(query_id)
        if query is None:
            continue

        response = retriever.retrieve(
            RetrievalRequest(
                query_id=query.query_id,
                query_text=query.text,
                top_k=args.top_k,
                include_text=False,
            )
        )

        retrieved_doc_ids = [item.doc_id for item in response.results]

        mrr_scores.append(reciprocal_rank(retrieved_doc_ids, relevant_doc_ids, args.top_k))
        hit_scores.append(hit_rate_at_k(retrieved_doc_ids, relevant_doc_ids, args.top_k))
        ndcg_scores.append(ndcg_at_k(retrieved_doc_ids, relevant_doc_ids, args.top_k))

    print("\n=== Dense Retrieval Results ===")
    print(f"Retriever   : {retriever.name()}")
    print(f"Split       : {args.split}")
    print(f"Top-K       : {args.top_k}")
    print(f"MRR@{args.top_k:<7}: {mean_metric(mrr_scores):.4f}")
    print(f"HitRate@{args.top_k}: {mean_metric(hit_scores):.4f}")
    print(f"nDCG@{args.top_k:<6}: {mean_metric(ndcg_scores):.4f}")


if __name__ == "__main__":
    main()