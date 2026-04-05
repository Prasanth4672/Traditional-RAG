from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Set

from rank_bm25 import BM25Okapi

from app.core.models import CorpusDocument, QrelItem, QueryItem
from app.evaluation.dataset import MSMARCODatasetLoader
from app.retrieval.base import RetrievalRequest, RetrievalResponse, RetrievedDocument, Retriever
from app.retrieval.msmarco_utils import build_positive_doc_lookup


def simple_tokenize(text: str) -> List[str]:
    return text.lower().strip().split()


class BM25Retriever(Retriever):
    def __init__(self, corpus: Dict[str, CorpusDocument]) -> None:
        self.corpus = corpus
        self.doc_ids = list(corpus.keys())
        self.documents = [corpus[doc_id] for doc_id in self.doc_ids]
        self.tokenized_docs = [
            simple_tokenize(f"{doc.title or ''} {doc.text}")
            for doc in self.documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def name(self) -> str:
        return "bm25_baseline"

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        start = time.perf_counter()

        query_tokens = simple_tokenize(request.query_text)
        scores = self.bm25.get_scores(query_tokens)

        ranked = sorted(
            zip(self.doc_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )[: request.top_k]

        results = []
        for doc_id, score in ranked:
            doc = self.corpus[doc_id]
            results.append(
                RetrievedDocument(
                    doc_id=doc.doc_id,
                    score=float(score),
                    title=doc.title,
                    text=doc.text if request.include_text else None,
                    metadata=doc.metadata,
                )
            )

        latency_ms = (time.perf_counter() - start) * 1000.0
        return RetrievalResponse(
            query_id=request.query_id,
            query_text=request.query_text,
            results=results,
            retriever_name=self.name(),
            latency_ms=latency_ms,
        )


def recall_at_k(
    queries: Dict[str, QueryItem],
    qrels: List[QrelItem],
    retriever: Retriever,
    k: int,
) -> float:
    positives_lookup = build_positive_doc_lookup(qrels)

    total = 0
    hits = 0

    for query_id, positive_doc_ids in positives_lookup.items():
        query = queries.get(query_id)
        if query is None:
            continue

        total += 1
        response = retriever.retrieve(
            RetrievalRequest(
                query_id=query.query_id,
                query_text=query.text,
                top_k=k,
                include_text=False,
            )
        )

        retrieved_ids = {doc.doc_id for doc in response.results}
        if retrieved_ids.intersection(positive_doc_ids):
            hits += 1

    return hits / total if total > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a simple BM25 retrieval baseline on MS MARCO")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "test"])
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

    print("Building BM25 retriever...")
    retriever = BM25Retriever(bundle.corpus)

    qrels = bundle.qrels_dev if args.split == "dev" else bundle.qrels_test
    score = recall_at_k(
        queries=bundle.queries,
        qrels=qrels,
        retriever=retriever,
        k=args.top_k,
    )

    print(f"\nRetriever      : {retriever.name()}")
    print(f"Split          : {args.split}")
    print(f"Top-K          : {args.top_k}")
    print(f"Recall@{args.top_k:<7}: {score:.4f}")


if __name__ == "__main__":
    main()