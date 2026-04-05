from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from app.core.models import CorpusDocument
from app.evaluation.dataset import MSMARCODatasetLoader
from app.providers.embeddings.sentence_transformers_provider import SentenceTransformerEmbeddingProvider
from app.providers.vectorstores.faiss_provider import FAISSVectorStore
from app.retrieval.base import RetrievalRequest
from app.retrieval.dense import DenseFAISSRetriever
from app.retrieval.msmarco_utils import build_positive_doc_lookup


def simple_tokenize(text: str) -> List[str]:
    return text.lower().strip().split()


def merge_title_text(title: str | None, text: str) -> str:
    title = (title or "").strip()
    text = (text or "").strip()
    return f"{title}\n\n{text}" if title else text


def build_bm25(corpus: Dict[str, CorpusDocument]):
    doc_ids = list(corpus.keys())
    tokenized_docs = [
        simple_tokenize(merge_title_text(corpus[doc_id].title, corpus[doc_id].text))
        for doc_id in doc_ids
    ]
    return BM25Okapi(tokenized_docs), doc_ids


def write_jsonl(rows, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine hard negatives for MS MARCO retriever training")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--method", type=str, default="bm25", choices=["bm25", "dense"])
    parser.add_argument("--index-dir", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--negatives-per-query", type=int, default=5)
    parser.add_argument("--candidate-pool", type=int, default=50)
    parser.add_argument("--max-corpus", type=int, default=None)
    parser.add_argument("--max-queries", type=int, default=None)
    args = parser.parse_args()

    loader = MSMARCODatasetLoader(Path(args.data_dir))
    bundle = loader.load(
        load_train=True,
        load_dev=False,
        load_test=False,
        max_corpus=args.max_corpus,
        max_queries=args.max_queries,
    )

    positives_lookup = build_positive_doc_lookup(bundle.qrels_train)
    rows = []

    bm25 = None
    bm25_doc_ids = None
    dense_retriever = None

    if args.method == "bm25":
        bm25, bm25_doc_ids = build_bm25(bundle.corpus)
    else:
        if not args.index_dir:
            raise ValueError("--index-dir is required for dense mining")
        embedding_provider = SentenceTransformerEmbeddingProvider(model_name=args.model_name)
        vector_store = FAISSVectorStore.load(
            index_path=Path(args.index_dir) / "faiss.index",
            metadata_path=Path(args.index_dir) / "faiss_meta.json",
        )
        dense_retriever = DenseFAISSRetriever(
            corpus=bundle.corpus,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            retriever_name=f"dense_faiss:{args.model_name}",
        )

    for query_id, positive_doc_ids in tqdm(positives_lookup.items(), desc=f"Mining {args.method} negatives"):
        query = bundle.queries.get(query_id)
        if query is None:
            continue

        negative_doc_ids: List[str] = []

        if args.method == "bm25":
            scores = bm25.get_scores(simple_tokenize(query.text))
            ranked = sorted(
                zip(bm25_doc_ids, scores),
                key=lambda x: x[1],
                reverse=True,
            )[: args.candidate_pool]

            for doc_id, _ in ranked:
                if doc_id not in positive_doc_ids:
                    negative_doc_ids.append(doc_id)
                if len(negative_doc_ids) >= args.negatives_per_query:
                    break

        else:
            response = dense_retriever.retrieve(
                RetrievalRequest(
                    query_id=query.query_id,
                    query_text=query.text,
                    top_k=args.candidate_pool,
                    include_text=False,
                )
            )

            for item in response.results:
                if item.doc_id not in positive_doc_ids:
                    negative_doc_ids.append(item.doc_id)
                if len(negative_doc_ids) >= args.negatives_per_query:
                    break