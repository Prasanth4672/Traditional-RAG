from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from app.evaluation.dataset import MSMARCODatasetLoader
from app.providers.embeddings.sentence_transformers_provider import SentenceTransformerEmbeddingProvider
from app.providers.vectorstores.faiss_provider import FAISSVectorStore


def merge_title_text(title: str | None, text: str) -> str:
    title = (title or "").strip()
    text = (text or "").strip()
    return f"{title}\n\n{text}" if title else text


def batch_iter(items, batch_size: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index for MS MARCO corpus")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-corpus", type=int, default=None)
    args = parser.parse_args()

    loader = MSMARCODatasetLoader(Path(args.data_dir))
    bundle = loader.load(
        load_train=False,
        load_dev=False,
        load_test=False,
        max_corpus=args.max_corpus,
    )

    embedding_provider = SentenceTransformerEmbeddingProvider(
        model_name=args.model_name,
        batch_size=args.batch_size,
    )

    corpus_items = list(bundle.corpus.values())
    if not corpus_items:
        raise ValueError("Corpus is empty")

    first_vec = embedding_provider.embed_texts(
        [merge_title_text(corpus_items[0].title, corpus_items[0].text)]
    )
    dimension = int(first_vec.shape[1])
    vector_store = FAISSVectorStore(dimension=dimension)

    print(f"Corpus size       : {len(corpus_items):,}")
    print(f"Embedding model   : {args.model_name}")
    print(f"Embedding dim     : {dimension}")
    print(f"Batch size        : {args.batch_size}")

    for batch in tqdm(batch_iter(corpus_items, args.batch_size), desc="Embedding corpus"):
        texts = [merge_title_text(doc.title, doc.text) for doc in batch]
        doc_ids = [doc.doc_id for doc in batch]
        vectors = embedding_provider.embed_texts(texts)
        vector_store.add(vectors, doc_ids)

    output_dir = Path(args.output_dir)
    vector_store.save(
        index_path=output_dir / "faiss.index",
        metadata_path=output_dir / "faiss_meta.json",
    )

    print("\nSaved FAISS index:")
    print(output_dir / "faiss.index")
    print(output_dir / "faiss_meta.json")


if __name__ == "__main__":
    main()