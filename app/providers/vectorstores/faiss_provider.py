from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence

import faiss
import numpy as np


class FAISSVectorStore:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.doc_ids: List[str] = []

    def add(self, vectors: np.ndarray, doc_ids: Sequence[str]) -> None:
        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D vectors, got shape {vectors.shape}")
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch. Expected {self.dimension}, got {vectors.shape[1]}"
            )
        if vectors.shape[0] != len(doc_ids):
            raise ValueError("Number of vectors and doc_ids must match")

        self.index.add(vectors.astype(np.float32))
        self.doc_ids.extend([str(doc_id) for doc_id in doc_ids])

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> tuple[List[str], List[float]]:
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)

        scores, indices = self.index.search(query_vector.astype(np.float32), top_k)

        found_doc_ids: List[str] = []
        found_scores: List[float] = []

        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.doc_ids):
                continue
            found_doc_ids.append(self.doc_ids[idx])
            found_scores.append(float(score))

        return found_doc_ids, found_scores

    def save(self, index_path: str | Path, metadata_path: str | Path) -> None:
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        index_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path))
        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "dimension": self.dimension,
                    "doc_ids": self.doc_ids,
                },
                f,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, index_path: str | Path, metadata_path: str | Path) -> "FAISSVectorStore":
        index_path = Path(index_path)
        metadata_path = Path(metadata_path)

        with metadata_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        store = cls(dimension=int(payload["dimension"]))
        store.index = faiss.read_index(str(index_path))
        store.doc_ids = [str(doc_id) for doc_id in payload["doc_ids"]]
        return store