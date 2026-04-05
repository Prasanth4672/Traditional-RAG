from __future__ import annotations

import time
from typing import Dict

from app.core.models import CorpusDocument
from app.providers.embeddings.sentence_transformers_provider import SentenceTransformerEmbeddingProvider
from app.providers.vectorstores.faiss_provider import FAISSVectorStore
from app.retrieval.base import RetrievalRequest, RetrievalResponse, RetrievedDocument, Retriever


class DenseFAISSRetriever(Retriever):
    def __init__(
        self,
        corpus: Dict[str, CorpusDocument],
        embedding_provider: SentenceTransformerEmbeddingProvider,
        vector_store: FAISSVectorStore,
        retriever_name: str = "dense_faiss",
    ) -> None:
        self.corpus = corpus
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self._name = retriever_name

    def name(self) -> str:
        return self._name

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        start = time.perf_counter()

        query_vector = self.embedding_provider.embed_query(request.query_text)
        doc_ids, scores = self.vector_store.search(query_vector, top_k=request.top_k)

        results = []
        for doc_id, score in zip(doc_ids, scores):
            doc = self.corpus.get(doc_id)
            if doc is None:
                continue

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