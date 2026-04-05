from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    query_id: Optional[str] = None
    query_text: str
    top_k: int = 10
    filters: Dict[str, Any] = Field(default_factory=dict)
    include_text: bool = True


class RetrievedDocument(BaseModel):
    doc_id: str
    score: float
    title: Optional[str] = None
    text: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResponse(BaseModel):
    query_id: Optional[str] = None
    query_text: str
    results: List[RetrievedDocument] = Field(default_factory=list)
    retriever_name: str
    latency_ms: Optional[float] = None
    debug: Dict[str, Any] = Field(default_factory=dict)


class Retriever(ABC):
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        ...