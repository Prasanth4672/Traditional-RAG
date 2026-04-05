from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class CorpusDocument(BaseModel):
    """
    One document/passage from corpus.jsonl.
    """
    doc_id: str
    title: Optional[str] = None
    text: str
    metadata: Dict[str, str] = Field(default_factory=dict)


class QueryItem(BaseModel):
    """
    One query from queries.jsonl.
    """
    query_id: str
    text: str
    metadata: Dict[str, str] = Field(default_factory=dict)


class QrelItem(BaseModel):
    """
    One relevance row from qrels/*.tsv.
    """
    query_id: str
    doc_id: str
    score: int


class MSMARCOBundle(BaseModel):
    """
    Fully loaded dataset in memory.
    """
    corpus: Dict[str, CorpusDocument]
    queries: Dict[str, QueryItem]
    qrels_train: List[QrelItem] = Field(default_factory=list)
    qrels_dev: List[QrelItem] = Field(default_factory=list)
    qrels_test: List[QrelItem] = Field(default_factory=list)