from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from app.core.models import CorpusDocument, MSMARCOBundle, QrelItem, QueryItem


class MSMARCODatasetLoader:
    """
    Loader for BEIR-style MS MARCO file structure:

    dataset_root/
    ├── corpus.jsonl
    ├── queries.jsonl
    └── qrels/
        ├── train.tsv
        ├── dev.tsv
        └── test.tsv

    Supports common field-name variations found in corpus/query JSONL files.
    """

    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = Path(dataset_root)
        self.corpus_path = self.dataset_root / "corpus.jsonl"
        self.queries_path = self.dataset_root / "queries.jsonl"
        self.qrels_dir = self.dataset_root / "qrels"

    def validate_paths(self) -> None:
        if not self.dataset_root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.dataset_root}")

        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Missing corpus file: {self.corpus_path}")

        if not self.queries_path.exists():
            raise FileNotFoundError(f"Missing queries file: {self.queries_path}")

        if not self.qrels_dir.exists():
            raise FileNotFoundError(f"Missing qrels directory: {self.qrels_dir}")

    def load(
        self,
        load_train: bool = True,
        load_dev: bool = True,
        load_test: bool = True,
        max_corpus: Optional[int] = None,
        max_queries: Optional[int] = None,
    ) -> MSMARCOBundle:
        self.validate_paths()

        corpus = self._load_corpus(self.corpus_path, max_items=max_corpus)
        queries = self._load_queries(self.queries_path, max_items=max_queries)

        qrels_train = self._load_qrels(self.qrels_dir / "train.tsv") if load_train else []
        qrels_dev = self._load_qrels(self.qrels_dir / "dev.tsv") if load_dev else []
        qrels_test = self._load_qrels(self.qrels_dir / "test.tsv") if load_test else []

        return MSMARCOBundle(
            corpus=corpus,
            queries=queries,
            qrels_train=qrels_train,
            qrels_dev=qrels_dev,
            qrels_test=qrels_test,
        )

    def _load_corpus(
        self,
        path: Path,
        max_items: Optional[int] = None,
    ) -> Dict[str, CorpusDocument]:
        corpus: Dict[str, CorpusDocument] = {}

        for idx, record in enumerate(self._read_jsonl(path), start=1):
            doc_id = self._get_first(record, ["_id", "doc_id", "id", "corpus_id"])
            if not doc_id:
                raise ValueError(f"Corpus row missing ID at line {idx} in {path}")

            title = self._get_first(record, ["title"])
            text = self._get_first(record, ["text", "contents", "content", "body"]) or ""

            reserved_keys = {"_id", "doc_id", "id", "corpus_id", "title", "text", "contents", "content", "body"}
            metadata = {k: str(v) for k, v in record.items() if k not in reserved_keys and v is not None}

            corpus[str(doc_id)] = CorpusDocument(
                doc_id=str(doc_id),
                title=str(title) if title is not None else None,
                text=str(text),
                metadata=metadata,
            )

            if max_items is not None and len(corpus) >= max_items:
                break

        return corpus

    def _load_queries(
        self,
        path: Path,
        max_items: Optional[int] = None,
    ) -> Dict[str, QueryItem]:
        queries: Dict[str, QueryItem] = {}

        for idx, record in enumerate(self._read_jsonl(path), start=1):
            query_id = self._get_first(record, ["_id", "query_id", "id"])
            if not query_id:
                raise ValueError(f"Query row missing ID at line {idx} in {path}")

            text = self._get_first(record, ["text", "query", "contents"])
            if text is None:
                raise ValueError(f"Query row missing text at line {idx} in {path}")

            reserved_keys = {"_id", "query_id", "id", "text", "query", "contents"}
            metadata = {k: str(v) for k, v in record.items() if k not in reserved_keys and v is not None}

            queries[str(query_id)] = QueryItem(
                query_id=str(query_id),
                text=str(text),
                metadata=metadata,
            )

            if max_items is not None and len(queries) >= max_items:
                break

        return queries

    def _load_qrels(self, path: Path) -> List[QrelItem]:
        if not path.exists():
            return []

        qrels: List[QrelItem] = []

        with path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            for idx, row in enumerate(reader, start=1):
                if not row:
                    continue

                # Skip header if present
                lowered = [cell.strip().lower() for cell in row]
                if "query-id" in lowered or "query_id" in lowered:
                    continue

                if len(row) < 3:
                    raise ValueError(f"Invalid qrels row at line {idx} in {path}: {row}")

                query_id = str(row[0]).strip()
                doc_id = str(row[1]).strip()
                score = int(str(row[2]).strip())

                qrels.append(
                    QrelItem(
                        query_id=query_id,
                        doc_id=doc_id,
                        score=score,
                    )
                )

        return qrels

    @staticmethod
    def _read_jsonl(path: Path) -> Iterable[dict]:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_no} in {path}: {exc}") from exc

    @staticmethod
    def _get_first(record: dict, keys: List[str]) -> Optional[str]:
        for key in keys:
            if key in record and record[key] is not None:
                return str(record[key])
        return None


def build_qrels_lookup(qrels: List[QrelItem]) -> Dict[str, List[QrelItem]]:
    """
    Group qrels by query_id for faster access during training/evaluation.
    """
    grouped: Dict[str, List[QrelItem]] = {}
    for item in qrels:
        grouped.setdefault(item.query_id, []).append(item)
    return grouped


def build_positive_pairs(
    queries: Dict[str, QueryItem],
    corpus: Dict[str, CorpusDocument],
    qrels: List[QrelItem],
) -> List[dict]:
    """
    Convert qrels into simple query-positive training examples.
    """
    pairs: List[dict] = []
    for rel in qrels:
        query = queries.get(rel.query_id)
        doc = corpus.get(rel.doc_id)

        if query is None or doc is None:
            continue

        if rel.score <= 0:
            continue

        pairs.append(
            {
                "query_id": query.query_id,
                "query_text": query.text,
                "doc_id": doc.doc_id,
                "title": doc.title,
                "doc_text": doc.text,
                "score": rel.score,
            }
        )
    return pairs