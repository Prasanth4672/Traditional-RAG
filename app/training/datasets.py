from __future__ import annotations

import json
from pathlib import Path
from typing import List

from sentence_transformers import InputExample


def load_triplets_jsonl(path: str | Path) -> List[InputExample]:
    path = Path(path)
    examples: List[InputExample] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            query_text = row["query_text"]
            positive_text = _merge_title_text(
                row["positive_doc"].get("title", ""),
                row["positive_doc"]["doc_text"],
            )

            negative_docs = row.get("negative_docs", [])
            for neg in negative_docs:
                negative_text = _merge_title_text(
                    neg.get("title", ""),
                    neg["doc_text"],
                )
                examples.append(
                    InputExample(
                        texts=[query_text, positive_text, negative_text]
                    )
                )

    return examples


def _merge_title_text(title: str, text: str) -> str:
    title = (title or "").strip()
    text = (text or "").strip()
    if title:
        return f"{title}\n\n{text}"
    return text