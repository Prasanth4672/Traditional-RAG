# RAG System -- Production-Ready Retrieval-Augmented Generation Pipeline

## Overview

This project implements a **production-grade Retrieval-Augmented
Generation (RAG) system in Python**.\
It is designed to be modular, scalable, and provider-agnostic,
supporting both **premium hosted services** and **fully
open-source/self-hosted deployments**.

The system focuses on: - High-quality retrieval - Grounded answer
generation - Extensibility across different providers - Strong
evaluation and observability

------------------------------------------------------------------------

## Key Features

### 1. MS MARCO Dataset Integration

-   Supports BEIR/MS MARCO format:
    -   `corpus.jsonl`
    -   `queries.jsonl`
    -   `qrels/train.tsv`, `dev.tsv`, `test.tsv`
-   Efficient loading with validation
-   Handles large-scale datasets (millions of records)

### 2. Training Data Generation

-   Builds:
    -   **Positive pairs** (query → relevant document)
    -   **Triplets** (query → positive → negatives)
-   Supports:
    -   Random negative sampling
    -   Future extension for hard negatives

### 3. Retrieval Architecture

-   Clean abstraction layer:
    -   `Retriever`
    -   `RetrievalRequest`
    -   `RetrievalResponse`
-   Baseline implementation:
    -   BM25 retriever using `rank-bm25`

### 4. Evaluation Pipeline

-   Implements:
    -   Recall@K
-   Supports:
    -   Dev/test evaluation using qrels
-   Designed for extension:
    -   MRR
    -   nDCG
    -   RAG-specific metrics

### 5. Modular Code Structure

-   Organized into:
    -   `core/` → models & interfaces
    -   `retrieval/` → retrievers & utilities
    -   `evaluation/` → dataset loading & metrics
    -   `scripts/` → CLI utilities

------------------------------------------------------------------------

## New Additions

### Dataset Loader

-   `MSMARCODatasetLoader`
-   Robust JSONL + TSV parsing
-   Flexible field handling

### Training Data Scripts

-   `scripts/build_training_pairs.py`
-   Generates:
    -   `train_positive_pairs.jsonl`
    -   `train_triplets.jsonl`

### Retrieval Baseline

-   `scripts/eval_retrieval_baseline.py`
-   BM25 implementation
-   Quick sanity check for pipeline

### Utilities

-   Triplet generation
-   Negative sampling
-   JSONL export helpers

------------------------------------------------------------------------

## Bug Fixes & Improvements

-   Fixed ID consistency across:
    -   corpus
    -   queries
    -   qrels
-   Improved error handling for:
    -   malformed JSONL
    -   invalid TSV rows
-   Added optional dataset size limits for debugging
-   Prevented memory crashes during large dataset loading

------------------------------------------------------------------------

## Installation

### 1. Clone the repository

``` bash
git clone <repo-url>
cd rag_system
```

### 2. Install dependencies (using uv)

``` bash
uv sync
```

### Optional dependency (for BM25)

``` bash
uv add rank-bm25
```

------------------------------------------------------------------------

## Usage

### 1. Load Dataset

``` bash
uv run python -m scripts.load_msmarco --data-dir ./msmarco
```

### 2. Build Training Data

``` bash
uv run python -m scripts.build_training_pairs   --data-dir ./msmarco   --output-dir ./artifacts/msmarco_train
```

### 3. Evaluate Retrieval Baseline

``` bash
uv run python -m scripts.eval_retrieval_baseline   --data-dir ./msmarco   --split dev   --top-k 10
```

------------------------------------------------------------------------

## Project Structure

    rag_system/
    ├── app/
    │   ├── core/
    │   ├── retrieval/
    │   ├── evaluation/
    │   └── ...
    ├── scripts/
    ├── tests/
    └── config/

------------------------------------------------------------------------

## Next Steps

Recommended improvements:

1.  Add dense retriever (sentence-transformers)
2.  Implement FAISS / Qdrant indexing
3.  Add reranking layer (cross-encoder)
4.  Integrate LLM generation
5.  Add full RAG evaluation (Ragas / TruLens)

------------------------------------------------------------------------

## Notes

-   Dataset size is large (\~8.8M documents)
-   Use `--max-corpus` and `--max-queries` for testing
-   Avoid full in-memory operations for production

------------------------------------------------------------------------

## Author

Prasanth Ravula
