# BRIGHT Data Preparation

This directory contains BRIGHT data preparation and Diver indexing helpers for ALeSeC.
Non-Diver encoders are intentionally not included here.

## Convert BRIGHT Files

```bash
cd bright
python prepare_bright.py \
  --raw-root ../data/BRIGHT \
  --output-root ../data/BRIGHT_ALeSeC \
  --domains biology earth_science economics psychology robotics stackoverflow sustainable_living
```

Outputs:

```text
../data/BRIGHT_ALeSeC/raw_corpus_<domain>/corpus.jsonl
../data/BRIGHT_ALeSeC/pyserini_queries/<domain>.tsv
../data/BRIGHT_ALeSeC/pyserini_qrels/<domain>.tsv
```

## Build Sparse Indexes

```bash
cd bright
DATA_ROOT=../data/BRIGHT_ALeSeC \
DOMAINS="biology earth_science economics psychology robotics stackoverflow sustainable_living" \
THREADS=16 \
bash build_sparse_indexes.sh
```

This writes Lucene indexes to:

```text
../data/BRIGHT_ALeSeC/pyserini_indexes/<domain>
```

## Build Diver Dense Indexes

```bash
cd bright
DATA_ROOT=../data/BRIGHT_ALeSeC \
DOMAINS="biology earth_science economics psychology robotics stackoverflow sustainable_living" \
MODEL=../models/Diver-Retriever-4B \
DEVICE=cuda:0 \
BATCH_SIZE=32 \
MAX_LENGTH=4096 \
bash build_dense_indexes.sh
```

This writes FAISS indexes to:

```text
../data/BRIGHT_ALeSeC/pyserini_diver_indexes/<domain>/index
../data/BRIGHT_ALeSeC/pyserini_diver_indexes/<domain>/docid
```
