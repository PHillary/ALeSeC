# BEIR Data Preparation

This directory contains helper scripts for preparing BEIR datasets in the layout expected by `ALeSeC.py`.

## Expected Raw Input

The preparation script accepts the usual BEIR extracted dataset layout:

```text
RAW_BEIR_ROOT/
  nfcorpus/
    corpus.jsonl
    queries.jsonl
    qrels/test.tsv
  scifact/
    corpus.jsonl
    queries.jsonl
    qrels/test.tsv
```

`corpus.jsonl` records should contain `_id`, `title`, and `text`. `queries.jsonl` should contain `_id` and `text`.

## Output Layout

```text
BEIR_ALESEC_ROOT/
  raw_corpus_<dataset>/corpus.jsonl
  pyserini_queries/<dataset>.tsv
  pyserini_qrels/<dataset>.tsv
  pyserini_indexes/<dataset>/
```

Dense indexes are built separately and should be placed in:

```text
pyserini_diver_indexes/<dataset>/
```

Each dense index directory must contain `index` and `docid`.

## Convert BEIR Files

```bash
cd beir
python prepare_beir.py \
  --raw-root <BEIR_RAW_ROOT> \
  --output-root ../data/BEIR_ALeSeC \
  --datasets scifact nfcorpus dbpedia-entity trec-covid
```

If a dataset uses a split other than `test`, set:

```bash
python prepare_beir.py \
  --raw-root <BEIR_RAW_ROOT> \
  --output-root ../data/BEIR_ALeSeC \
  --datasets scifact \
  --qrels-split dev
```

## Build Sparse Indexes

```bash
cd beir
DATA_ROOT=../data/BEIR_ALeSeC \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
bash build_sparse_indexes.sh
```

This builds Pyserini Lucene indexes under:

```text
../data/BEIR_ALeSeC/pyserini_indexes/<dataset>
```

## Dense Indexes

ALeSeC expects dense indexes in FAISS format. A dense index directory must contain:

```text
index
docid
```

where `docid` is a newline-separated list matching FAISS row order.

Build Diver dense indexes:

```bash
cd beir
DATA_ROOT=../data/BEIR_ALeSeC \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
MODEL=../models/Diver-Retriever-4B \
DEVICE=cuda:0 \
BATCH_SIZE=32 \
MAX_LENGTH=4096 \
bash build_dense_indexes.sh
```

The Python entry point is:

```bash
python build_dense_indexes.py \
  --data-root ../data/BEIR_ALeSeC \
  --datasets scifact nfcorpus dbpedia-entity trec-covid \
  --model ../models/Diver-Retriever-4B \
  --encoder-type diver \
  --device cuda:0 \
  --max-length 4096
```
