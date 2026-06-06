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
BEIR_THINKQE_ROOT/
  raw_corpus_<dataset>/corpus.jsonl
  pyserini_queries/<dataset>.tsv
  pyserini_qrels/<dataset>.tsv
  pyserini_indexes/<dataset>/
```

Dense indexes are built separately and should be placed in one of:

```text
pyserini_diver_indexes/<dataset>/
pyserini_bge_reasoner_beir_indexes/<dataset>/
pyserini_bge_m3_beir_indexes/<dataset>/
pyserini_gte_large_beir_indexes/<dataset>/
```

Each dense index directory must contain `index` and `docid`.

## Convert BEIR Files

```bash
cd /lisl/code/ALeSeC/beir
python prepare_beir.py \
  --raw-root /path/to/beir \
  --output-root /lisl/data/BEIR_thinkqe \
  --datasets scifact nfcorpus dbpedia-entity trec-covid
```

If a dataset uses a split other than `test`, set:

```bash
python prepare_beir.py \
  --raw-root /path/to/beir \
  --output-root /lisl/data/BEIR_thinkqe \
  --datasets scifact \
  --qrels-split dev
```

## Build Sparse Indexes

```bash
cd /lisl/code/ALeSeC/beir
DATA_ROOT=/lisl/data/BEIR_thinkqe \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
bash build_sparse_indexes.sh
```

This builds Pyserini Lucene indexes under:

```text
/lisl/data/BEIR_thinkqe/pyserini_indexes/<dataset>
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
cd /lisl/code/ALeSeC/beir
DATA_ROOT=/lisl/data/BEIR_thinkqe \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
MODEL=/lisl/model/Diver-Retriever-4B \
ENCODER_TYPE=diver \
DEVICE=cuda:0 \
BATCH_SIZE=32 \
MAX_LENGTH=4096 \
bash build_dense_indexes.sh
```

Build bge-reasoner dense indexes:

```bash
DATA_ROOT=/lisl/data/BEIR_thinkqe \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
MODEL=/lisl/model/bge-reasoner-embed-qwen3-8b-0923 \
ENCODER_TYPE=bge-reasoner \
INDEX_ROOT=/lisl/data/BEIR_thinkqe/pyserini_bge_reasoner_beir_indexes \
QUERY_INSTRUCTION="Given a query, retrieve relevant documents that provide the reasoning or solution." \
DEVICE=cuda:0 \
BATCH_SIZE=16 \
MAX_LENGTH=512 \
bash build_dense_indexes.sh
```

The Python entry point is:

```bash
python build_dense_indexes.py \
  --data-root /lisl/data/BEIR_thinkqe \
  --datasets scifact nfcorpus dbpedia-entity trec-covid \
  --model /lisl/model/Diver-Retriever-4B \
  --encoder-type diver \
  --device cuda:0 \
  --max-length 4096
```
