# ALeSeC

ALeSeC is the cleaned entry point for the iterative sparse+dense query expansion and JS-divergence merge workflow. The main program is `ALeSeC.py`, copied from the working `merge_js.py` implementation.

## Directory

```text
ALeSeC/
  ALeSeC.py              # main retrieval loop
  run_ALeSeC.sh          # BEIR/BRIGHT batch runner
  eval.py                # TREC run evaluator, including RecallCap
  requirements.txt
  prompts.py
  beir/                  # BEIR data preparation helpers
  bright/                # BRIGHT encoders and data preparation helpers
  utils/
  vllm_server/
```

## Environment

Use Python 3.10+ with Java available for Pyserini.

```bash
cd /lisl/code/ALeSeC
python -m pip install -r requirements.txt
export JAVA_HOME=/lisl/jdk-21.0.9
export JVM_PATH=/lisl/jdk-21.0.9/lib/server/libjvm.so
```

If you use `vllm`, start it according to your local model setup. If you use an OpenAI-compatible llama.cpp server, set:

```bash
export GENERATION_BACKEND=llama_cpp
export GENERATION_BASE_URL=http://127.0.0.1:8000/v1
```

## Data Layout

Both BEIR and BRIGHT are expected in Pyserini-ready form:

```text
DATA_ROOT/
  pyserini_indexes/<dataset>/              # sparse Lucene index
  pyserini_queries/<dataset>.tsv           # qid<TAB>query
  pyserini_qrels/<dataset>.tsv             # qid 0 docid relevance
  pyserini_diver_indexes/<dataset>/        # FAISS index + docid for Diver
  pyserini_bge_reasoner_indexes/<dataset>/ # optional dense index for bge-reasoner
```

Current local examples:

```text
/lisl/data/BEIR_thinkqe
/lisl/data/BRIGHT_thinkqe
```

## Prepare BEIR Data

BEIR now has its own helper directory, matching the BRIGHT workflow:

```bash
cd /lisl/code/ALeSeC/beir
python prepare_beir.py \
  --raw-root /path/to/beir \
  --output-root /lisl/data/BEIR_thinkqe \
  --datasets scifact nfcorpus dbpedia-entity trec-covid

DATA_ROOT=/lisl/data/BEIR_thinkqe \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
bash build_sparse_indexes.sh
```

`prepare_beir.py` converts standard BEIR files into:

```text
raw_corpus_<dataset>/corpus.jsonl
pyserini_queries/<dataset>.tsv
pyserini_qrels/<dataset>.tsv
```

`build_sparse_indexes.sh` builds Lucene indexes under:

```text
pyserini_indexes/<dataset>/
```

Build dense FAISS indexes with the BEIR helper:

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

Dense index directories must contain:

```text
pyserini_diver_indexes/<dataset>/index
pyserini_diver_indexes/<dataset>/docid
```

For bge-reasoner, put them under:

```text
pyserini_bge_reasoner_beir_indexes/<dataset>/index
pyserini_bge_reasoner_beir_indexes/<dataset>/docid
```

More details, including bge-reasoner indexing, are in `beir/README.md`.

## Prepare BRIGHT Data

The copied helper scripts in `bright/` show the local conversion workflow:

```bash
cd /lisl/code/ALeSeC/bright
python write_pyserini_qrels.py
python write_pyserini_queries.py
python write_pyserini_corpus.py
```

Then build sparse and dense indexes:

```bash
python -m pyserini.index.lucene \
  --collection JsonCollection \
  --input /path/to/BRIGHT_thinkqe/pyserini_corpus/<domain> \
  --index /path/to/BRIGHT_thinkqe/pyserini_indexes/<domain> \
  --generator DefaultLuceneDocumentGenerator \
  --threads 16 \
  --storeRaw
```

For BRIGHT dense retrieval, build FAISS indexes under:

```text
/lisl/data/BRIGHT_thinkqe/pyserini_diver_indexes/<domain>
```

or, for bge-reasoner:

```text
/lisl/data/BRIGHT_thinkqe/pyserini_bge_reasoner_indexes/<domain>
```

## Run ALeSeC

BEIR with Diver:

```bash
cd /lisl/code/ALeSeC
PYTHON=/root/miniconda3/envs/diver/bin/python \
SUITE=beir \
DATA_ROOT=/lisl/data/BEIR_thinkqe \
DENSE_ENCODER_TYPE=diver \
DENSE_ENCODER=/lisl/model/Diver-Retriever-4B \
GENERATION_MODEL=/lisl/model/DeepSeek-R1-Distill-Qwen-14B \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
bash run_ALeSeC.sh
```

BEIR with bge-reasoner:

```bash
PYTHON=/root/miniconda3/envs/qwen3.5/bin/python \
SUITE=beir \
DATA_ROOT=/lisl/data/BEIR_thinkqe \
DENSE_INDEX_DIR_NAME=pyserini_bge_reasoner_beir_indexes \
DENSE_ENCODER_TYPE=bge-reasoner \
DENSE_ENCODER=/lisl/model/bge-reasoner-embed-qwen3-8b-0923 \
QUERY_INSTRUCTION="Given a query, retrieve relevant documents that provide the reasoning or solution." \
GENERATION_MODEL=/lisl/model/Qwen3.5-9B \
GENERATION_BACKEND=llama_cpp \
GENERATION_BASE_URL=http://127.0.0.1:8000/v1 \
bash run_ALeSeC.sh
```

BRIGHT with Diver:

```bash
PYTHON=/root/miniconda3/envs/diver/bin/python \
SUITE=bright \
DATA_ROOT=/lisl/data/BRIGHT_thinkqe \
DENSE_ENCODER_TYPE=diver \
DENSE_ENCODER=/lisl/model/Diver-Retriever-4B \
GENERATION_MODEL=/lisl/model/DeepSeek-R1-Distill-Qwen-14B \
DOMAINS="biology economics robotics earth_science sustainable_living psychology stackoverflow" \
bash run_ALeSeC.sh
```

Useful knobs:

```bash
NUM_INTERACTION=3
KEEP_PASSAGE_NUM=10
HITS=10
GEN_NUM=2
TAU=0.1
GAMMA=2.0
ALPHA_MIN=0.1
CUDA_VISIBLE_DEVICES=0,1,2
DENSE_DEVICE=cuda:1
```

## Evaluate

Evaluate a run with ordinary Recall@100:

```bash
python eval.py \
  --qrels /lisl/data/BEIR_thinkqe/pyserini_qrels/nfcorpus.tsv \
  --run outputs/DeepSeek-R1-Distill-Qwen-14B_diver/nfcorpus/round3_merged.trec \
  --k 100
```

For TREC-COVID, also report capped recall:

```bash
python eval.py \
  --qrels /lisl/data/BEIR_thinkqe/pyserini_qrels/trec-covid.tsv \
  --run outputs/DeepSeek-R1-Distill-Qwen-14B_diver/trec-covid/round3_merged.trec \
  --k 100 \
  --recall-cap
```

If a local `trec_eval` binary is available, pass it to add MAP/NDCG/trec_eval recall:

```bash
python eval.py \
  --qrels /lisl/data/BEIR_thinkqe/pyserini_qrels/scifact.tsv \
  --run outputs/run/scifact/round3_merged.trec \
  --trec-eval /lisl/trec_eval-9.0.8/trec_eval
```

## Metric Notes

Use `NDCG@10` as the main BEIR-style ranking metric and ordinary `Recall@100` as the default recall metric. For TREC-COVID, report `RecallCap@100` (`R_cap@100`) as an additional comparable metric because many queries have more than 100 relevant documents.
