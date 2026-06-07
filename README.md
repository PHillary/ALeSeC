# ALeSeC

ALeSeC is the cleaned entry point for the iterative sparse+dense query expansion and JS-divergence merge workflow. The main program is `ALeSeC.py`, copied from the working `merge_js.py` implementation.

## Directory

```text
ALeSeC/
  ALeSeC.py              # main retrieval loop
  eval.py                # TREC run evaluator, including RecallCap
  requirements.txt
  prompts.py
  beir/                  # BEIR data preparation helpers
  bright/                # BRIGHT preparation and Diver indexing helpers
  utils/
  vllm_server/
```

## Environment

Use Python 3.10+ with Java available for Pyserini.

```bash
cd .
python -m pip install -r requirements.txt
export JAVA_HOME=<JAVA_HOME>
export JVM_PATH=<JAVA_HOME>/lib/server/libjvm.so
```

Start `vllm` according to your local model setup before running ALeSeC.

## Data Layout

Both BEIR and BRIGHT are expected in Pyserini-ready form:

```text
DATA_ROOT/
  pyserini_indexes/<dataset>/              # sparse Lucene index
  pyserini_queries/<dataset>.tsv           # qid<TAB>query
  pyserini_qrels/<dataset>.tsv             # qid 0 docid relevance
  pyserini_diver_indexes/<dataset>/        # FAISS index + docid for Diver
```

Current local examples:

```text
data/BEIR_ALeSeC
data/BRIGHT_ALeSeC
```

## Prepare BEIR Data

BEIR now has its own helper directory, matching the BRIGHT workflow:

```bash
cd beir
python prepare_beir.py \
  --raw-root <BEIR_RAW_ROOT> \
  --output-root ../data/BEIR_ALeSeC \
  --datasets scifact nfcorpus dbpedia-entity trec-covid

DATA_ROOT=../data/BEIR_ALeSeC \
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
cd beir
DATA_ROOT=../data/BEIR_ALeSeC \
DOMAINS="scifact nfcorpus dbpedia-entity trec-covid" \
MODEL=../models/Diver-Retriever-4B \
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

More details are in `beir/README.md`.

## Prepare BRIGHT Data

BRIGHT has its own helper directory, matching the BEIR workflow but using only Diver for dense indexes:

```bash
cd bright
python prepare_bright.py \
  --raw-root ../data/BRIGHT \
  --output-root ../data/BRIGHT_ALeSeC \
  --domains biology earth_science economics psychology robotics stackoverflow sustainable_living

DATA_ROOT=../data/BRIGHT_ALeSeC \
DOMAINS="biology earth_science economics psychology robotics stackoverflow sustainable_living" \
bash build_sparse_indexes.sh

DATA_ROOT=../data/BRIGHT_ALeSeC \
DOMAINS="biology earth_science economics psychology robotics stackoverflow sustainable_living" \
MODEL=../models/Diver-Retriever-4B \
DEVICE=cuda:0 \
BATCH_SIZE=32 \
MAX_LENGTH=4096 \
bash build_dense_indexes.sh
```

Outputs follow the same layout:

```text
data/BRIGHT_ALeSeC/raw_corpus_<domain>/corpus.jsonl
data/BRIGHT_ALeSeC/pyserini_indexes/<domain>
data/BRIGHT_ALeSeC/pyserini_queries/<domain>.tsv
data/BRIGHT_ALeSeC/pyserini_qrels/<domain>.tsv
data/BRIGHT_ALeSeC/pyserini_diver_indexes/<domain>/index
data/BRIGHT_ALeSeC/pyserini_diver_indexes/<domain>/docid
```

More details are in `bright/README.md`.

## Run ALeSeC

Run one dataset directly with `ALeSeC.py`. Adjust the dataset name, GPU ids, model paths, and output directory as needed.

```bash
python ALeSeC.py \
  --index data/BEIR_ALeSeC/pyserini_indexes/scifact \
  --dense-index data/BEIR_ALeSeC/pyserini_diver_indexes/scifact \
  --dense-encoder models/Diver-Retriever-4B \
  --dense-encoder-type diver \
  --dense-device cuda:2 \
  --dense-max-length 512 \
  --topics data/BEIR_ALeSeC/pyserini_queries/scifact.tsv \
  --topics-format default \
  --qrels data/BEIR_ALeSeC/pyserini_qrels/scifact.tsv \
  --output_dir outputs/DeepSeek-R1-Distill-Qwen-14B_diver/scifact \
  --generation_model models/DeepSeek-R1-Distill-Qwen-14B \
  --generation_backend vllm \
  --generation_device cuda:0 \
  --num_interaction 3 \
  --keep_passage_num 10 \
  --hits 10 \
  --temperature 0.7 \
  --max_demo_len 512 \
  --gen_num 2 \
  --tau 0.1 \
  --gamma 2.0 \
  --alpha_min 0.1
```

For BRIGHT, use the same command shape with `data/BRIGHT_ALeSeC` paths and a BRIGHT domain name.

## Evaluate

Evaluate a run with ordinary Recall@100:

```bash
python eval.py \
  --qrels data/BEIR_ALeSeC/pyserini_qrels/nfcorpus.tsv \
  --run outputs/DeepSeek-R1-Distill-Qwen-14B_diver/nfcorpus/round3_merged.trec \
  --k 100
```

For TREC-COVID, also report capped recall:

```bash
python eval.py \
  --qrels data/BEIR_ALeSeC/pyserini_qrels/trec-covid.tsv \
  --run outputs/DeepSeek-R1-Distill-Qwen-14B_diver/trec-covid/round3_merged.trec \
  --k 100 \
  --recall-cap
```

If a local `trec_eval` binary is available, pass it to add MAP/NDCG/trec_eval recall:

```bash
python eval.py \
  --qrels data/BEIR_ALeSeC/pyserini_qrels/scifact.tsv \
  --run outputs/run/scifact/round3_merged.trec \
  --trec-eval <TREC_EVAL_BIN>
```

## Metric Notes

Use `NDCG@10` as the main BEIR-style ranking metric and ordinary `Recall@100` as the default recall metric. For TREC-COVID, report `RecallCap@100` (`R_cap@100`) as an additional comparable metric because many queries have more than 100 relevant documents.
