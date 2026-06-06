#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/lisl/data/BEIR_thinkqe}"
DOMAINS="${DOMAINS:-scifact nfcorpus dbpedia-entity trec-covid}"
MODEL="${MODEL:-/lisl/model/Diver-Retriever-4B}"
ENCODER_TYPE="${ENCODER_TYPE:-diver}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_LENGTH="${MAX_LENGTH:-512}"
INDEX_ROOT="${INDEX_ROOT:-}"
QUERY_INSTRUCTION="${QUERY_INSTRUCTION:-}"

cmd=(
  python build_dense_indexes.py
  --data-root "${DATA_ROOT}"
  --datasets ${DOMAINS}
  --model "${MODEL}"
  --encoder-type "${ENCODER_TYPE}"
  --device "${DEVICE}"
  --batch-size "${BATCH_SIZE}"
  --max-length "${MAX_LENGTH}"
  --skip-existing
)

if [[ -n "${INDEX_ROOT}" ]]; then
  cmd+=(--index-root "${INDEX_ROOT}")
fi

if [[ -n "${QUERY_INSTRUCTION}" ]]; then
  cmd+=(--query-instruction "${QUERY_INSTRUCTION}")
fi

"${cmd[@]}"
