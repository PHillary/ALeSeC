#!/usr/bin/env bash
set -euo pipefail

export PYTHONIOENCODING="${PYTHONIOENCODING:-utf-8}"
export LANG="${LANG:-en_US.UTF-8}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export JAVA_HOME="${JAVA_HOME:-/lisl/jdk-21.0.9}"
export JVM_PATH="${JVM_PATH:-${JAVA_HOME}/lib/server/libjvm.so}"
export PATH="${JAVA_HOME}/bin:${PATH}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-none}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

SUITE="${SUITE:-beir}"
DATA_ROOT="${DATA_ROOT:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs}"
MODEL_ROOT="${MODEL_ROOT:-/lisl/model}"

GENERATION_MODEL="${GENERATION_MODEL:-${MODEL_ROOT}/DeepSeek-R1-Distill-Qwen-14B}"
GENERATION_BACKEND="${GENERATION_BACKEND:-vllm}"
GENERATION_BASE_URL="${GENERATION_BASE_URL:-http://127.0.0.1:8000/v1}"
GENERATION_DEVICE="${GENERATION_DEVICE:-cuda:0}"

DENSE_ENCODER_TYPE="${DENSE_ENCODER_TYPE:-diver}"
DENSE_ENCODER="${DENSE_ENCODER:-${MODEL_ROOT}/Diver-Retriever-4B}"
DENSE_DEVICE="${DENSE_DEVICE:-cuda:0}"
DENSE_MAX_LENGTH="${DENSE_MAX_LENGTH:-512}"
QUERY_INSTRUCTION="${QUERY_INSTRUCTION:-}"

NUM_INTERACTION="${NUM_INTERACTION:-3}"
KEEP_PASSAGE_NUM="${KEEP_PASSAGE_NUM:-10}"
HITS="${HITS:-10}"
GEN_NUM="${GEN_NUM:-2}"
TEMPERATURE="${TEMPERATURE:-0.7}"
MAX_DEMO_LEN="${MAX_DEMO_LEN:-512}"
TAU="${TAU:-0.1}"
GAMMA="${GAMMA:-2.0}"
ALPHA_MIN="${ALPHA_MIN:-0.1}"

if [[ "${SUITE}" == "beir" ]]; then
  DATA_ROOT="${DATA_ROOT:-/lisl/data/BEIR_thinkqe}"
  DOMAINS="${DOMAINS:-scifact nfcorpus dbpedia-entity trec-covid}"
  DENSE_INDEX_DIR_NAME="${DENSE_INDEX_DIR_NAME:-pyserini_diver_indexes}"
elif [[ "${SUITE}" == "bright" ]]; then
  DATA_ROOT="${DATA_ROOT:-/lisl/data/BRIGHT_thinkqe}"
  DOMAINS="${DOMAINS:-biology economics robotics earth_science sustainable_living psychology stackoverflow}"
  DENSE_INDEX_DIR_NAME="${DENSE_INDEX_DIR_NAME:-pyserini_diver_indexes}"
else
  echo "Unsupported SUITE=${SUITE}; use beir or bright." >&2
  exit 2
fi

SPARSE_INDEX_DIR="${SPARSE_INDEX_DIR:-${DATA_ROOT}/pyserini_indexes}"
DENSE_INDEX_DIR="${DENSE_INDEX_DIR:-${DATA_ROOT}/${DENSE_INDEX_DIR_NAME}}"
QUERY_DIR="${QUERY_DIR:-${DATA_ROOT}/pyserini_queries}"
QRELS_DIR="${QRELS_DIR:-${DATA_ROOT}/pyserini_qrels}"
RUN_NAME="${RUN_NAME:-$(basename "${GENERATION_MODEL}")_${DENSE_ENCODER_TYPE}}"
LOG_ROOT="${LOG_ROOT:-${OUTPUT_ROOT}/logs/${RUN_NAME}_$(date +%Y%m%d_%H%M%S)}"
RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-${OUTPUT_ROOT}/${RUN_NAME}}"

mkdir -p "${RUN_OUTPUT_ROOT}" "${LOG_ROOT}"

echo "[ALeSeC] suite=${SUITE}"
echo "[ALeSeC] data_root=${DATA_ROOT}"
echo "[ALeSeC] output_root=${RUN_OUTPUT_ROOT}"
echo "[ALeSeC] domains=${DOMAINS}"

for domain in ${DOMAINS}; do
  sparse_index="${SPARSE_INDEX_DIR}/${domain}"
  dense_index="${DENSE_INDEX_DIR}/${domain}"
  topics="${QUERY_DIR}/${domain}.tsv"
  qrels="${QRELS_DIR}/${domain}.tsv"
  out_dir="${RUN_OUTPUT_ROOT}/${domain}"
  log_file="${LOG_ROOT}/${domain}.log"

  if [[ ! -d "${sparse_index}" ]]; then
    echo "[ALeSeC] skip ${domain}: missing sparse index ${sparse_index}"
    continue
  fi
  if [[ ! -d "${dense_index}" ]]; then
    echo "[ALeSeC] skip ${domain}: missing dense index ${dense_index}"
    continue
  fi
  if [[ ! -f "${topics}" || ! -f "${qrels}" ]]; then
    echo "[ALeSeC] skip ${domain}: missing topics or qrels"
    continue
  fi

  mkdir -p "${out_dir}"
  echo "[ALeSeC] start ${domain}"

  cmd=(
    "${PYTHON}" "${SCRIPT_DIR}/ALeSeC.py"
    --index "${sparse_index}"
    --dense-index "${dense_index}"
    --dense-encoder "${DENSE_ENCODER}"
    --dense-encoder-type "${DENSE_ENCODER_TYPE}"
    --dense-device "${DENSE_DEVICE}"
    --dense-max-length "${DENSE_MAX_LENGTH}"
    --topics "${topics}"
    --topics-format default
    --qrels "${qrels}"
    --output_dir "${out_dir}"
    --generation_model "${GENERATION_MODEL}"
    --generation_backend "${GENERATION_BACKEND}"
    --generation_device "${GENERATION_DEVICE}"
    --generation_base_url "${GENERATION_BASE_URL}"
    --num_interaction "${NUM_INTERACTION}"
    --keep_passage_num "${KEEP_PASSAGE_NUM}"
    --hits "${HITS}"
    --trec_python_path "${PYTHON}"
    --temperature "${TEMPERATURE}"
    --answer_key contents
    --disable_bm25_param
    --output-format trec
    --max_demo_len "${MAX_DEMO_LEN}"
    --gen_num "${GEN_NUM}"
    --tau "${TAU}"
    --gamma "${GAMMA}"
    --alpha_min "${ALPHA_MIN}"
  )

  if [[ -n "${QUERY_INSTRUCTION}" ]]; then
    cmd+=(--query_instruction "${QUERY_INSTRUCTION}")
  fi

  "${cmd[@]}" > "${log_file}" 2>&1
  echo "[ALeSeC] finish ${domain}; log=${log_file}"
done

echo "[ALeSeC] all done"
