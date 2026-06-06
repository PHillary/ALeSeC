#!/bin/bash
set -euo pipefail

# =====================================================
# Build BEIR Dense Indexes for ReasonIR only
# 3 GPUs: split domains across GPUs 0, 1, 3
# =====================================================

export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$SCRIPT_DIR"
DATA_ROOT="/lisl/data/BEIR_thinkqe"
CORPUS_ROOT="/lisl/data"
MODEL_ROOT="/lisl/model"


LOG_DIR="$CODE_ROOT"
mkdir -p "$LOG_DIR"

GPU_MAX_USED_MB=2048

wait_for_gpu() {
    local GPU_ID=$1
    local USED_MB

    while true; do
        if USED_MB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID" 2>/dev/null); then
            USED_MB="${USED_MB//[[:space:]]/}"
            if [ "${USED_MB:-999999}" -le "$GPU_MAX_USED_MB" ]; then
                echo "GPU $GPU_ID is ready: ${USED_MB} MiB used"
                return 0
            fi
            echo "GPU $GPU_ID busy: ${USED_MB} MiB used; waiting 60s..."
            sleep 60
        else
            echo "Warning: nvidia-smi failed for GPU $GPU_ID; trying to launch anyway" >&2
            return 0
        fi
    done
}

# 函数：构建索引
build_model_index() {
    local GPU_ID=$1
    local MODEL_PATH=$2
    local MODEL_TYPE=$3
    local OUTPUT_FOLDER_NAME=$4
    local BATCH_SIZE=$5
    local MAX_LEN=$6

    local INDEX_ROOT="${DATA_ROOT}/${OUTPUT_FOLDER_NAME}"
    shift 6
    local DOMAINS=("$@")

    local DOMAIN_TAG
    DOMAIN_TAG="$(IFS=_; echo "${DOMAINS[*]}")"
    local LOG_FILE="${LOG_DIR}/build_some_index_${MODEL_TYPE}_${DOMAIN_TAG}.log"

    echo "########################################################"
    echo "Building Index for: $MODEL_TYPE"
    echo "   GPU: $GPU_ID"
    echo "   Model Path: $MODEL_PATH"
    echo "   Domains: ${DOMAINS[*]}"
    echo "   Output: $INDEX_ROOT"
    echo "   Batch Size: $BATCH_SIZE"
    echo "   Max Length: $MAX_LEN"
    echo "   Log: $LOG_FILE"
    echo "########################################################"

    if [ ! -d "$MODEL_PATH" ]; then
        echo "Error: Model path not found at $MODEL_PATH" >&2
        return 1
    fi

    wait_for_gpu "$GPU_ID"

    CUDA_VISIBLE_DEVICES="$GPU_ID" python "${CODE_ROOT}/build_some_index.py" \
        --corpus_root "$CORPUS_ROOT" \
        --index_root_base "$INDEX_ROOT" \
        --model_name "$MODEL_PATH" \
        --model_type "$MODEL_TYPE" \
        --batch_size "$BATCH_SIZE" \
        --device "cuda:0" \
        --max_length "$MAX_LEN" \
        --domains "${DOMAINS[@]}" \
        > "$LOG_FILE" 2>&1

    echo "Completed: $MODEL_TYPE"
}

# =====================================================
# 执行构建：只重跑 ReasonIR，按 domain 分配到 GPU 0/1/3
# =====================================================

REASONIR_MODEL="${MODEL_ROOT}/ReasonIR-8B"
REASONIR_OUTPUT="pyserini_reasonir_beir_indexes"
REASONIR_BATCH_SIZE=8
REASONIR_MAX_LEN=4096

build_model_index 0 "$REASONIR_MODEL" "reasonir" "$REASONIR_OUTPUT" "$REASONIR_BATCH_SIZE" "$REASONIR_MAX_LEN" \
    "dbpedia-entity" &
PID_REASONIR_GPU0=$!

build_model_index 1 "$REASONIR_MODEL" "reasonir" "$REASONIR_OUTPUT" "$REASONIR_BATCH_SIZE" "$REASONIR_MAX_LEN" \
    "scifact" "nfcorpus" &
PID_REASONIR_GPU1=$!

build_model_index 3 "$REASONIR_MODEL" "reasonir" "$REASONIR_OUTPUT" "$REASONIR_BATCH_SIZE" "$REASONIR_MAX_LEN" \
    "trec-covid" &
PID_REASONIR_GPU3=$!

FAIL=0

wait "$PID_REASONIR_GPU0" || FAIL=1
wait "$PID_REASONIR_GPU1" || FAIL=1
wait "$PID_REASONIR_GPU3" || FAIL=1

if [ "$FAIL" -ne 0 ]; then
    echo "One or more indexing jobs failed. Check logs in: $LOG_DIR" >&2
    exit 1
fi

echo "ReasonIR BEIR indexes built successfully. Logs: $LOG_DIR"
