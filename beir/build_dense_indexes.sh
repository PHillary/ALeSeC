set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_ROOT="${DATA_ROOT:-../data/BEIR_ALeSeC}"
DOMAINS="${DOMAINS:-scifact nfcorpus dbpedia-entity trec-covid}"
MODEL="${MODEL:-../models/Diver-Retriever-4B}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_LENGTH="${MAX_LENGTH:-512}"
INDEX_ROOT="${INDEX_ROOT:-}"

cmd=(
  python build_dense_indexes.py
  --data-root "${DATA_ROOT}"
  --datasets ${DOMAINS}
  --model "${MODEL}"
  --encoder-type diver
  --device "${DEVICE}"
  --batch-size "${BATCH_SIZE}"
  --max-length "${MAX_LENGTH}"
  --skip-existing
)

if [[ -n "${INDEX_ROOT}" ]]; then
  cmd+=(--index-root "${INDEX_ROOT}")
fi

"${cmd[@]}"
