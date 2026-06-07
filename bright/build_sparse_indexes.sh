set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATA_ROOT="${DATA_ROOT:-../data/BRIGHT_ALeSeC}"
DOMAINS="${DOMAINS:-biology earth_science economics psychology robotics stackoverflow sustainable_living pony leetcode aops theoremqa_theorems theoremqa_questions}"
THREADS="${THREADS:-16}"

for domain in ${DOMAINS}; do
  input_dir="${DATA_ROOT}/raw_corpus_${domain}"
  index_dir="${DATA_ROOT}/pyserini_indexes/${domain}"

  if [[ ! -f "${input_dir}/corpus.jsonl" ]]; then
    legacy_input_dir="${DATA_ROOT}/pyserini_corpus/${domain}"
    if [[ -f "${legacy_input_dir}/${domain}.jsonl" || -f "${legacy_input_dir}/corpus.jsonl" ]]; then
      input_dir="${legacy_input_dir}"
    else
      echo "[bright] skip ${domain}: missing ${input_dir}/corpus.jsonl"
      continue
    fi
  fi

  mkdir -p "$(dirname "${index_dir}")"
  echo "[bright] indexing ${domain}"
  python -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "${input_dir}" \
    --index "${index_dir}" \
    --generator DefaultLuceneDocumentGenerator \
    --threads "${THREADS}" \
    --storeRaw
done
