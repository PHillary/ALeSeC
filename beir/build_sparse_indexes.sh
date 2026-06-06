#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/lisl/data/BEIR_thinkqe}"
DOMAINS="${DOMAINS:-scifact nfcorpus dbpedia-entity trec-covid}"
THREADS="${THREADS:-16}"

for domain in ${DOMAINS}; do
  input_dir="${DATA_ROOT}/raw_corpus_${domain}"
  index_dir="${DATA_ROOT}/pyserini_indexes/${domain}"

  if [[ ! -f "${input_dir}/corpus.jsonl" ]]; then
    echo "[beir] skip ${domain}: missing ${input_dir}/corpus.jsonl"
    continue
  fi

  mkdir -p "$(dirname "${index_dir}")"
  echo "[beir] indexing ${domain}"
  python -m pyserini.index.lucene \
    --collection JsonCollection \
    --input "${input_dir}" \
    --index "${index_dir}" \
    --generator DefaultLuceneDocumentGenerator \
    --threads "${THREADS}" \
    --storeRaw
done
