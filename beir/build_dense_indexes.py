#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
BRIGHT_DIR = PROJECT_ROOT / "bright"
sys.path.insert(0, str(BRIGHT_DIR))

from diver_encoder import DiverEncoder  # noqa: E402
from universal_encoder import UniversalEncoder  # noqa: E402


DEFAULT_INDEX_DIRS = {
    "diver": "pyserini_diver_indexes",
    "bge-reasoner": "pyserini_bge_reasoner_beir_indexes",
    "bge-m3": "pyserini_bge_m3_beir_indexes",
    "gte": "pyserini_gte_large_beir_indexes",
    "reasonir": "pyserini_reasonir_beir_indexes",
}


def read_corpus(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docid = str(obj.get("id", obj.get("_id", "")))
            text = obj.get("contents") or obj.get("text") or ""
            yield docid, text


def encode_batch(encoder, encoder_type, texts, max_length):
    if encoder_type == "diver":
        return encoder.encode(texts, max_length=max_length)
    return encoder.encode(texts, is_query=False)


def build_dataset_index(args, dataset):
    corpus_path = Path(args.data_root) / f"raw_corpus_{dataset}" / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(f"Missing corpus: {corpus_path}")

    index_root = Path(args.index_root)
    output_dir = index_root / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index"
    docid_path = output_dir / "docid"

    if args.skip_existing and index_path.exists() and docid_path.exists():
        print(f"[beir-dense] skip {dataset}: existing index at {output_dir}")
        return

    if args.encoder_type == "diver":
        encoder = DiverEncoder(args.model, device=args.device)
    else:
        encoder = UniversalEncoder(
            model_name=args.model,
            model_type=args.encoder_type,
            device=args.device,
            max_length=args.max_length,
            query_instruction=args.query_instruction,
        )

    index = None
    docids = []
    batch_ids = []
    batch_texts = []

    for docid, text in tqdm(read_corpus(corpus_path), desc=f"encoding {dataset}"):
        batch_ids.append(docid)
        batch_texts.append(text)
        if len(batch_texts) < args.batch_size:
            continue

        vectors = encode_batch(encoder, args.encoder_type, batch_texts, args.max_length)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        docids.extend(batch_ids)
        batch_ids = []
        batch_texts = []

    if batch_texts:
        vectors = encode_batch(encoder, args.encoder_type, batch_texts, args.max_length)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        docids.extend(batch_ids)

    if index is None:
        raise RuntimeError(f"No documents encoded for {dataset}")

    faiss.write_index(index, str(index_path))
    with docid_path.open("w", encoding="utf-8") as f:
        for docid in docids:
            f.write(f"{docid}\n")

    print(f"[beir-dense] {dataset}: docs={len(docids)} dim={index.d} -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build BEIR dense FAISS indexes for ALeSeC.")
    parser.add_argument("--data-root", default="/lisl/data/BEIR_thinkqe")
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "dbpedia-entity", "trec-covid"])
    parser.add_argument("--model", required=True, help="Path or HF name of the dense encoder.")
    parser.add_argument(
        "--encoder-type",
        required=True,
        choices=["diver", "bge-reasoner", "bge-m3", "gte", "e5", "bert", "reasonir", "stella"],
    )
    parser.add_argument("--index-root", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--query-instruction", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.index_root is None:
        dirname = DEFAULT_INDEX_DIRS.get(args.encoder_type, f"pyserini_{args.encoder_type}_beir_indexes")
        args.index_root = str(Path(args.data_root) / dirname)

    for dataset in args.datasets:
        build_dataset_index(args, dataset)


if __name__ == "__main__":
    main()
