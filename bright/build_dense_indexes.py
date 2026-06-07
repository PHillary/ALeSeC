import argparse
import json
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm

from diver_encoder import DiverEncoder


DEFAULT_DOMAINS = [
    "biology",
    "earth_science",
    "economics",
    "psychology",
    "robotics",
    "stackoverflow",
    "sustainable_living",
    "pony",
    "leetcode",
    "aops",
    "theoremqa_theorems",
    "theoremqa_questions",
]


def candidate_corpus_paths(data_root, domain):
    data_root = Path(data_root)
    return [
        data_root / f"raw_corpus_{domain}" / "corpus.jsonl",
        data_root / "pyserini_corpus" / domain / f"{domain}.jsonl",
        data_root / "pyserini_corpus" / domain / "corpus.jsonl",
    ]


def read_corpus(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docid = obj.get("id", obj.get("_id"))
            if docid is None:
                continue
            text = obj.get("contents") or obj.get("text") or obj.get("content") or ""
            yield str(docid), text


def build_dataset_index(args, domain):
    corpus_path = next((path for path in candidate_corpus_paths(args.data_root, domain) if path.exists()), None)
    if corpus_path is None:
        tried = ", ".join(str(path) for path in candidate_corpus_paths(args.data_root, domain))
        raise FileNotFoundError(f"Missing corpus for {domain}; tried: {tried}")

    output_dir = Path(args.index_root) / domain
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index"
    docid_path = output_dir / "docid"

    if args.skip_existing and index_path.exists() and docid_path.exists():
        print(f"[bright-dense] skip {domain}: existing index at {output_dir}")
        return

    encoder = DiverEncoder(args.model, device=args.device)
    index = None
    docids = []
    batch_ids = []
    batch_texts = []

    for docid, text in tqdm(read_corpus(corpus_path), desc=f"encoding {domain}"):
        batch_ids.append(docid)
        batch_texts.append(text)
        if len(batch_texts) < args.batch_size:
            continue

        vectors = encoder.encode(batch_texts, max_length=args.max_length)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        docids.extend(batch_ids)
        batch_ids = []
        batch_texts = []

    if batch_texts:
        vectors = encoder.encode(batch_texts, max_length=args.max_length)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        docids.extend(batch_ids)

    if index is None:
        raise RuntimeError(f"No documents encoded for {domain}")

    faiss.write_index(index, str(index_path))
    with docid_path.open("w", encoding="utf-8") as f:
        for docid in docids:
            f.write(f"{docid}\n")

    print(f"[bright-dense] {domain}: docs={len(docids)} dim={index.d} -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build BRIGHT Diver FAISS indexes for ALeSeC.")
    parser.add_argument("--data-root", default="../data/BRIGHT_ALeSeC")
    parser.add_argument("--domains", "--datasets", nargs="+", default=DEFAULT_DOMAINS)
    parser.add_argument("--model", default="../models/Diver-Retriever-4B", help="Path or HF name of the Diver encoder.")
    parser.add_argument("--encoder-type", default="diver", choices=["diver"], help="Compatibility argument; only Diver is supported.")
    parser.add_argument("--index-root", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.index_root is None:
        args.index_root = str(Path(args.data_root) / "pyserini_diver_indexes")

    for domain in args.domains:
        build_dataset_index(args, domain)


if __name__ == "__main__":
    main()
