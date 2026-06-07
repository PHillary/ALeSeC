import argparse
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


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


def normalize_text(text):
    return " ".join((text or "").replace("\t", " ").split())


def normalize_docid(docid):
    return str(docid).replace(" ", "_")


def selected_splits(dataset_dict, domains):
    available = list(dataset_dict.keys())
    selected = domains or available
    missing = [domain for domain in selected if domain not in dataset_dict]
    if missing:
        raise ValueError(f"Missing BRIGHT domains: {missing}; available: {available}")
    return selected


def convert_corpus(raw_root, output_root, domains=None, legacy_corpus_layout=False):
    bright_corpus = load_dataset(str(raw_root), "documents")
    converted = {}

    for domain in selected_splits(bright_corpus, domains):
        raw_output_dir = output_root / f"raw_corpus_{domain}"
        raw_output_dir.mkdir(parents=True, exist_ok=True)
        raw_output_path = raw_output_dir / "corpus.jsonl"

        legacy_output = None
        if legacy_corpus_layout:
            legacy_output_dir = output_root / "pyserini_corpus" / domain
            legacy_output_dir.mkdir(parents=True, exist_ok=True)
            legacy_output = (legacy_output_dir / f"{domain}.jsonl").open("w", encoding="utf-8")

        seen_docids = set()
        count = 0
        try:
            with raw_output_path.open("w", encoding="utf-8") as out:
                for doc in tqdm(bright_corpus[domain], desc=f"corpus {domain}"):
                    docid = normalize_docid(doc["id"])
                    if docid in seen_docids:
                        print(f"[bright] duplicate document id skipped: {docid}")
                        continue
                    seen_docids.add(docid)
                    record = {"id": docid, "contents": normalize_text(doc.get("content", ""))}
                    line = json.dumps(record, ensure_ascii=False) + "\n"
                    out.write(line)
                    if legacy_output is not None:
                        legacy_output.write(line)
                    count += 1
        finally:
            if legacy_output is not None:
                legacy_output.close()

        converted[domain] = (raw_output_path, count)
    return converted


def convert_queries(raw_root, output_root, domains=None):
    bright_queries = load_dataset(str(raw_root), "examples")
    output_dir = output_root / "pyserini_queries"
    output_dir.mkdir(parents=True, exist_ok=True)
    converted = {}

    for domain in selected_splits(bright_queries, domains):
        output_path = output_dir / f"{domain}.tsv"
        count = 0
        with output_path.open("w", encoding="utf-8") as out:
            for query in tqdm(bright_queries[domain], desc=f"queries {domain}"):
                out.write(f"{query['id']}\t{normalize_text(query.get('query', ''))}\n")
                count += 1
        converted[domain] = (output_path, count)
    return converted


def convert_qrels(raw_root, output_root, domains=None):
    bright_queries = load_dataset(str(raw_root), "examples")
    output_dir = output_root / "pyserini_qrels"
    output_dir.mkdir(parents=True, exist_ok=True)
    converted = {}

    for domain in selected_splits(bright_queries, domains):
        output_path = output_dir / f"{domain}.tsv"
        count = 0
        with output_path.open("w", encoding="utf-8") as out:
            for query in tqdm(bright_queries[domain], desc=f"qrels {domain}"):
                qid = str(query["id"])
                for docid in sorted({normalize_docid(docid) for docid in query.get("gold_ids", [])}):
                    out.write(f"{qid} 0 {docid} 1\n")
                    count += 1
        converted[domain] = (output_path, count)
    return converted


def main():
    parser = argparse.ArgumentParser(description="Convert BRIGHT data to the ALeSeC/Pyserini layout.")
    parser.add_argument("--raw-root", default="../data/BRIGHT", help="BRIGHT dataset path accepted by datasets.load_dataset.")
    parser.add_argument("--output-root", default="../data/BRIGHT_ALeSeC", help="Output root for converted files.")
    parser.add_argument("--domains", nargs="+", default=None, help="BRIGHT domains to convert. Defaults to all available domains.")
    parser.add_argument("--only", nargs="+", choices=["corpus", "queries", "qrels"], default=["corpus", "queries", "qrels"])
    parser.add_argument("--legacy-corpus-layout", action="store_true", help="Also write pyserini_corpus/<domain>/<domain>.jsonl.")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if "corpus" in args.only:
        for domain, (path, count) in convert_corpus(raw_root, output_root, args.domains, args.legacy_corpus_layout).items():
            print(f"{domain}: corpus={count} -> {path}")
    if "queries" in args.only:
        for domain, (path, count) in convert_queries(raw_root, output_root, args.domains).items():
            print(f"{domain}: queries={count} -> {path}")
    if "qrels" in args.only:
        for domain, (path, count) in convert_qrels(raw_root, output_root, args.domains).items():
            print(f"{domain}: qrels={count} -> {path}")


if __name__ == "__main__":
    main()
