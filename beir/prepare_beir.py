#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def normalize_text(text):
    return " ".join((text or "").replace("\t", " ").split())


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def convert_corpus(dataset_dir, output_root, dataset):
    input_path = dataset_dir / "corpus.jsonl"
    output_dir = output_root / f"raw_corpus_{dataset}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "corpus.jsonl"

    count = 0
    with output_path.open("w", encoding="utf-8") as out:
        for record in read_jsonl(input_path):
            docid = str(record.get("_id", record.get("id", "")))
            title = normalize_text(record.get("title", ""))
            text = normalize_text(record.get("text", record.get("contents", "")))
            contents = f"{title} {text}".strip() if title else text
            out.write(json.dumps({"id": docid, "contents": contents}, ensure_ascii=False) + "\n")
            count += 1
    return output_path, count


def convert_queries(dataset_dir, output_root, dataset):
    input_path = dataset_dir / "queries.jsonl"
    output_dir = output_root / "pyserini_queries"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset}.tsv"

    count = 0
    with output_path.open("w", encoding="utf-8") as out:
        for record in read_jsonl(input_path):
            qid = str(record.get("_id", record.get("id", "")))
            query = normalize_text(record.get("text", record.get("query", "")))
            out.write(f"{qid}\t{query}\n")
            count += 1
    return output_path, count


def convert_qrels(dataset_dir, output_root, dataset, split):
    candidates = [
        dataset_dir / "qrels" / f"{split}.tsv",
        dataset_dir / "qrels" / f"{split}.txt",
        dataset_dir / f"qrels.{split}.tsv",
    ]
    input_path = next((path for path in candidates if path.exists()), None)
    if input_path is None:
        raise FileNotFoundError(f"No qrels file found for {dataset}; tried: {candidates}")

    output_dir = output_root / "pyserini_qrels"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{dataset}.tsv"

    count = 0
    with input_path.open("r", encoding="utf-8") as inp, output_path.open("w", encoding="utf-8") as out:
        reader = csv.reader(inp, delimiter="\t")
        header = next(reader, None)
        if header is None:
            return output_path, 0
        header_lc = [h.lower() for h in header]
        has_header = "query-id" in header_lc or "corpus-id" in header_lc or "score" in header_lc
        rows = reader if has_header else [header] + list(reader)
        for row in rows:
            if len(row) < 3:
                continue
            if has_header:
                values = dict(zip(header_lc, row))
                qid = values.get("query-id") or values.get("qid") or row[0]
                docid = values.get("corpus-id") or values.get("docid") or row[1]
                score = values.get("score") or values.get("relevance") or row[2]
            else:
                qid, docid, score = row[0], row[1], row[2]
            out.write(f"{qid} 0 {docid} {score}\n")
            count += 1
    return output_path, count


def main():
    parser = argparse.ArgumentParser(description="Convert BEIR datasets to ALeSeC/Pyserini layout.")
    parser.add_argument("--raw-root", required=True, help="Directory containing extracted BEIR datasets.")
    parser.add_argument("--output-root", required=True, help="Output root, e.g. /lisl/data/BEIR_thinkqe.")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--qrels-split", default="test")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        dataset_dir = raw_root / dataset
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Missing dataset directory: {dataset_dir}")
        corpus_path, corpus_count = convert_corpus(dataset_dir, output_root, dataset)
        query_path, query_count = convert_queries(dataset_dir, output_root, dataset)
        qrels_path, qrels_count = convert_qrels(dataset_dir, output_root, dataset, args.qrels_split)
        print(
            f"{dataset}: corpus={corpus_count} -> {corpus_path}; "
            f"queries={query_count} -> {query_path}; qrels={qrels_count} -> {qrels_path}"
        )


if __name__ == "__main__":
    main()
