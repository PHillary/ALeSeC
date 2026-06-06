#!/usr/bin/env python3
import argparse
import csv
import json
import os
import subprocess
from collections import defaultdict


def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4:
                qrels[parts[0]][parts[2]] = int(float(parts[3]))
    return qrels


def load_run(path, k):
    hits = defaultdict(list)
    seen = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            qid, docid = parts[0], parts[2]
            if docid in seen[qid] or len(hits[qid]) >= k:
                continue
            seen[qid].add(docid)
            hits[qid].append(docid)
    return hits


def mean_recall(qrels, run, k, rel_threshold=0):
    scores = []
    for qid, rels in qrels.items():
        relevant = {docid for docid, rel in rels.items() if rel > rel_threshold}
        if not relevant:
            continue
        retrieved = run.get(qid, [])[:k]
        scores.append(sum(1 for docid in retrieved if docid in relevant) / len(relevant))
    return sum(scores) / len(scores) * 100 if scores else 0.0


def mean_recall_cap(qrels, run, k, rel_threshold=0):
    scores = []
    for qid, rels in qrels.items():
        relevant = {docid for docid, rel in rels.items() if rel > rel_threshold}
        if not relevant:
            continue
        retrieved = run.get(qid, [])[:k]
        scores.append(sum(1 for docid in retrieved if docid in relevant) / min(k, len(relevant)))
    return sum(scores) / len(scores) * 100 if scores else 0.0


def parse_trec_eval_output(text):
    metrics = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "all":
            try:
                metrics[parts[0]] = float(parts[2])
            except ValueError:
                pass
    return metrics


def run_trec_eval(trec_eval, qrels, run_file):
    if not trec_eval:
        return {}
    cmd = [
        trec_eval,
        "-m", "map",
        "-m", "ndcg_cut.1,5,10,20,100",
        "-m", "recall.10,20,100,1000",
        qrels,
        run_file,
    ]
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    return parse_trec_eval_output(result.stdout)


def main():
    parser = argparse.ArgumentParser(description="Evaluate an ALeSeC TREC run.")
    parser.add_argument("--qrels", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--trec-eval", default=None, help="Optional path to trec_eval binary.")
    parser.add_argument("--recall-cap", action="store_true", help="Also report R_cap@k.")
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    run = load_run(args.run, args.k)
    metrics = run_trec_eval(args.trec_eval, args.qrels, args.run)

    metrics[f"recall@{args.k}_rel>0"] = mean_recall(qrels, run, args.k, rel_threshold=0)
    metrics[f"recall@{args.k}_rel>1"] = mean_recall(qrels, run, args.k, rel_threshold=1)
    if args.recall_cap:
        metrics[f"recall_cap@{args.k}_rel>0"] = mean_recall_cap(qrels, run, args.k, rel_threshold=0)
        metrics[f"recall_cap@{args.k}_rel>1"] = mean_recall_cap(qrels, run, args.k, rel_threshold=1)

    output = args.output or (args.run + ".metrics.json")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    csv_output = os.path.splitext(output)[0] + ".csv"
    with open(csv_output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key in sorted(metrics):
            writer.writerow([key, metrics[key]])

    print(output)
    print(csv_output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
