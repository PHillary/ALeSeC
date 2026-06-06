import os

import pytrec_eval


class TrecEvaluator(object):
    def __init__(self, python_interpreter="python3", verbose=False):
        self.base_cmd = f"{python_interpreter} -m pyserini.eval.trec_eval"
        self.verbose = verbose

    def extract_from_stdout(self, p):
        last_line = None
        for line in p.readlines():
            last_line = line
        metric = float(last_line.split("\t")[-1].strip())
        return metric
    """
    def calc_trec_metric(self, cmd, qrels_name, trec_name, ):
        final_cmd = f"{self.base_cmd} -c {cmd} {qrels_name} {trec_name}"
        print(f"run {final_cmd}")
        p = os.popen(final_cmd)
        return self.extract_from_stdout(p)
    """
    def calc_trec_metric(self, cmd, qrels_name, trec_name):
        # 1. 读取 qrels 文件
        qrels = {}
        with open(qrels_name, encoding='utf-8') as f:
            for line in f:
                qid, _, docid, rel = line.strip().split()
                qrels.setdefault(qid, {})[docid] = int(rel)

        # 2. 读取 trec 文件
        run = {}
        with open(trec_name, encoding='utf-8') as f:
            for line in f:
                qid, _, docid, rank, score, _ = line.strip().split()
                run.setdefault(qid, {})[docid] = float(score)

        # 3. 初始化评估器
        # 【关键修复】：这里必须把 . 替换成 _，保证 pytrec_eval 能正确识别 ndcg 和 recall
        metric = cmd.split()[-1].replace('ndcg_cut.', 'ndcg_cut_').replace('recall.', 'recall_')
        
        evaluator = pytrec_eval.RelevanceEvaluator(qrels, {metric})
        results = evaluator.evaluate(run)

        # 4. 平均指标
        mean_metric = sum(v[metric] for v in results.values()) / len(results)
        return mean_metric

    def predefined_msmarco_trec(self, qrels_name, trec_name):
        return {
            "map": self.calc_trec_metric("-l 2 -m map", qrels_name, trec_name, ) * 100,
            "ndcg@10": self.calc_trec_metric("-m ndcg_cut.10", qrels_name, trec_name, ) * 100,
            "recall@100": self.calc_trec_metric("-l 2 -m recall.100", qrels_name, trec_name, ) * 100,
            "recall@1000": self.calc_trec_metric("-l 2 -m recall.1000", qrels_name, trec_name, ) * 100,

            # for analyzing purpose
            "recall@1": self.calc_trec_metric("-l 2 -m recall.1", qrels_name, trec_name, ) * 100,
            "recall@5": self.calc_trec_metric("-l 2 -m recall.5", qrels_name, trec_name, ) * 100,
            "recall@10": self.calc_trec_metric("-l 2 -m recall.10", qrels_name, trec_name, ) * 100,
            "recall@20": self.calc_trec_metric("-l 2 -m recall.20", qrels_name, trec_name, ) * 100,
        }

    def predefined_bright_trec(self, qrels_name, trec_name):
        # Since there is no excluded_ids for the stackexchange domain, we do not filter the run files.
        return {
            "ndcg@1": self.calc_trec_metric("-m ndcg_cut.1", qrels_name, trec_name, ) * 100,
            "ndcg@5": self.calc_trec_metric("-m ndcg_cut.5", qrels_name, trec_name, ) * 100,
            "ndcg@10": self.calc_trec_metric("-m ndcg_cut.10", qrels_name, trec_name, ) * 100,
            "ndcg@20": self.calc_trec_metric("-m ndcg_cut.20", qrels_name, trec_name, ) * 100,
            "recall@100": self.calc_trec_metric("-m recall.100", qrels_name, trec_name, ) * 100,
        }
    
def calculate_retrieval_metrics(results, qrels, k_values=[1, 5, 10, 25]):
    # https://github.com/beir-cellar/beir/blob/f062f038c4bfd19a8ca942a9910b1e0d218759d4/beir/retrieval/evaluation.py#L66
    # follow evaluation from BEIR, which is just using the trec eval
    ndcg = {}
    _map = {}
    recall = {}
    precision = {}
    mrr = {"MRR": 0}

    for k in k_values:
        ndcg[f"NDCG@{k}"] = 0.0
        _map[f"MAP@{k}"] = 0.0
        recall[f"Recall@{k}"] = 0.0
        precision[f"P@{k}"] = 0.0

    map_string = "map_cut." + ",".join([str(k) for k in k_values])
    ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
    recall_string = "recall." + ",".join([str(k) for k in k_values])
    precision_string = "P." + ",".join([str(k) for k in k_values])

    # https://github.com/cvangysel/pytrec_eval/blob/master/examples/simple_cut.py
    # qrels = {qid: {'pid': [0/1] (relevance label)}}
    # results = {qid: {'pid': float (retriever score)}}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {map_string, ndcg_string, recall_string, precision_string, "recip_rank"})
    scores = evaluator.evaluate(results)

    for query_id in scores.keys():
        for k in k_values:
            ndcg[f"NDCG@{k}"] += scores[query_id]["ndcg_cut_" + str(k)]
            _map[f"MAP@{k}"] += scores[query_id]["map_cut_" + str(k)]
            recall[f"Recall@{k}"] += scores[query_id]["recall_" + str(k)]
            precision[f"P@{k}"] += scores[query_id]["P_" + str(k)]
        mrr["MRR"] += scores[query_id]["recip_rank"]

    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / len(scores), 5)
        _map[f"MAP@{k}"] = round(_map[f"MAP@{k}"] / len(scores), 5)
        recall[f"Recall@{k}"] = round(recall[f"Recall@{k}"] / len(scores), 5)
        precision[f"P@{k}"] = round(precision[f"P@{k}"] / len(scores), 5)
    mrr["MRR"] = round(mrr["MRR"] / len(scores), 5)

    # oracle reranker evaluation
    sorted_ids = {}
    top_100_ids = {}
    for query_id in results.keys():
        sorted_ids[query_id] = sorted(results[query_id].keys(), key=lambda x: results[query_id][x], reverse=True)
        top_100_ids[query_id] = set(sorted_ids[query_id][:100])
    oracle_results = {}
    for query_id in results.keys():
        oracle_results[query_id] = {}
        for doc_id in results[query_id].keys():
            if doc_id in top_100_ids[query_id] and query_id in qrels and doc_id in qrels[query_id]: # a doc is both top 100 and also in ground truth
                oracle_results[query_id][doc_id] = qrels[query_id][doc_id] # extract the score from ground truth
            else:
                oracle_results[query_id][doc_id] = 0
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {map_string, ndcg_string, recall_string, precision_string, "recip_rank"})
    oracle_scores = evaluator.evaluate(oracle_results)
    oracle_ndcg = {}
    for k in k_values:
        oracle_ndcg[f"Oracle NDCG@{k}"] = 0.0
    for query_id in oracle_scores.keys():
        for k in k_values:
            oracle_ndcg[f"Oracle NDCG@{k}"] += oracle_scores[query_id]["ndcg_cut_" + str(k)]
    for k in k_values:
        oracle_ndcg[f"Oracle NDCG@{k}"] = round(oracle_ndcg[f"Oracle NDCG@{k}"] / len(oracle_scores), 5)
    

    output = {**ndcg, **_map, **recall, **precision, **mrr, **oracle_ndcg}
    print(output)

    return output