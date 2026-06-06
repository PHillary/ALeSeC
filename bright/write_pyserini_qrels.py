# Original source: https://github.com/ielab/llm-rankers/tree/main/Rank-R1/bright
#
# This script writes the qrels for BRIGHT datasets.
#

from datasets import load_dataset
from tqdm import tqdm
import os

dataset_path = "/mnt/data2/lisl/data/BRIGHT"

bright_queries = load_dataset(dataset_path, 'examples') 
splits = list(bright_queries.keys())

output_dir = "/mnt/data2/lisl/data/BRIGHT_thinkqe/pyserini_qrels"
os.makedirs(output_dir, exist_ok=True)

for split in splits:
    queries = bright_queries[split]
    print(split)
    with open(f'{output_dir}/{split}.tsv', 'w') as f:
        for query in tqdm(queries):
            query_id = query['id']
            positive_doc_ids = query['gold_ids']
            for doc_id in set(positive_doc_ids):
                doc_id = doc_id.replace(' ', '_')
                f.write(f'{query_id}\t0\t{doc_id}\t1\n')