# Original source: https://github.com/ielab/llm-rankers/tree/main/Rank-R1/bright
#
# This script writes the corpus for BRIGHT datasets.
#

from datasets import load_dataset
import json
from tqdm import tqdm
import os

dataset_path = "/mnt/data2/lisl/data/BRIGHT"

bright_corpus = load_dataset(dataset_path, 'documents') 
splits = list(bright_corpus.keys())

output_dir = "/mnt/data2/lisl/data/BRIGHT_thinkqe/pyserini_corpus"
os.makedirs(output_dir, exist_ok=True)

# (您的脚本上半部分 ... load_dataset, os.makedirs ... 保持不变)

print(splits)

for split in splits:
    exist_docids = set()
    os.makedirs(f'{output_dir}/{split}', exist_ok=True)
    corpus = bright_corpus[split]
    print(split)
    
    # --- 修改点 1: 在 open() 中添加 encoding='ascii' ---
    with open(f'{output_dir}/{split}/{split}.jsonl', 'w', encoding='ascii') as f:
        for doc in tqdm(corpus):
            id_ = doc['id']
            # replace spaces with underscores
            id_ = id_.replace(' ', '_')
            contents = doc['content']
            if id_ in exist_docids:
                print(f'Duplicate document id found: {id_}')
                continue
            exist_docids.add(id_)
            
            # --- 修改点 2: 在 json.dumps() 中添加 ensure_ascii=True ---
            f.write(json.dumps({'id': id_, 'text': contents}, ensure_ascii=True) + '\n')