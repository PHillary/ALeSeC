import os
import json
import faiss
import numpy as np
from tqdm import tqdm
# 1. 修改引用：导入 ContrieverEncoder
from contriever_encoder import ContrieverEncoder 

def main():
    # --- 路径配置 ---
    CORPUS_ROOT = "/home/ubuntu/lisl/data/BRIGHT_thinkqe/pyserini_corpus"
    # 2. 修改输出目录名称，避免覆盖 Diver 的索引
    INDEX_ROOT = "/home/ubuntu/lisl/data/BRIGHT_thinkqe/pyserini_contriever_msmarco_indexes"
    # 3. 修改模型路径
    MODEL_PATH = "/home/ubuntu/lisl/model/contriever-msmarco"
    
    print(f"Loading Contriever Encoder from: {MODEL_PATH}")
    try:
        # 4. 实例化 ContrieverEncoder
        encoder = ContrieverEncoder(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    domains = [
        "biology", "economics", "robotics", "earth_science", 
        "sustainable_living", "psychology", "stackoverflow", 
        "leetcode", "pony", "aops", "theoremqa_questions", 
        "theoremqa_theorems"
    ]

    # Contriever 显存占用较小，Batch Size 可以稍微大一点
    BATCH_SIZE = 128   
    # Contriever 的维度通常是 768
    DIMENSION = 768 

    for domain in domains:
        print(f"\n===========================================")
        print(f"Processing domain: {domain}")
        
        input_file = os.path.join(CORPUS_ROOT, domain, f"{domain}.jsonl")
        output_dir = os.path.join(INDEX_ROOT, domain)
        
        if not os.path.exists(input_file):
            print(f"❌ Skipping {domain}: Input file not found at {input_file}")
            continue
            
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        all_embeddings = []
        all_docids = []
        batch_text = []
        batch_id = []

        print(f"Reading and encoding corpus from: {input_file}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        for line in tqdm(lines, desc=f"Encoding {domain}"):
            try:
                obj = json.loads(line)
                text = obj.get('contents', '')
                if not text:
                    text = obj.get('text', '')
                docid = str(obj.get('id'))
                
                batch_text.append(text)
                batch_id.append(docid)
                
                if len(batch_text) >= BATCH_SIZE:
                    embeddings = encoder.encode(batch_text)
                    all_embeddings.append(embeddings)
                    all_docids.extend(batch_id)
                    batch_text = []
                    batch_id = []
            except json.JSONDecodeError:
                continue
        
        if batch_text:
            embeddings = encoder.encode(batch_text)
            all_embeddings.append(embeddings)
            all_docids.extend(batch_id)
            
        if not all_embeddings:
            continue

        final_embeddings = np.vstack(all_embeddings)
        num_docs, emb_dim = final_embeddings.shape
        
        print(f"Encoded {num_docs} documents. Embedding shape: {final_embeddings.shape}")
        
        if emb_dim != DIMENSION:
            DIMENSION = emb_dim

        # 建立索引
        index = faiss.IndexFlatIP(DIMENSION)
        index.add(final_embeddings)
        
        faiss.write_index(index, os.path.join(output_dir, "index"))
        with open(os.path.join(output_dir, "docid"), 'w', encoding='utf-8') as f:
            for did in all_docids:
                f.write(f"{did}\n")
                
        print(f"✅ Successfully created Contriever index for {domain}")

if __name__ == "__main__":
    main()