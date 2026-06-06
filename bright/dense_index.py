# 文件名: dense_index.py
import os
import json
import faiss
import numpy as np
from tqdm import tqdm
from bge_encoder import BgeEncoder  # 必须确保同目录下有 diver_encoder.py

def main():
    # --- 1. 更新后的路径配置 ---
    CORPUS_ROOT = "home/ubuntu/lisl/data/BRIGHT_thinkqe/pyserini_corpus"
    INDEX_ROOT = "home/ubuntu/lisl/data/BRIGHT_thinkqe/pyserini_bge_indexes"
    MODEL_PATH = "home/ubuntu/lisl/model/bge-large-en-v1.5"
    
    # --- 2. 初始化模型 ---
    print(f"Loading Diver Encoder from: {MODEL_PATH}")
    try:
        encoder = BgeEncoder(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("请检查路径是否正确，以及显存是否足够 (4B模型通常需要 10GB+ 显存)")
        return

    # 待处理的领域列表
    domains = [
        "biology", "economics", "robotics", "earth_science", 
        "sustainable_living", "psychology", "stackoverflow", 
        "leetcode", "pony", "aops", "theoremqa_questions", 
        "theoremqa_theorems"
    ]

    # 配置参数
    BATCH_SIZE = 64   # 根据显存调整，Diver模型较大，建议保持较小
    DIMENSION = 1024 # 初始猜测维度，代码会自动根据模型输出调整

    for domain in domains:
        print(f"\n===========================================")
        print(f"Processing domain: {domain}")
        
        # 拼接路径
        input_file = os.path.join(CORPUS_ROOT, domain, f"{domain}.jsonl")
        output_dir = os.path.join(INDEX_ROOT, domain)
        
        # 检查输入文件是否存在
        if not os.path.exists(input_file):
            print(f"❌ Skipping {domain}: Input file not found at {input_file}")
            continue
            
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            # 检查是否已经存在索引，防止重复跑
            if os.path.exists(os.path.join(output_dir, "index")) and os.path.exists(os.path.join(output_dir, "docid")):
                print(f"⚠️ Index already exists for {domain}, skipping...")
                continue

        all_embeddings = []
        all_docids = []
        batch_text = []
        batch_id = []

        print(f"Reading and encoding corpus from: {input_file}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
        # --- 3. 批量编码 ---
        for line in tqdm(lines, desc=f"Encoding {domain}"):
            try:
                obj = json.loads(line)
                
                # 获取文本内容 (优先 contents, 其次 text)
                text = obj.get('contents', '')
                if not text:
                    text = obj.get('text', '')
                
                # 获取 ID
                docid = str(obj.get('id'))
                
                batch_text.append(text)
                batch_id.append(docid)
                
                # 攒够一个 batch 就编码
                if len(batch_text) >= BATCH_SIZE:
                    embeddings = encoder.encode(batch_text)
                    all_embeddings.append(embeddings)
                    all_docids.extend(batch_id)
                    
                    batch_text = []
                    batch_id = []
            except json.JSONDecodeError:
                print(f"Warning: Skipped invalid JSON line in {domain}")
                continue
        
        # 处理剩余的 batch
        if batch_text:
            embeddings = encoder.encode(batch_text)
            all_embeddings.append(embeddings)
            all_docids.extend(batch_id)
            
        # --- 4. 构建并保存 Faiss 索引 ---
        if not all_embeddings:
            print(f"❌ No valid data encoded for {domain}.")
            continue

        # 转换为 numpy array
        final_embeddings = np.vstack(all_embeddings)
        num_docs, emb_dim = final_embeddings.shape
        
        print(f"Encoded {num_docs} documents. Embedding shape: {final_embeddings.shape}")
        
        # 自动更新维度
        if emb_dim != DIMENSION:
            print(f"ℹ️ Updating index dimension from {DIMENSION} to {emb_dim}")
            DIMENSION = emb_dim

        # 创建 Inner Product 索引 (因为已 Normalize，等同于 Cosine)
        index = faiss.IndexFlatIP(DIMENSION)
        index.add(final_embeddings)
        
        # 保存 index 文件
        index_path = os.path.join(output_dir, "index")
        faiss.write_index(index, index_path)
        
        # 保存 docid 文件
        docid_path = os.path.join(output_dir, "docid")
        with open(docid_path, 'w', encoding='utf-8') as f:
            for did in all_docids:
                f.write(f"{did}\n")
                
        print(f"✅ Successfully created index for {domain} at {output_dir}")

if __name__ == "__main__":
    main()