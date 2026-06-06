import os
import argparse
import subprocess
import sys

def create_dense_index(corpus_dir, index_dir, encoder_model_path, threads=12):
    """
    使用 Pyserini 的 pyserini.encode 命令创建稠密索引 (FAISS)。
    """
    
    # 确保输出目录存在
    os.makedirs(index_dir, exist_ok=True)
    
    # 构建 pyserini.encode 命令
    # 我们假设语料库是 .jsonl 格式 (来自 write_pyserini_corpus.py)
    # 注意：pyserini.encode 需要一个 *目录*，该目录包含 .jsonl 文件
    
    # 检查 corpus_dir 是否包含 .jsonl 文件
    try:
        if not any(f.endswith('.jsonl') for f in os.listdir(corpus_dir)):
            print(f"❌ FAILED: Corpus directory {corpus_dir} does not contain any .jsonl files.")
            print("   (pyserini.encode 需要一个包含 .jsonl 文件的 *目录* 作为 --input)")
            return
    except FileNotFoundError:
        print(f"❌ FAILED: Corpus directory {corpus_dir} not found.")
        return
    
    # 确保 Pyserini/Anserini 能找到正确的 Java
    new_java_home = "/mnt/data2/lisl/software/jdk22"
    os.environ["JAVA_HOME"] = new_java_home
    # 将 Java bin 目录添加到 PATH 的开头
    os.environ["PATH"] = f"{new_java_home}/bin:" + os.environ.get("PATH", "")

    # Pyserini (0.24.0+) 的标准 encode 命令格式
    cmd = [
        sys.executable,  # 使用 sys.executable 保证是当前 Python 解释器
        "-m", "pyserini.encode",
        "input",
        "--corpus", corpus_dir,
        "--fields", "contents",  # 对应 write_pyserini_corpus.py 中的 'contents' 字段
        "output",
        "--embeddings", index_dir, # FAISS 索引将保存在这里
        "--to-faiss",
        "encoder",
        "--encoder", encoder_model_path,
        "--batch-size", "32",      # 根据您的 GPU VRAM 调整
        #"--threads", str(threads),
    ]
    
    print(f"🚀 [Command] {' '.join(cmd)}")
    
    # 执行命令
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ SUCCESS: Dense index created for {corpus_dir} at {index_dir}")
    except subprocess.CalledProcessError as e:
        print(f"❌ FAILED: Error creating dense index for {corpus_dir}.")
        print(e)
    except Exception as e:
        print(f"❌ FAILED: An unexpected error occurred: {e}")

def main():
    parser = argparse.ArgumentParser(description="Create Pyserini Dense Indexes for BRIGHT domains.")
    parser.add_argument(
        '--corpus_root', 
        type=str, 
        default="/mnt/data2/lisl/data/BRIGHT_thinkqe/pyserini_corpus",
        help="Root directory containing the pyserini corpus (subdirectories named by domain)."
    )
    parser.add_argument(
        '--index_root', 
        type=str, 
        default="/mnt/data2/lisl/data/BRIGHT_thinkqe/pyserini_dense_indexes",
        help="Root directory where the output FAISS indexes will be stored (in subdirectories)."
    )
    parser.add_argument(
        '--encoder', 
        type=str, 
        default="/mnt/data2/lisl/model/Diver-Retriever-4B",
        help="Path to the embedding model (e.g., Diver-Retriever-4B or bge-large-en-v1.5)."
    )
    parser.add_argument(
        '--threads', 
        type=int, 
        default=12,
        help="Number of threads for data loading (encoding will use GPU)."
    )
    args = parser.parse_args()

    # (与您的 hybird_bright.sh 脚本中的 domain 列表保持一致)
    domains = [
        "biology", "economics", "robotics", "earth_science", 
        "sustainable_living", "psychology", "stackoverflow", 
        "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"
    ]
    
    print(f"Starting dense indexing for {len(domains)} domains...")
    print(f"Using Encoder: {args.encoder}")
    
    for domain in domains:
        print(f"\n--- Processing domain: {domain} ---")
        
        corpus_path = os.path.join(args.corpus_root, domain)
        index_path = os.path.join(args.index_root, domain)
        
        if not os.path.isdir(corpus_path):
            print(f"⚠️ Warning: Corpus directory not found, skipping: {corpus_path}")
            continue
            
        # Pyserini 会在 index_path (输出目录) 下创建 index.faiss
        if os.path.isdir(index_path) and os.path.exists(os.path.join(index_path, "index.faiss")):
            print(f"ℹ️ Info: Dense index (index.faiss) already exists, skipping: {index_path}")
            continue
            
        create_dense_index(corpus_path, index_path, args.encoder, args.threads)

    print("\n🎉 All domains processed.")

if __name__ == "__main__":
    main()