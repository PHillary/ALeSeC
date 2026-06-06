import argparse
import os
import json
import faiss
import numpy as np
from tqdm import tqdm
from universal_encoder import UniversalEncoder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--corpus_root', type=str, required=True, help="Root directory containing domain folders")
    parser.add_argument('--index_root_base', type=str, required=True, help="Root directory to save indexes")
    parser.add_argument('--model_name', type=str, required=True, help="HuggingFace model path or name")
    
    # 支持新的模型类型
    parser.add_argument('--model_type', type=str, default='diver', 
                        choices=['diver', 'stella', 'bge-m3', 'gte', 'e5', 'contriever', 'bert', 'reasonir', 'bge-reasoner'],
                        help="Type of the model")
    
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', type=str, default='cuda:0')
    # [CRITICAL] 默认值设大一点也无妨，但主要靠命令行传入
    parser.add_argument('--max_length', type=int, default=512) 
    parser.add_argument('--domains', nargs='+', default=None,
                        help="Domains/datasets to encode. Defaults to the original BRIGHT domains.")
    
    args = parser.parse_args()

    print(f"🚀 Initializing Encoder: {args.model_name}")
    print(f"   Type: {args.model_type}")
    print(f"   Max Length: {args.max_length}") # 打印确认

    try:
        # [CRITICAL] 传递 max_length
        encoder = UniversalEncoder(
            model_name=args.model_name, 
            model_type=args.model_type, 
            device=args.device, 
            max_length=args.max_length 
        )
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return

    # 定义 Domains
    default_domains = [
        "biology", "economics", "robotics", "earth_science", 
        "sustainable_living", "psychology", "stackoverflow"
    ]
    domains = args.domains or default_domains

    for domain in domains:
        print(f"\n===========================================")
        print(f"📂 Processing domain: {domain}")
        
        candidate_input_files = [
            os.path.join(args.corpus_root, domain, f"{domain}.jsonl"),
            os.path.join(args.corpus_root, domain, "corpus.jsonl"),
            os.path.join(args.corpus_root, f"raw_corpus_{domain}", "corpus.jsonl"),
        ]
        input_file = next((path for path in candidate_input_files if os.path.exists(path)), candidate_input_files[0])
        output_dir = os.path.join(args.index_root_base, domain)
        
        if not os.path.exists(input_file):
            print(f"⚠️  Skipping {domain}: Input file not found")
            continue
            
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        all_embeddings = []
        all_docids = []
        batch_text = []
        batch_id = []

        print(f"📖 Reading corpus: {input_file}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc=f"Encoding {domain}"):
                try:
                    obj = json.loads(line)
                    text = obj.get('contents', '')
                    if not text:
                        title = obj.get('title', '')
                        body = obj.get('text', '')
                        text = f"{title} {body}".strip() if title else body

                    docid = obj.get('id', obj.get('_id'))
                    if docid is None:
                        continue
                    docid = str(docid)
                    
                    batch_text.append(text)
                    batch_id.append(docid)
                    
                    if len(batch_text) >= args.batch_size:
                        # is_query=False (Document Mode, instruction通常为空)
                        embeddings = encoder.encode(batch_text, is_query=False)
                        all_embeddings.append(embeddings)
                        all_docids.extend(batch_id)
                        batch_text = []
                        batch_id = []
                        
                except json.JSONDecodeError:
                    continue
        
        if batch_text:
            embeddings = encoder.encode(batch_text, is_query=False)
            all_embeddings.append(embeddings)
            all_docids.extend(batch_id)
            
        if not all_embeddings:
            print(f"⚠️  No valid embeddings generated for {domain}")
            continue

        final_embeddings = np.vstack(all_embeddings)
        num_docs, emb_dim = final_embeddings.shape
        
        print(f"📊 Encoded {num_docs} docs. Shape: {final_embeddings.shape}")

        index = faiss.IndexFlatIP(emb_dim)
        index.add(final_embeddings)
        
        index_file = os.path.join(output_dir, "index")
        docid_file = os.path.join(output_dir, "docid")
        
        print(f"💾 Saving index to: {index_file}")
        faiss.write_index(index, index_file)
        
        with open(docid_file, 'w', encoding='utf-8') as f:
            for did in all_docids:
                f.write(f"{did}\n")
                
        print(f"✅ Finished {domain}")

    print("\n🎉 All domains processed successfully.")

if __name__ == "__main__":
    main()