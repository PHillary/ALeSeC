import argparse
import os
import json
import re
import gc
import torch
import numpy as np
from tqdm import tqdm
from types import SimpleNamespace
# Pyserini reads Java settings during import; pass JAVA_HOME/JVM_PATH from the environment.
if "JAVA_HOME" in os.environ and "JVM_PATH" not in os.environ:
    os.environ["JVM_PATH"] = os.path.join(os.environ["JAVA_HOME"], "lib", "server", "libjvm.so")
os.environ.setdefault("OPENAI_API_KEY", "none")
from pyserini.search.lucene import LuceneSearcher
from pyserini.output_writer import OutputFormat, get_output_writer
from pyserini.query_iterator import get_query_iterator, TopicsFormat
import faiss

import scipy.stats as stats
from scipy.spatial.distance import jensenshannon

# Local modules.
from bright.diver_encoder import DiverEncoder
from utils.common import save_json, save_jsonl
from utils.eval_utils import TrecEvaluator
# Prompt builders.
from prompts import get_prompt

from transformers import AutoTokenizer

global_tokenizer = None

def init_generation_tokenizer(model_path):
    global global_tokenizer
    print(f"Loading tokenizer from {model_path}...")
    global_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

import  sys
sys.setrecursionlimit(10000)

# Allow longer Lucene boolean queries.
os.environ['ANSERINI_OPTS'] = '-Dsolr.query.maxBooleanClauses=10000'
os.environ["JAVA_TOOL_OPTIONS"] = "-Dorg.apache.lucene.maxClauseCount=10000"

# Helpers.
def truncate_text(text, max_len=128, tokenizer=None):
    """Truncate text by tokenizer token count."""
    if not text:
        return ""
    if max_len is None:
        return text

    tokenizer = tokenizer or global_tokenizer
    if tokenizer is None:
        raise RuntimeError("Tokenizer must be initialized before token-based truncation.")

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_len:
        return text
    return tokenizer.decode(token_ids[:max_len], skip_special_tokens=True).strip()

# Extract the answer segment used for query expansion.
def extract_answer(response):
    """Return the text after a </think> tag when present."""
    if "</think>" in response:
        return response.split("</think>")[-1].strip()
    return response.strip()

# Parse a batch of generated expansion strings.
def extract_expansions(response_list, max_len=5000):
    expansions = []
    for response in response_list:
        answer = extract_answer(response)
        expansions.append(truncate_text(answer, max_len))
    return expansions


def extract_json_content(response):
    """
    Parse a JSON object from an LLM response.
    The response may be plain JSON or include surrounding text/code fences.
    """
    try:
        raw_text = extract_answer(response)
        # Use the outermost object in the response.
        start_idx = raw_text.find("{")
        end_idx = raw_text.rfind("}")
        if start_idx != -1 and end_idx != -1:
            json_string = raw_text[start_idx : end_idx + 1]
            return json.loads(json_string)
    except Exception:
        pass
    return None

def normalize_scores(hits, top_k):
    """
    Min-max normalize scores and keep the top-k hits.
    hits: list of objects with a .score attribute
    """
    if not hits:
        return []
    
    # Sort by raw score before normalizing.
    hits_sorted = sorted(hits, key=lambda x: x.score, reverse=True)[:top_k]
    
    if not hits_sorted:
        return []

    scores = [h.score for h in hits_sorted]
    min_s, max_s = min(scores), max(scores)
    
    norm_hits = []
    for h in hits_sorted:
        if max_s - min_s > 1e-9:
            norm_score = (h.score - min_s) / (max_s - min_s)
        else:
            norm_score = 1.0
        
        # Avoid mutating the original hit objects.
        new_h = SimpleNamespace(docid=h.docid, score=norm_score)
        norm_hits.append(new_h)
    
    return norm_hits

def load_trec_results(trec_path, top_k=None):
    """Load a TREC run file into {qid: [SimpleNamespace(docid, score)]}."""
    results = {}
    with open(trec_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, docid = parts[0], parts[2]
            try:
                rank = int(parts[3])
                score = float(parts[4])
            except ValueError:
                continue
            results.setdefault(qid, []).append((rank, SimpleNamespace(docid=docid, score=score)))

    loaded = {}
    for qid, ranked_hits in results.items():
        ranked_hits.sort(key=lambda item: item[0])
        hits = [hit for _, hit in ranked_hits]
        loaded[qid] = hits[:top_k] if top_k else hits
    return loaded

# --- Dense Search API ---
class DenseSearchInterface:
    def __init__(self, args):
        self.args = args
        dense_encoder_type = getattr(args, "dense_encoder_type", "diver")
        print(f"Loading Encoder: {args.dense_encoder} (Type: {dense_encoder_type})")
        if dense_encoder_type != "diver":
            raise ValueError("Only dense_encoder_type=diver is supported after keeping only Diver encoders in bright/.")
        self.query_encoder = DiverEncoder(args.dense_encoder, device=args.dense_device)
        
        index_path = os.path.join(args.dense_index, "index")
        docid_path = os.path.join(args.dense_index, "docid")
        
        print(f"Loading FAISS index: {index_path}")
        try:
            self.index = faiss.read_index(index_path)
            with open(docid_path, 'r', encoding='utf-8') as f:
                self.docids = [line.strip() for line in f.readlines()]
            print(f"Loaded {len(self.docids)} docids.")
        except Exception as e:
            print(f"❌ FAILED to load dense index files from {args.dense_index}")
            raise e

    def do_retrieval(self, text, num_hits):
        """
        Supports batched retrieval.
        text: str or list[str]
        returns: list of list of hits
        """
        # Normalize to a batch.
        if isinstance(text, str):
            text = [text]
        
        # Encode queries.
        vectors = self.query_encoder.encode(text)
        # FAISS expects contiguous float32 arrays.
        if not vectors.flags['C_CONTIGUOUS']:
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        else:
            vectors = vectors.astype(np.float32)
        
        # Search the FAISS index.
        scores_batch, indices_batch = self.index.search(vectors, num_hits)
        
        results = []
        for j in range(len(text)):
            hits = []
            for i in range(len(indices_batch[j])):
                idx = indices_batch[j][i]
                if idx < 0 or idx >= len(self.docids): 
                    continue
                docid = self.docids[idx]
                score = float(scores_batch[j][i])
                hits.append(SimpleNamespace(docid=docid, score=score))
            results.append(hits)
        return results

    def unload(self):
        """Unload model and index objects to release GPU memory."""
        print("Unloading Dense Retriever components...")
        if hasattr(self, 'index'):
            del self.index
        if hasattr(self, 'query_encoder'):
            del self.query_encoder.model
            del self.query_encoder
        torch.cuda.empty_cache()
        gc.collect()
# Hybrid query rewrite.
def parallel_query_rewrite(openai_api, query, sparse_passages, dense_passages, args):
    """
    Generate sparse and dense rewritten queries from feedback passages.
    The caller may pass the same merged feedback list for both sparse_passages
    and dense_passages. The function slices them according to keep_passage_num.
    """
    
    # Build context from top feedback passages.
    # Sparse and dense prompts currently use the same context length.
    sparse_context = "\n".join([f"{i+1}. {truncate_text(p, args.max_demo_len)}" for i, p in enumerate(sparse_passages[:args.keep_passage_num])])
    dense_context = "\n".join([f"{i+1}. {truncate_text(p, args.max_demo_len)}" for i, p in enumerate(dense_passages[:args.keep_passage_num])])

    # Build prompts.
    prompt_sparse_keywords = get_prompt("refinement_json", query, sparse_context)
    prompt_answer = get_prompt("expansion_json", query, dense_context)

    len_sk = len(global_tokenizer.encode(prompt_sparse_keywords, add_special_tokens=False))
    len_sa = len(global_tokenizer.encode(prompt_answer, add_special_tokens=False))

    # Log prompt token lengths.
    print(f"\n[Token Check] QID: {qid if 'qid' in locals() else 'Unknown'}")
    print(f"  - Sparse Keywords: {len_sk} tokens")
    print(f"  - Sparse Answer:   {len_sa} tokens")

    # Generate both prompt responses in one batch.
    batch_messages = [
        prompt_sparse_keywords,
        prompt_answer,
    ]
    
    # Try normal multi-sample generation first.
    try:
        # If gen_num is 1, this is just the normal single-sample call.
        responses = openai_api.completion_chat(
            batch_messages, 
            max_tokens=1024, 
            temperature=args.temperature, 
            n=args.gen_num
        )
        
        # Validate the expected two response groups.
        if not responses or len(responses) != 2:
            raise ValueError("Empty or incomplete response from VLLM standard call.")
            
    except Exception:
        # Fall back to manually expanded n=1 prompts.
        # Manual expansion only helps when multiple candidates were requested.
        if args.gen_num > 1:
            try:
                # Expand prompts manually: [P1, P1, P2, P2, ...].
                expanded_prompts = []
                for p in batch_messages:
                    for _ in range(args.gen_num):
                        expanded_prompts.append(p)
                
                # Request n=1 for each expanded prompt.
                flat_responses = openai_api.completion_chat(
                    expanded_prompts, 
                    max_tokens=1024, 
                    temperature=args.temperature, 
                    n=1
                )
                
                # Reconstruct the original grouped response shape.
                # flat_responses is usually [[ans1a], [ans1b], [ans2a], ...].
                # Rebuild it as [[ans1a, ans1b], [ans2a, ans2b], ...].
                reconstructed_responses = []
                current_idx = 0
                
                for _ in range(len(batch_messages)):
                    group_candidates = []
                    for _ in range(args.gen_num):
                        if flat_responses and current_idx < len(flat_responses):
                            item = flat_responses[current_idx]
                            # Normalize list-wrapped responses.
                            val = item[0] if isinstance(item, list) and item else str(item)
                            group_candidates.append(val)
                            current_idx += 1
                    reconstructed_responses.append(group_candidates)
                
                responses = reconstructed_responses
                
            except Exception as e2:
                print(f"  [Error] Fallback generation also failed: {e2}")
                responses = []
        else:
            # Nothing else to fall back to for single-sample generation.
            responses = []

    # Parse generated outputs.
    # Merge keywords from all generated candidates.
    all_sparse_keywords = set()
    # responses[0] contains keyword JSON candidates.
    for resp_text in responses[0]:
        try:
            data = extract_json_content(resp_text)
            if data and "keywords" in data:
                kws = data["keywords"]
                if isinstance(kws, list):
                    for k in kws:
                        all_sparse_keywords.add(str(k).strip())
                elif isinstance(kws, str):
                    # Accept comma-separated keyword strings too.
                    for k in kws.split(','):
                        all_sparse_keywords.add(k.strip())
        except Exception:
            pass

    # Merge answer expansion candidates.
    sparse_resp_list = responses[1] if len(responses) > 1 else []
    # Keep only the answer text after any thinking block.
    answer_expansions = extract_expansions(sparse_resp_list)
           
    new_sparse_query_suffix = " ".join(answer_expansions) + " " + ", ".join(list(all_sparse_keywords))
    new_dense_query_suffix = " ".join(answer_expansions)

    print(f"  [Rewrite] New Sparse Suffix: {new_sparse_query_suffix}")
    print(f"  [Rewrite] New Dense Suffix: {new_dense_query_suffix}")
        
    # Sparse rewrite intentionally drops the original query and uses expansion + keywords.
    next_sparse_query = new_sparse_query_suffix

    if len(new_dense_query_suffix.strip()) > 0:
        q_repeat = int(len(new_dense_query_suffix.split()) / (len(query.split()) * 3))
        q_repeat = max(q_repeat, 1) # at least 1
    else:
        q_repeat = 1
        
    next_dense_query = f"{' '.join([query] * q_repeat)} {new_dense_query_suffix}".strip()
    
    return next_sparse_query, next_dense_query, responses

def main():
    parser = argparse.ArgumentParser()
    # Core path arguments.
    parser.add_argument('--index', type=str, required=True, help="Path to Sparse Index")
    parser.add_argument('--dense-index', type=str, required=True, help="Path to Dense Index")
    parser.add_argument('--dense-encoder', type=str, required=True, help="Path to Dense Encoder Model")
    parser.add_argument('--dense-encoder-type', type=str, default='diver', choices=['diver'], help="Type of dense encoder")
    parser.add_argument('--dense-device', type=str, default="cuda:0", help="CUDA device for dense retriever after CUDA_VISIBLE_DEVICES remapping")
    parser.add_argument('--dense-max-length', type=int, default=512, help="Max length for Diver dense encoder")
    parser.add_argument('--query_instruction', type=str, default=None, help="Unused; kept for command-line compatibility")
    parser.add_argument('--topics', type=str, required=True, help="Path to Queries (TSV)")
    parser.add_argument('--qrels', type=str, default=None, help="Path to Qrels")
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--generation_model', type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
    parser.add_argument('--generation_backend', type=str, default="vllm", choices=["vllm", "transformers"],
                        help="Backend for query generation")
    parser.add_argument('--generation_device', type=str, default="cuda:0",
                        help="CUDA device for transformers generation backend after CUDA_VISIBLE_DEVICES remapping")
    
    # Retrieval arguments.
    parser.add_argument('--hits', type=int, default=100, help="Number of hits per retrieval")
    parser.add_argument('--num_interaction', type=int, default=3, help="Number of iterations")
    parser.add_argument('--keep_passage_num', type=int, default=5, help="Top N passages to use for rewrite")
    parser.add_argument('--max_demo_len', type=int, default=128, help="Truncation length for context passages")
    
    # LLM arguments.
    parser.add_argument('--refinement_max_count', type=int, default=5, help="Number of keywords to extract")
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--max_tokens', type=int, default=2048)
    parser.add_argument('--openai_api_key', type=str, default="none")
    parser.add_argument('--no_thinking', action='store_true', default=False)
    
    # Other configuration.
    parser.add_argument('--trec_python_path', type=str, default="python3")
    parser.add_argument('--answer_key', type=str, default="contents", help="JSON key for document text")
    parser.add_argument('--output-format', type=str, default="trec")
    
    # Pyserini compatibility arguments.
    parser.add_argument('--impact', action='store_true')
    parser.add_argument('--encoder', type=str, default=None)
    parser.add_argument('--min-idf', type=int, default=0)
    parser.add_argument('--bm25', action='store_true', default=True)
    parser.add_argument('--disable_bm25_param', action='store_true', default=True)
    parser.add_argument('--k1', type=float)
    parser.add_argument('--b', type=float)
    parser.add_argument('--rm3', action='store_true')
    parser.add_argument('--rocchio', action='store_true')
    parser.add_argument('--rocchio-use-negative', action='store_true')
    parser.add_argument('--qld', action='store_true')
    parser.add_argument('--language', type=str, default='en')
    parser.add_argument('--pretokenized', action='store_true')
    parser.add_argument('--prcl', default=[])
    parser.add_argument('--fields', nargs='+')
    parser.add_argument('--dismax', action='store_true')
    parser.add_argument('--stopwords', type=str)
    parser.add_argument('--tokenizer', type=str)
    # Extra arguments.
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--gen_num', type=int, default=2)
    parser.add_argument('--reqeat_weight', type=float, default=3)
    parser.add_argument('--accumulate', action='store_true')
    parser.add_argument('--use_passage_filter', action='store_true')
    parser.add_argument('--write_top_passages', action='store_true')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--max-passage', action='store_true')
    parser.add_argument('--max-passage-hits', type=int, default=100)
    parser.add_argument('--max-passage-delimiter', type=str, default='#')
    parser.add_argument('--remove-duplicates', action='store_true')
    parser.add_argument('--remove_query', action='store_true')
    parser.add_argument('--topics-format', type=str, default="default")
    parser.add_argument('--tau', type=float, default=0.01, help="Temperature parameter for JS Divergence calculation")
    parser.add_argument('--gamma', type=float, default=2.0, help="Polarization exponent for dynamic alpha adjustment")
    parser.add_argument('--alpha_min', type=float, default=0.1, help="Minimum alpha value for merging")
    parser.add_argument('--start_round', type=int, default=0, help="First round to run. Use 4 with --resume_merged_trec to continue from round3.")
    parser.add_argument('--resume_merged_trec', type=str, default=None, help="Previous round merged TREC file used as feedback for start_round.")

    args = parser.parse_args()

    if args.start_round > 0 and not args.resume_merged_trec:
        parser.error("--resume_merged_trec is required when --start_round > 0")
    if args.start_round > args.num_interaction:
        parser.error("--start_round cannot be greater than --num_interaction")

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    init_generation_tokenizer(args.generation_model)

    # Initialize models and searchers.
    print("Initializing Models...")
    
    # LLM generation backend.
    if args.generation_backend == "transformers":
        from vllm_server.transformers_completion import TransformersCompletion
        openai_api = TransformersCompletion(model_name=args.generation_model, control_thinking=args.no_thinking, device=args.generation_device)
    else:
        from vllm_server.vllm_completion import VLLMCompletion
        openai_api = VLLMCompletion(model_name=args.generation_model, control_thinking=args.no_thinking)
    
    # Sparse searcher (BM25).
    print(f"Loading Sparse Index: {args.index}")
    sparse_searcher = LuceneSearcher(args.index)
    if not args.disable_bm25_param and args.k1 is not None and args.b is not None:
        sparse_searcher.set_bm25(args.k1, args.b)
    else:
        sparse_searcher.set_bm25(0.9, 0.4) # Default MS MARCO params


    # Dense searcher (FAISS + encoder).
    dense_searcher = DenseSearchInterface(args)

    # Load query data.
    # Load queries.
    query_iterator = get_query_iterator(args.topics, TopicsFormat(args.topics_format))
    # Convert the iterator to a list.
    if "BRIGHT" in args.topics:
        org_qid_query_list = [(str(k), v) for k, v in query_iterator]
    else:
        # Keep all non-BRIGHT queries as provided.
        org_qid_query_list = [(str(k), v) for k, v in query_iterator]

    print(f"Total queries: {len(org_qid_query_list)}")

    # Round 0 starts from the original queries.
    current_sparse_queries = {qid: q for qid, q in org_qid_query_list}
    current_dense_queries = {qid: q for qid, q in org_qid_query_list}
    
    # Store retrieval state from the previous round.
    last_sparse_results = {}
    last_dense_results = {}
    last_combined_results = {}
    if args.resume_merged_trec:
        print(f"Loading resume merged results from: {args.resume_merged_trec}")
        last_combined_results = load_trec_results(args.resume_merged_trec, top_k=args.hits)
        print(f"Loaded resume merged results for {len(last_combined_results)} queries.")
    

    trec_eval = TrecEvaluator(args.trec_python_path)

    # Iterative retrieval loop.
    for round_idx in range(args.start_round, args.num_interaction + 1):
        print(f"\n========== Round {round_idx} ==========")
        output_prefix = os.path.join(args.output_dir, f"round{round_idx}")
        round_metrics = {}

        # Step 0: rewrite queries after round 0.
        if round_idx > 0:
            print(">>> Performing Hybrid Feedback Query Rewrite (Using Merged Results)...")
            
            # Rewrite each query using the previous merged results.
            for qid, original_query in tqdm(org_qid_query_list, desc="Rewriting"):
                
                # Use previous merged hits as shared feedback for both retrievers.
                merged_hits = last_combined_results.get(qid, [])
                
                # Extract feedback document text.
                # Sparse rewrite needs up to 2N passages; dense rewrite uses N.
                max_needed_docs = args.keep_passage_num * 2
                merged_docs_content = []
                
                for h in merged_hits[:max_needed_docs]:
                    try:
                        raw = json.loads(sparse_searcher.doc(h.docid).raw())
                        content = raw.get(args.answer_key, "") or raw.get('text', "")
                        merged_docs_content.append(content)
                    except: pass
                
                # Pass the same merged feedback list to both rewrite branches.
                next_sparse_q, next_dense_q, _ = parallel_query_rewrite(
                    openai_api, original_query, merged_docs_content, merged_docs_content, args
                )
                
                current_sparse_queries[qid] = next_sparse_q
                current_dense_queries[qid] = next_dense_q
            
            # Save rewritten queries for debugging.
            save_json(current_sparse_queries, output_prefix + "_sparse_queries.json")
            save_json(current_dense_queries, output_prefix + "_dense_queries.json")

        # --- [Step 1] Sparse Retrieval ---
        print(">>> Sparse Retrieval...")
        temp_sparse_res = {}
        # Build the sparse query list.
        sparse_q_list = [(qid, current_sparse_queries[qid]) for qid, _ in org_qid_query_list]
        
        # Run sparse retrieval serially.
        for qid, q_text in tqdm(sparse_q_list, desc="Sparse Search"):
            hits = sparse_searcher.search(q_text, k=args.hits*10)
            temp_sparse_res[qid] = hits
        last_sparse_results = temp_sparse_res

        # Save and evaluate sparse results.
        sparse_trec_file = output_prefix + "_sparse.trec"
        with open(sparse_trec_file, 'w', encoding='utf-8') as f:
            for qid, hits in temp_sparse_res.items():
                for i, h in enumerate(hits):
                    f.write(f"{qid} Q0 {h.docid} {i+1} {h.score:.6f} Sparse\n")
        
        if args.qrels:
            metrics = trec_eval.predefined_bright_trec(args.qrels, sparse_trec_file)
            round_metrics["sparse"] = metrics
            print(f"  [Sparse] NDCG@10: {metrics.get('ndcg@10', 0):.4f}")

        # --- [Step 2] Dense Retrieval ---
        print(">>> Dense Retrieval...")
        temp_dense_res = {}
        dense_q_list = [(qid, current_dense_queries[qid]) for qid, _ in org_qid_query_list]
        
        # Batch dense retrieval on GPU.
        batch_size = 32
        batch_qids = []
        batch_texts = []
        
        for i, (qid, q_text) in enumerate(tqdm(dense_q_list, desc="Dense Search")):
            batch_qids.append(qid)
            batch_texts.append(q_text)
            
            if len(batch_texts) >= batch_size or i == len(dense_q_list) - 1:
                batch_hits = dense_searcher.do_retrieval(batch_texts, num_hits=args.hits*10)
                for b_qid, b_hits in zip(batch_qids, batch_hits):
                    temp_dense_res[b_qid] = b_hits
                batch_qids = []
                batch_texts = []
        last_dense_results = temp_dense_res

        # Save and evaluate dense results.
        dense_trec_file = output_prefix + "_dense.trec"
        with open(dense_trec_file, 'w', encoding='utf-8') as f:
            for qid, hits in temp_dense_res.items():
                for i, h in enumerate(hits):
                    f.write(f"{qid} Q0 {h.docid} {i+1} {h.score:.6f} Dense\n")
        
        if args.qrels:
            metrics = trec_eval.predefined_bright_trec(args.qrels, dense_trec_file)
            round_metrics["dense"] = metrics
            print(f"  [Dense]  NDCG@10: {metrics.get('ndcg@10', 0):.4f}")

        # --- [Step 3] Merging Results (JS Divergence Dynamic Alpha) ---
        print(">>> Merging Results (Using JS Divergence for Dynamic Alpha)...")
        combined_res = {}
        merge_k = args.hits
        base_alpha = 0.9 if round_idx == 0 else 0.5
        dynamic_alphas_record = {}

        # Convert a score list to a JS-divergence confidence value.
        def calculate_js_confidence(scores, tau=0.01):
            if len(scores) <= 1:
                return 0.0
            scores = np.array(scores)
            # Subtract max score for numerical stability before softmax.
            scores = scores - np.max(scores) 
            exp_scores = np.exp(scores / tau)
            p = exp_scores / np.sum(exp_scores)
            
            u = np.ones_like(p) / len(p)
            js_distance = jensenshannon(p, u, base=2)
            return js_distance ** 2

        for qid, _ in org_qid_query_list:
            s_hits = normalize_scores(last_sparse_results.get(qid, []), args.hits*10)
            d_hits = normalize_scores(last_dense_results.get(qid, []), args.hits*10)
            
            dynamic_alpha = base_alpha
            
            if s_hits and d_hits:
                top_k_for_conf = 20
                s_scores = [h.score for h in s_hits[:top_k_for_conf]]
                d_scores = [h.score for h in d_hits[:top_k_for_conf]]
                
                # Gamma > 1 polarizes confidence toward the stronger retriever.
                js_conf_sparse = calculate_js_confidence(s_scores, tau=args.tau) ** args.gamma
                js_conf_dense = calculate_js_confidence(d_scores, tau=args.tau) ** args.gamma
                
                total_conf = js_conf_sparse + js_conf_dense
                
                if total_conf > 1e-9:
                    dense_ratio = js_conf_dense / total_conf
                    
                    # Map dense confidence into [alpha_min, 1 - alpha_min].
                    dynamic_alpha = args.alpha_min + (1 - 2 * args.alpha_min) * dense_ratio 
            
            dynamic_alphas_record[qid] = dynamic_alpha
            
            merged_map = {}
            for h in s_hits:
                merged_map[h.docid] = merged_map.get(h.docid, 0) + (1 - dynamic_alpha) * h.score
            for h in d_hits:
                merged_map[h.docid] = merged_map.get(h.docid, 0) + dynamic_alpha * h.score
            
            merged_list = [SimpleNamespace(docid=d, score=s) for d, s in merged_map.items()]
            merged_list.sort(key=lambda x: x.score, reverse=True)
            combined_res[qid] = merged_list[:merge_k]
        
        save_json(dynamic_alphas_record, output_prefix + "_jsd_alphas.json")
        last_combined_results = combined_res

        # Save and evaluate merged results.
        merged_trec_file = output_prefix + "_merged.trec"
        with open(merged_trec_file, 'w', encoding='utf-8') as f:
            for qid, hits in combined_res.items():
                for i, h in enumerate(hits):
                    f.write(f"{qid} Q0 {h.docid} {i+1} {h.score:.6f} Merged\n")
        
        if args.qrels:
            metrics = trec_eval.predefined_bright_trec(args.qrels, merged_trec_file)
            round_metrics["merged"] = metrics
            print(f"  [Merged] NDCG@10: {metrics.get('ndcg@10', 0):.4f}")
            
            # Save metrics for this round.
            save_json(round_metrics, output_prefix + "_all_metrics.json")

    print("Done!")

if __name__ == '__main__':
    main()
