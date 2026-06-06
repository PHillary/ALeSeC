import argparse
import os
import json
import re
import gc
import torch
import numpy as np
from tqdm import tqdm
from types import SimpleNamespace
# --- 必须放在所有 import pyserini 之前！---
# 1. 告诉它是哪一个 JAVA
os.environ["JAVA_HOME"] = "/lisl/jdk-21.0.9"

# 2. (核心修复) 直接把 libjvm.so 的绝对路径喂给它
os.environ["JVM_PATH"] = "/lisl/jdk-21.0.9/lib/server/libjvm.so"
os.environ.setdefault("OPENAI_API_KEY", "none")
from pyserini.search.lucene import LuceneSearcher
from pyserini.output_writer import OutputFormat, get_output_writer
from pyserini.query_iterator import get_query_iterator, TopicsFormat
import faiss

import scipy.stats as stats # 用于计算熵
from scipy.spatial.distance import jensenshannon

# 引入自定义模块
from bright.diver_encoder import DiverEncoder
from bright.universal_encoder import UniversalEncoder
from utils.common import save_json, save_jsonl
from utils.eval_utils import TrecEvaluator
# 请确保 prompts.py 中包含 get_prompt 和 get_rerank_prompt
from prompts import get_prompt, get_rerank_prompt 

from transformers import AutoTokenizer

global_tokenizer = None

def init_generation_tokenizer(model_path):
    global global_tokenizer
    print(f"Loading tokenizer from {model_path}...")
    global_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

import  sys
sys.setrecursionlimit(10000)

# 设置环境变量以支持复杂的查询
os.environ['ANSERINI_OPTS'] = '-Dsolr.query.maxBooleanClauses=10000'
os.environ["JAVA_TOOL_OPTIONS"] = "-Dorg.apache.lucene.maxClauseCount=10000"

# --- 辅助函数 ---
def truncate_text(text, max_len=128):
    """按词数截断文本"""
    if not text:
        return ""
    words = text.split()
    return " ".join(words[:max_len])

# [新增] 来自 thinkqe.py 的提取回答函数 (用于 Answer/Expansion)
def extract_answer(response):
    """提取 </think> 标签后的内容"""
    if "</think>" in response:
        return response.split("</think>")[-1].strip()
    return response.strip()

# [新增] 来自 thinkqe.py 的批量扩展解析函数
def extract_expansions(response_list, max_len=5000):
    expansions = []
    for response in response_list:
        answer = extract_answer(response)
        # 按空格分词后截断
        words = answer.split()
        truncated = " ".join(words[:max_len])
        expansions.append(truncated)
    return expansions

def truncate_text(text, max_len=128):
    if not text: return ""
    return " ".join(text.split()[:max_len])

def extract_json_content(response):
    """
    尝试从 LLM 响应中解析 JSON。
    支持直接返回 JSON 或包裹在代码块中的 JSON。
    """
    try:
        raw_text = extract_answer(response)
        # 寻找最外层的 {}
        start_idx = raw_text.find("{")
        end_idx = raw_text.rfind("}")
        if start_idx != -1 and end_idx != -1:
            json_string = raw_text[start_idx : end_idx + 1]
            return json.loads(json_string)
    except Exception as e:
        # print(f"[Warning] JSON Parse Error: {e}")
        pass
    return None

def normalize_scores(hits, top_k):
    """
    归一化分数 (Min-Max) 并截取 Top-K。
    hits: list of object with .score attribute
    """
    if not hits:
        return []
    
    # 按照分数降序排列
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
            norm_score = 1.0 # 如果所有分数相同，设为 1.0
        
        # 创建新的对象以避免修改原始引用（如果需要保留原始分数，这里很重要）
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
        if dense_encoder_type == "diver":
            self.query_encoder = DiverEncoder(args.dense_encoder, device=args.dense_device)
        else:
            self.query_encoder = UniversalEncoder(
                model_name=args.dense_encoder,
                model_type=dense_encoder_type,
                device=args.dense_device,
                max_length=args.dense_max_length,
                query_instruction=getattr(args, "query_instruction", None),
            )
        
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
        支持批量检索
        text: str 或 list of str
        returns: list of list of hits
        """
        # 简单封装，确保输入为列表
        if isinstance(text, str):
            text = [text]
        
        # 编码
        dense_encoder_type = getattr(self.args, "dense_encoder_type", "diver")
        if dense_encoder_type == "diver":
            vectors = self.query_encoder.encode(text)
        else:
            vectors = self.query_encoder.encode(text, is_query=True)
        # Faiss 需要 float32 且 contiguous
        if not vectors.flags['C_CONTIGUOUS']:
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        else:
            vectors = vectors.astype(np.float32)
        
        # 搜索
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
        """卸载模型和索引以释放显存"""
        print("Unloading Dense Retriever components...")
        if hasattr(self, 'index'):
            del self.index
        if hasattr(self, 'query_encoder'):
            del self.query_encoder.model
            del self.query_encoder
        torch.cuda.empty_cache()
        gc.collect()
'''
# --- 并行 Query Rewrite 函数 ---
def parallel_query_rewrite(openai_api, query, sparse_passages, dense_passages, args):
    """
    并行生成改写后的 Query:
    这里接收的 sparse_passages 和 dense_passages 实际上可能来自于同一个融合列表。
    函数内部会根据 args.keep_passage_num 进行切片：
    1. sparse_passages[:args.keep_passage_num*2] -> 用于 Sparse Query Refinement (Expansion)
    2. dense_passages[:args.keep_passage_num]    -> 用于 Dense Query Refinement (Expansion/Keywords)
    """
    
    # 1. 构造 Context (Top-N passages)
    # 注意：这里实现了 "top keep_passage_num" 用于稀疏，"top keep_passage_num" 用于稠密
    sparse_context = "\n".join([f"{i+1}. {truncate_text(p, args.max_demo_len)}" for i, p in enumerate(sparse_passages[:args.keep_passage_num])])
    dense_context = "\n".join([f"{i+1}. {truncate_text(p, args.max_demo_len)}" for i, p in enumerate(dense_passages[:args.keep_passage_num])])

    # 2. 构造 Prompts
    prompt_sparse_keywords = get_prompt("refinement_json", query, sparse_context)
    prompt_answer = get_prompt("expansion_json", query, dense_context)

    len_sk = len(global_tokenizer.encode(prompt_sparse_keywords, add_special_tokens=False))
    len_sa = len(global_tokenizer.encode(prompt_answer, add_special_tokens=False))

    # 打印长度信息
    print(f"\n[Token Check] QID: {qid if 'qid' in locals() else 'Unknown'}")
    print(f"  - Sparse Keywords: {len_sk} tokens")
    print(f"  - Sparse Answer:   {len_sa} tokens")

    # 3. 批量调用 LLM (List of List of Dicts)
    batch_messages = [
        prompt_sparse_keywords,
        prompt_answer,
    ]
    
    # --- 策略 A: 尝试标准调用 (n > 1) ---
    try:
        # 只有当 gen_num > 1 时才存在递归风险，如果本来就是 1，直接调
        responses = openai_api.completion_chat(
            batch_messages, 
            max_tokens=1024, 
            temperature=args.temperature, 
            n=args.gen_num
        )
        
        # 简单校验结果有效性
        if not responses or len(responses) != 2:
            raise ValueError("Empty or incomplete response from VLLM standard call.")
            
    except Exception as e:
        # print(f"  [Warning] Standard generation failed (likely RecursionError): {e}")
        # print(f"  -> Switching to Manual Batching fallback (n=1, prompts duplicated)...")
        
        # --- 策略 B: 降级为手动 Batch (n=1) ---
        # 只有在确实需要多候选 (n>1) 时才进行手动展开，否则说明 n=1 都挂了，没救了
        if args.gen_num > 1:
            try:
                # 1. 手动展开 Prompt: [P1, P1, P2, P2, P3, P3]
                expanded_prompts = []
                for p in batch_messages:
                    for _ in range(args.gen_num):
                        expanded_prompts.append(p)
                
                # 2. 发起 n=1 的请求 (压力转移给 Batch Scheduler，而非 Sequence Fork)
                flat_responses = openai_api.completion_chat(
                    expanded_prompts, 
                    max_tokens=1024, 
                    temperature=args.temperature, 
                    n=1
                )
                
                # 3. 重组结果结构
                # flat_responses 格式通常是 [['ans1a'], ['ans1b'], ['ans2a']...]
                # 我们需要重组为 [['ans1a', 'ans1b'], ['ans2a', 'ans2b']...]
                reconstructed_responses = []
                current_idx = 0
                
                for _ in range(len(batch_messages)): # 遍历 3 个任务
                    group_candidates = []
                    for _ in range(args.gen_num): # 收集该任务的 gen_num 个结果
                        if flat_responses and current_idx < len(flat_responses):
                            item = flat_responses[current_idx]
                            # 兼容处理：提取 list 中的字符串
                            val = item[0] if isinstance(item, list) and item else str(item)
                            group_candidates.append(val)
                            current_idx += 1
                    reconstructed_responses.append(group_candidates)
                
                responses = reconstructed_responses
                
            except Exception as e2:
                print(f"  [Error] Fallback generation also failed: {e2}")
                responses = [] # 彻底失败
        else:
             # 如果 gen_num 已经是 1 还失败，那就真失败了
             responses = []
             
    # 假设 openai_api.completion_batch 已实现
    # 不需要包装，直接传入 prompt list
    #responses = openai_api.completion_chat(batch_messages, max_tokens=1024, temperature=args.temperature, n=args.gen_num)
    
    # 4. 解析结果
    # --- A. 解析 Keywords (合并 n 个候选中的关键词) ---
    all_sparse_keywords = set() # 使用 set 去重
    # responses[0] 是一个列表，包含 n 个生成的回复字符串
    for resp_text in responses[0]:
        try:
            data = extract_json_content(resp_text)
            if data and "keywords" in data:
                kws = data["keywords"]
                if isinstance(kws, list):
                    for k in kws:
                        all_sparse_keywords.add(str(k).strip())
                elif isinstance(kws, str):
                    # 尝试逗号分割
                    for k in kws.split(','):
                        all_sparse_keywords.add(k.strip())
        except Exception:
            pass

    # --- B. 解析 sparse Key Sentences (拼接 n 个候选中的句子) ---
    sparse_resp_list = responses[1] if len(responses) > 1 else []
    # 使用 thinkqe 的方法提取纯文本扩展
    answer_expansions = extract_expansions(sparse_resp_list)
           
    #new_sparse_query_suffix = " ".join(answer_expansions) + " " + ", ".join(list(all_sparse_keywords))
    new_sparse_query_suffix = " ".join(answer_expansions)
    new_dense_query_suffix = " ".join(answer_expansions)

    print(f"  [Rewrite] New Sparse Suffix: {new_sparse_query_suffix}")
    print(f"  [Rewrite] New Dense Suffix: {new_dense_query_suffix}")
        
    # 5. 组合新 Query (原始 Query + 后缀)
    #next_sparse_query = f"{query} {new_sparse_query_suffix}".strip()
    #next_sparse_query = new_sparse_query_suffix

    if len(new_sparse_query_suffix.strip()) > 0:
        q_repeat = int(len(new_sparse_query_suffix.split()) / (len(query.split()) * 3))
        q_repeat = max(q_repeat, 1) # at least 1
    else:
        q_repeat = 1
        
    next_sparse_query = f"{' '.join([query] * q_repeat)} {new_sparse_query_suffix}".strip()

    if len(new_dense_query_suffix.strip()) > 0:
        q_repeat = int(len(new_dense_query_suffix.split()) / (len(query.split()) * 3))
        q_repeat = max(q_repeat, 1) # at least 1
    else:
        q_repeat = 1
        
    next_dense_query = f"{' '.join([query] * q_repeat)} {new_dense_query_suffix}".strip()
    
    return next_sparse_query, next_dense_query, responses

'''
# --- 并行 Query Rewrite 函数 ---
def parallel_query_rewrite(openai_api, query, sparse_passages, dense_passages, args):
    """
    并行生成改写后的 Query:
    这里接收的 sparse_passages 和 dense_passages 实际上可能来自于同一个融合列表。
    函数内部会根据 args.keep_passage_num 进行切片：
    1. sparse_passages[:args.keep_passage_num*2] -> 用于 Sparse Query Refinement (Expansion)
    2. dense_passages[:args.keep_passage_num]    -> 用于 Dense Query Refinement (Expansion/Keywords)
    """
    
    # 1. 构造 Context (Top-N passages)
    # 注意：这里实现了 "top keep_passage_num" 用于稀疏，"top keep_passage_num" 用于稠密
    sparse_context = "\n".join([f"{i+1}. {truncate_text(p, args.max_demo_len)}" for i, p in enumerate(sparse_passages[:args.keep_passage_num])])
    dense_context = "\n".join([f"{i+1}. {truncate_text(p, args.max_demo_len)}" for i, p in enumerate(dense_passages[:args.keep_passage_num])])

    # 2. 构造 Prompts
    prompt_sparse_keywords = get_prompt("refinement_json", query, sparse_context)
    prompt_answer = get_prompt("expansion_json", query, dense_context)

    len_sk = len(global_tokenizer.encode(prompt_sparse_keywords, add_special_tokens=False))
    len_sa = len(global_tokenizer.encode(prompt_answer, add_special_tokens=False))

    # 打印长度信息
    print(f"\n[Token Check] QID: {qid if 'qid' in locals() else 'Unknown'}")
    print(f"  - Sparse Keywords: {len_sk} tokens")
    print(f"  - Sparse Answer:   {len_sa} tokens")

    # 3. 批量调用 LLM (List of List of Dicts)
    batch_messages = [
        prompt_sparse_keywords,
        prompt_answer,
    ]
    
    # --- 策略 A: 尝试标准调用 (n > 1) ---
    try:
        # 只有当 gen_num > 1 时才存在递归风险，如果本来就是 1，直接调
        responses = openai_api.completion_chat(
            batch_messages, 
            max_tokens=1024, 
            temperature=args.temperature, 
            n=args.gen_num
        )
        
        # 简单校验结果有效性
        if not responses or len(responses) != 2:
            raise ValueError("Empty or incomplete response from VLLM standard call.")
            
    except Exception as e:
        # print(f"  [Warning] Standard generation failed (likely RecursionError): {e}")
        # print(f"  -> Switching to Manual Batching fallback (n=1, prompts duplicated)...")
        
        # --- 策略 B: 降级为手动 Batch (n=1) ---
        # 只有在确实需要多候选 (n>1) 时才进行手动展开，否则说明 n=1 都挂了，没救了
        if args.gen_num > 1:
            try:
                # 1. 手动展开 Prompt: [P1, P1, P2, P2, P3, P3]
                expanded_prompts = []
                for p in batch_messages:
                    for _ in range(args.gen_num):
                        expanded_prompts.append(p)
                
                # 2. 发起 n=1 的请求 (压力转移给 Batch Scheduler，而非 Sequence Fork)
                flat_responses = openai_api.completion_chat(
                    expanded_prompts, 
                    max_tokens=1024, 
                    temperature=args.temperature, 
                    n=1
                )
                
                # 3. 重组结果结构
                # flat_responses 格式通常是 [['ans1a'], ['ans1b'], ['ans2a']...]
                # 我们需要重组为 [['ans1a', 'ans1b'], ['ans2a', 'ans2b']...]
                reconstructed_responses = []
                current_idx = 0
                
                for _ in range(len(batch_messages)): # 遍历 3 个任务
                    group_candidates = []
                    for _ in range(args.gen_num): # 收集该任务的 gen_num 个结果
                        if flat_responses and current_idx < len(flat_responses):
                            item = flat_responses[current_idx]
                            # 兼容处理：提取 list 中的字符串
                            val = item[0] if isinstance(item, list) and item else str(item)
                            group_candidates.append(val)
                            current_idx += 1
                    reconstructed_responses.append(group_candidates)
                
                responses = reconstructed_responses
                
            except Exception as e2:
                print(f"  [Error] Fallback generation also failed: {e2}")
                responses = [] # 彻底失败
        else:
             # 如果 gen_num 已经是 1 还失败，那就真失败了
             responses = []
             
    # 假设 openai_api.completion_batch 已实现
    # 不需要包装，直接传入 prompt list
    #responses = openai_api.completion_chat(batch_messages, max_tokens=1024, temperature=args.temperature, n=args.gen_num)
    
    # 4. 解析结果
    # --- A. 解析 Keywords (合并 n 个候选中的关键词) ---
    all_sparse_keywords = set() # 使用 set 去重
    # responses[0] 是一个列表，包含 n 个生成的回复字符串
    for resp_text in responses[0]:
        try:
            data = extract_json_content(resp_text)
            if data and "keywords" in data:
                kws = data["keywords"]
                if isinstance(kws, list):
                    for k in kws:
                        all_sparse_keywords.add(str(k).strip())
                elif isinstance(kws, str):
                    # 尝试逗号分割
                    for k in kws.split(','):
                        all_sparse_keywords.add(k.strip())
        except Exception:
            pass

    # --- B. 解析 sparse Key Sentences (拼接 n 个候选中的句子) ---
    sparse_resp_list = responses[1] if len(responses) > 1 else []
    # 使用 thinkqe 的方法提取纯文本扩展
    answer_expansions = extract_expansions(sparse_resp_list)
           
    new_sparse_query_suffix = " ".join(answer_expansions) + " " + ", ".join(list(all_sparse_keywords))
    new_dense_query_suffix = " ".join(answer_expansions)

    print(f"  [Rewrite] New Sparse Suffix: {new_sparse_query_suffix}")
    print(f"  [Rewrite] New Dense Suffix: {new_dense_query_suffix}")
        
    # 5. 组合新 Query (原始 Query + 后缀)
    #next_sparse_query = f"{query} {new_sparse_query_suffix}".strip()
    next_sparse_query = new_sparse_query_suffix

    if len(new_dense_query_suffix.strip()) > 0:
        q_repeat = int(len(new_dense_query_suffix.split()) / (len(query.split()) * 3))
        q_repeat = max(q_repeat, 1) # at least 1
    else:
        q_repeat = 1
        
    next_dense_query = f"{' '.join([query] * q_repeat)} {new_dense_query_suffix}".strip()
    
    return next_sparse_query, next_dense_query, responses

def llm_rerank(openai_api, searcher, qid_query_list, combined_results, args):
    """
    使用 LLM 对收集到的所有文档进行打分重排序。
    (优化版：对每个 Query 的所有文档批次进行 Batch 并行生成)
    """
    print("\n🚀 Starting LLM Reranking (Global Candidate Pool)...")
    reranked_results = {}
    
    # 参数配置 (保持你原有的设置)
    RERANK_BATCH_SIZE = 30 
    TRUNCATE_LEN = 256  # 文档截断长度

    for qid, query in tqdm(qid_query_list, desc="Reranking"):
        if qid not in combined_results:
            continue
            
        hits = combined_results[qid] # SimpleNamespace(docid, score)
        
        # 1. 获取文档内容
        docs_with_content = []
        for hit in hits:
            try:
                # 从 Lucene 索引获取原始内容
                raw_json = json.loads(searcher.doc(hit.docid).raw())
                # 优先获取 args.answer_key (如 'contents'), 其次尝试 'text'
                content = raw_json.get(args.answer_key, "")
                if not content:
                     content = raw_json.get('text', "")
                docs_with_content.append((hit.docid, content))
            except:
                continue
        
        if not docs_with_content:
            reranked_results[qid] = []
            continue

        doc_scores = {} # {docid: score}

        # --- 收集该 Query 下所有的 Batch Prompt ---
        batch_messages_list = []
        batch_doc_ids_list = [] # 用于后续将分数映射回 DocID

        # 分批构建 Prompt
        for i in range(0, len(docs_with_content), RERANK_BATCH_SIZE):
            batch_docs = docs_with_content[i : i + RERANK_BATCH_SIZE]
            
            # 构造输入列表 [(docid, truncated_text), ...]
            batch_input = [(d[0], truncate_text(d[1], TRUNCATE_LEN)) for d in batch_docs]
            
            # 构造 Rerank Prompt
            prompt = get_rerank_prompt(query, batch_input)
            
            # 直接使用 Prompt 字符串，不包装
            batch_messages_list.append(prompt)
            # 记录这一批次对应的文档 ID，方便后续解析时对应
            batch_doc_ids_list.append([d[0] for d in batch_docs])

        # --- 调用 LLM (Batch Query) ---
        # 只有当列表不为空时才调用
        if batch_messages_list:
            # responses 是一个二维列表: [[cand1], [cand1], ...] (当 n=1 时)
            responses = openai_api.completion_chat(
                batch_messages_list, 
                max_tokens=8192, 
                temperature=0.3, # 重排序建议低温度
                n=1
            )

            # --- 解析并聚合结果 ---
            # 遍历每一个 Batch 的回复
            for response_candidates, ids_in_batch in zip(responses, batch_doc_ids_list):
                if not response_candidates:
                    continue
                
                # 取第一个候选结果 (n=1)
                response_text = response_candidates[0]
                
                # 解析 JSON 分数
                try:
                    json_res = extract_json_content(response_text)
                    if json_res:
                        for docid, score in json_res.items():
                            # 验证该 docid 是否确实属于当前 Batch (防止 LLM 幻觉生成无关 ID)
                            if docid in ids_in_batch:
                                try:
                                    score_float = float(score)
                                    doc_scores[docid] = score_float
                                except:
                                    pass
                except Exception as e:
                    # 仅打印当前 Batch 的错误
                    # print(f"Rerank parse error for qid {qid} batch: {e}")
                    pass
        
        # 3. 整理最终结果
        final_hits = []
        for hit in hits:
            # 优先使用 LLM 分数，如果没有(解析失败)，给 0 分
            new_score = doc_scores.get(hit.docid, 0.0)
            final_hits.append(SimpleNamespace(docid=hit.docid, score=new_score))
            
        # 排序 (降序)
        final_hits.sort(key=lambda x: x.score, reverse=True)
        reranked_results[qid] = final_hits

    return reranked_results

def main():
    parser = argparse.ArgumentParser()
    # 核心路径参数
    parser.add_argument('--index', type=str, required=True, help="Path to Sparse Index")
    parser.add_argument('--dense-index', type=str, required=True, help="Path to Dense Index")
    parser.add_argument('--dense-encoder', type=str, required=True, help="Path to Dense Encoder Model")
    parser.add_argument('--dense-encoder-type', type=str, default='diver',
                        choices=['diver', 'stella', 'bge-m3', 'gte', 'e5', 'bert', 'reasonir', 'bge-reasoner'],
                        help="Type of dense encoder")
    parser.add_argument('--dense-device', type=str, default="cuda:0", help="CUDA device for dense retriever after CUDA_VISIBLE_DEVICES remapping")
    parser.add_argument('--dense-max-length', type=int, default=512, help="Max length for non-Diver dense encoders")
    parser.add_argument('--query_instruction', type=str, default=None, help="Instruction for retrieval query")
    parser.add_argument('--topics', type=str, required=True, help="Path to Queries (TSV)")
    parser.add_argument('--qrels', type=str, default=None, help="Path to Qrels")
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--generation_model', type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
    parser.add_argument('--generation_backend', type=str, default="vllm", choices=["vllm", "transformers", "llama_cpp"],
                        help="Backend for query generation")
    parser.add_argument('--generation_device', type=str, default="cuda:0",
                        help="CUDA device for transformers generation backend after CUDA_VISIBLE_DEVICES remapping")
    parser.add_argument('--generation_base_url', type=str, default="http://127.0.0.1:8000/v1",
                        help="OpenAI-compatible base URL for llama.cpp generation backend")
    
    # 检索参数
    parser.add_argument('--hits', type=int, default=100, help="Number of hits per retrieval")
    parser.add_argument('--num_interaction', type=int, default=3, help="Number of iterations")
    parser.add_argument('--keep_passage_num', type=int, default=5, help="Top N passages to use for rewrite")
    parser.add_argument('--max_demo_len', type=int, default=128, help="Truncation length for context passages")
    
    # LLM 参数
    parser.add_argument('--refinement_max_count', type=int, default=5, help="Number of keywords to extract")
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--max_tokens', type=int, default=2048)
    parser.add_argument('--openai_api_key', type=str, default="none")
    parser.add_argument('--no_thinking', action='store_true', default=False)
    
    # 其他配置
    parser.add_argument('--trec_python_path', type=str, default="python3")
    parser.add_argument('--answer_key', type=str, default="contents", help="JSON key for document text")
    parser.add_argument('--output-format', type=str, default="trec")
    
    # Pyserini 兼容性参数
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
    # 额外参数
    parser.add_argument('--rerank_batch_size', type=int, default=32)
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

    # ================= 1. 初始化模型 =================
    print("Initializing Models...")
    
    # 1.1 LLM generation backend
    if args.generation_backend == "transformers":
        from vllm_server.transformers_completion import TransformersCompletion
        openai_api = TransformersCompletion(model_name=args.generation_model, control_thinking=args.no_thinking, device=args.generation_device)
    elif args.generation_backend == "llama_cpp":
        from vllm_server.llama_cpp_completion import LlamaCppCompletion
        openai_api = LlamaCppCompletion(
            model_name=args.generation_model,
            base_url=args.generation_base_url,
            api_key=args.openai_api_key,
            control_thinking=args.no_thinking,
        )
    else:
        from vllm_server.vllm_completion import VLLMCompletion
        openai_api = VLLMCompletion(model_name=args.generation_model, control_thinking=args.no_thinking)
    
    # 1.2 Sparse Searcher (BM25)
    print(f"Loading Sparse Index: {args.index}")
    sparse_searcher = LuceneSearcher(args.index)
    if not args.disable_bm25_param and args.k1 is not None and args.b is not None:
        sparse_searcher.set_bm25(args.k1, args.b)
    else:
        sparse_searcher.set_bm25(0.9, 0.4) # Default MS MARCO params


    # 1.3 Dense Searcher (FAISS + Encoder)
    dense_searcher = DenseSearchInterface(args)

    # ================= 2. 准备数据 =================
    # 加载 Queries
    query_iterator = get_query_iterator(args.topics, TopicsFormat(args.topics_format))
    # 转换为 list
    if "BRIGHT" in args.topics:
        org_qid_query_list = [(str(k), v) for k, v in query_iterator]
    else:
        # 如果不是 BRIGHT，可能需要过滤 qrels
        # 这里简化处理，假设全量
        org_qid_query_list = [(str(k), v) for k, v in query_iterator]

    print(f"Total queries: {len(org_qid_query_list)}")

    # 初始状态：每一轮的 query 都是原始 query，后面会被改写
    current_sparse_queries = {qid: q for qid, q in org_qid_query_list}
    current_dense_queries = {qid: q for qid, q in org_qid_query_list}
    
    # 存储检索结果
    last_sparse_results = {} # {qid: hits}
    last_dense_results = {}
    last_combined_results = {} # {qid: hits} (Merge后的 Top-K)
    if args.resume_merged_trec:
        print(f"Loading resume merged results from: {args.resume_merged_trec}")
        last_combined_results = load_trec_results(args.resume_merged_trec, top_k=args.hits)
        print(f"Loaded resume merged results for {len(last_combined_results)} queries.")
    
    # [1. 全局候选池] 用于收集所有轮次的文档，最后进行 Rerank
    # 结构: {qid: set(docids)}
    #global_candidate_pool = {qid: set() for qid, _ in org_qid_query_list}

    trec_eval = TrecEvaluator(args.trec_python_path)

    # ================= 3. 迭代循环 =================
    for round_idx in range(args.start_round, args.num_interaction + 1):
        print(f"\n========== Round {round_idx} ==========")
        output_prefix = os.path.join(args.output_dir, f"round{round_idx}")
        round_metrics = {}

        # --- [Step 0] Query Rewrite (非第一轮) ---
        if round_idx > 0:
            print(">>> Performing Hybrid Feedback Query Rewrite (Using Merged Results)...")
            
            # 准备数据进行并行改写
            for qid, original_query in tqdm(org_qid_query_list, desc="Rewriting"):
                
                # [CHANGE]: 这里不再分别读取 sparse/dense 结果，而是读取上一轮 Merge 后的 Combined Results
                # 融合结果已经在 Step 3 计算并存入 last_combined_results
                merged_hits = last_combined_results.get(qid, [])
                
                # 提取文档内容
                # 我们需要足够的文档：Sparse Rewrite 需要 2*keep_passage_num, Dense Rewrite 需要 keep_passage_num
                # 因为 merged_hits 已经排好序，我们直接取 max_needed 即可
                max_needed_docs = args.keep_passage_num * 2
                merged_docs_content = []
                
                for h in merged_hits[:max_needed_docs]:
                    try:
                        raw = json.loads(sparse_searcher.doc(h.docid).raw())
                        content = raw.get(args.answer_key, "") or raw.get('text', "")
                        merged_docs_content.append(content)
                    except: pass
                
                # [CHANGE]: 调用并行改写时，Sparse 和 Dense 都传入同一个 merged_docs_content
                # parallel_query_rewrite 内部逻辑是:
                # sparse_passages 参数取前 [0 : keep_passage_num*2] -> 符合稀疏要求 (Top 2N)
                # dense_passages  参数取前 [0 : keep_passage_num]   -> 符合稠密要求 (Top N)
                next_sparse_q, next_dense_q, _ = parallel_query_rewrite(
                    openai_api, original_query, merged_docs_content, merged_docs_content, args
                )
                
                current_sparse_queries[qid] = next_sparse_q
                current_dense_queries[qid] = next_dense_q
            
            # 保存改写后的 Query 方便 debug
            save_json(current_sparse_queries, output_prefix + "_sparse_queries.json")
            save_json(current_dense_queries, output_prefix + "_dense_queries.json")

        # --- [Step 1] Sparse Retrieval ---
        print(">>> Sparse Retrieval...")
        temp_sparse_res = {}
        # 构造 list
        sparse_q_list = [(qid, current_sparse_queries[qid]) for qid, _ in org_qid_query_list]
        
        # 串行检索
        for qid, q_text in tqdm(sparse_q_list, desc="Sparse Search"):
            hits = sparse_searcher.search(q_text, k=args.hits*10)
            temp_sparse_res[qid] = hits
            # [收集文档到全局池]
            #for h in hits:
                #global_candidate_pool[qid].add(h.docid)
        last_sparse_results = temp_sparse_res

        # 保存 Sparse 结果并评估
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
        
        # 批量检索 (GPU 加速)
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
                    # [收集文档到全局池]
                    #for h in b_hits:
                        #global_candidate_pool[b_qid].add(h.docid)
                batch_qids = []
                batch_texts = []
        last_dense_results = temp_dense_res

        # 保存 Dense 结果并评估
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

        # 辅助函数：调整了默认 tau 值
        def calculate_js_confidence(scores, tau=0.01): # [修改2] 降低 tau (0.1 -> 0.05) 放大学分差异
            if len(scores) <= 1:
                return 0.0
            scores = np.array(scores)
            # 为了防止 tau 过小导致 exp 溢出，可以先减去最大值 (数学上等价，更稳定)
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
                
                # [修改3] 引入极化指数 Gamma (比如 2.0)。
                # Gamma > 1 时，置信度高的一方会形成碾压优势，将 ratio 强势推向两端
                #gamma = 2.0 
                js_conf_sparse = calculate_js_confidence(s_scores, tau=args.tau) ** args.gamma
                js_conf_dense = calculate_js_confidence(d_scores, tau=args.tau) ** args.gamma
                
                total_conf = js_conf_sparse + js_conf_dense
                
                if total_conf > 1e-9:
                    dense_ratio = js_conf_dense / total_conf
                    
                    # [修改1] 放宽边界到 [0.1, 0.9]，允许更加极端的权重分配
                    # (即 0.1 + 0.8 * dense_ratio)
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

        # 保存 Merged 结果并评估
        merged_trec_file = output_prefix + "_merged.trec"
        with open(merged_trec_file, 'w', encoding='utf-8') as f:
            for qid, hits in combined_res.items():
                for i, h in enumerate(hits):
                    f.write(f"{qid} Q0 {h.docid} {i+1} {h.score:.6f} Merged\n")
        
        if args.qrels:
            metrics = trec_eval.predefined_bright_trec(args.qrels, merged_trec_file)
            round_metrics["merged"] = metrics
            print(f"  [Merged] NDCG@10: {metrics.get('ndcg@10', 0):.4f}")
            
            # 汇总保存本轮指标
            save_json(round_metrics, output_prefix + "_all_metrics.json")

    # ================= 4. 最终 LLM 重排序 (对全局候选池) =================
    '''
    # 4.1 准备数据
    # [2. 准备最终输入] 将 global_candidate_pool 转换为 llm_rerank 需要的格式 {qid: [SimpleNamespace]}
    # 分数暂设为 0，因为都要重排
    print(f"\nPreparing global candidate pool for {len(global_candidate_pool)} queries...")
    final_input_results = {}
    for qid, doc_set in global_candidate_pool.items():
        if not doc_set:
            continue
        final_input_results[qid] = [SimpleNamespace(docid=d, score=0.0) for d in doc_set]

    # 4.2 卸载 Dense 模型释放显存
    dense_searcher.unload()
    
    # 4.3 使用 LLM 对全局池进行 Rerank
    final_reranked_results = llm_rerank(
        openai_api, 
        sparse_searcher, 
        org_qid_query_list, 
        final_input_results, # 使用全局池作为输入
        args
    )
    
    # 4.4 保存最终结果
    final_trec_file = os.path.join(args.output_dir, "final_llm_reranked.trec")
    with open(final_trec_file, 'w') as f:
        for qid, hits in final_reranked_results.items():
            for i, h in enumerate(hits):
                f.write(f"{qid} Q0 {h.docid} {i+1} {h.score:.6f} LLM_Rerank\n")

    if args.qrels:
        metrics = trec_eval.predefined_bright_trec(args.qrels, final_trec_file)
        print(f"\n✅ FINAL Rerank Metrics: {json.dumps(metrics, indent=2)}")
        save_json(metrics, os.path.join(args.output_dir, "final_metrics.json"))
    '''
    print("Done!")

if __name__ == '__main__':
    main()