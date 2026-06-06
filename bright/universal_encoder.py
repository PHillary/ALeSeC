import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModel, AutoTokenizer
from pyserini.encode import QueryEncoder, DocumentEncoder
import numpy as np

# 尝试导入 BGE/FlagEmbedding 的库
try:
    from FlagEmbedding import BGEM3FlagModel, FlagLLMModel
    HAS_FLAG_EMBEDDING = True
except ImportError:
    HAS_FLAG_EMBEDDING = False

class UniversalEncoder(QueryEncoder, DocumentEncoder):
    # [UPDATE] 这里的 max_length 默认值改不改无所谓，关键看外部传入
    def __init__(self, model_name, model_type='diver', device='cuda:3', max_length=512, query_instruction=None):
        self.device = device
        self.model_type = model_type.lower()
        self.max_length = max_length
        self.model_name = model_name
        self.query_instruction = query_instruction
        
        print(f"Loading {self.model_type} model: {model_name}")
        print(f"   Max Length: {self.max_length}")

        # --- 1. BGE-M3 ---
        if self.model_type == 'bge-m3':
            if not HAS_FLAG_EMBEDDING:
                raise ImportError("Please install FlagEmbedding")
            self.model = BGEM3FlagModel(model_name, use_fp16=True, device=device)
            self.tokenizer = None 

        # --- 2. BGE-Reasoner ---
        elif self.model_type == 'bge-reasoner':
            if not HAS_FLAG_EMBEDDING:
                raise ImportError("Please install FlagEmbedding")
            
            # 索引构建时(Document)，通常不需要 instruction；查询时使用传入的 retrieval instruction。
            instruction = self.query_instruction or "Given a query, retrieve relevant documents that provide the reasoning or solution."
            self.model = FlagLLMModel(
                model_name,
                query_instruction_for_retrieval=instruction,
                query_instruction_format="Instruct: {}\nQuery: {}",
                devices=device,
                use_fp16=True,
                query_max_length=self.max_length,
                passage_max_length=self.max_length,
                convert_to_numpy=True,
            )
            self.tokenizer = None

        # --- 3. ReasonIR ---
        elif self.model_type == 'reasonir':
            self.model = AutoModel.from_pretrained(
                model_name, 
                trust_remote_code=True, 
                torch_dtype="float16"
            )
            self.model.to(self.device)
            self.model.eval()
            self.tokenizer = None 

        # --- 4. Transformers 通用处理 ---
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).eval()
            self.model.to(self.device)

    def average_pool(self, last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

    def last_token_pool(self, last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

    def encode(self, texts, is_query=True):
        if isinstance(texts, str):
            texts = [texts]

        # --- BGE-M3 ---
        if self.model_type == 'bge-m3':
            # BGE-M3 默认输出已经是归一化的 numpy 数组，直接返回即可
            embeddings = self.model.encode(texts, batch_size=len(texts), max_length=self.max_length)['dense_vecs']
            return embeddings

        # --- BGE-Reasoner ---
        if self.model_type == 'bge-reasoner':
            if is_query:
                embeddings = self.model.encode_queries(
                    texts, batch_size=len(texts), max_length=self.max_length, convert_to_numpy=True
                )
            else:
                # 显式传入 max_length
                embeddings = self.model.encode_corpus(texts, max_length=self.max_length)
            
            # 如果是 numpy，转 Tensor 以便用 torch 做归一化
            if isinstance(embeddings, np.ndarray):
                embeddings = torch.from_numpy(embeddings).to(self.device)
            
            # 强制 L2 归一化
            embeddings = F.normalize(embeddings, p=2, dim=1)
            
            # 【关键修正】必须转回 numpy，否则 build_some_index.py 会报错
            return embeddings.detach().cpu().numpy()

        # --- ReasonIR ---
        if self.model_type == 'reasonir':
            instruction = self.query_instruction if (is_query and self.query_instruction) else ""
            
            with torch.inference_mode():
                try:
                    embeddings = self.model.encode(texts, instruction=instruction, max_length=self.max_length)
                except TypeError:
                    embeddings = self.model.encode(texts, instruction=instruction)

            # ReasonIR 必须手动归一化
            if isinstance(embeddings, np.ndarray):
                embeddings = torch.from_numpy(embeddings).to(self.device)
            
            embeddings = F.normalize(embeddings, p=2, dim=1)
            
            # 【关键修正】确保返回 numpy
            if isinstance(embeddings, torch.Tensor):
                return embeddings.detach().cpu().numpy()
            return embeddings

        # --- Transformers 通用流程 ---
        if self.model_type == 'e5':
            prefix = "query: " if is_query else "passage: "
            texts = [prefix + t for t in texts]
        
        inputs = self.tokenizer(texts, max_length=self.max_length, padding=True, truncation=True, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            
            if self.model_type == 'diver':
                embeddings = self.last_token_pool(outputs.last_hidden_state, inputs['attention_mask'])
            elif self.model_type == 'stella':
                embeddings = self.average_pool(outputs.last_hidden_state, inputs['attention_mask'])
            else:
                embeddings = self.average_pool(outputs.last_hidden_state, inputs['attention_mask'])

            embeddings = F.normalize(embeddings, p=2, dim=1)
            
        return embeddings.detach().cpu().numpy()