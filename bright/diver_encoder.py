import torch
from transformers import AutoModel, AutoTokenizer
from pyserini.encode import QueryEncoder, DocumentEncoder

class DiverEncoder(QueryEncoder, DocumentEncoder):
    def __init__(self, model_name, device='cuda:3'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).eval()
        self.model.to(self.device)

    # 逻辑直接复制自 retrievers.py
    def last_token_pool(self, last_hidden_states, attention_mask):
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            # 确保维度匹配
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

    def encode(self, texts, titles=None, max_length=4096):
        # 确保输入是列表
        if isinstance(texts, str):
            texts = [texts]
            
        # 这里的 max_length 参考 retrievers.py
        inputs = self.tokenizer(texts, max_length=max_length, padding=True, truncation=True, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            outputs = self.model(**inputs)
            # 使用 Last Token Pooling
            embeddings = self.last_token_pool(outputs.last_hidden_state, inputs['attention_mask'])
            
            # 归一化 (retrievers.py 中使用了 normalize)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
        return embeddings.detach().cpu().numpy()