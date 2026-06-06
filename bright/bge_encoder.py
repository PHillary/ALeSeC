import torch
from transformers import AutoModel, AutoTokenizer
from pyserini.encode import QueryEncoder, DocumentEncoder

class BgeEncoder(QueryEncoder, DocumentEncoder):
    def __init__(self, model_name, device='cuda'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=torch.float16).eval()
        # (我们遵循之前的修复：删除 device_map="auto")
        self.model.to(self.device)

    # (!!!) BGE 使用 CLS Pooling
    def _cls_pool(self, last_hidden_states):
        # [:, 0] 代表获取所有 batch 里的 [CLS] token (第0个 token)
        return last_hidden_states[:, 0]

    def encode(self, texts, titles=None, max_length=512): # BGE 通常使用 512
        # 确保输入是列表
        if isinstance(texts, str):
            texts = [texts]
            
        # 注意：BGE 模型不需要查询指令 (Instruction) 来编码文档
        # 但在 *查询* 时可能需要 (见 hybird.py 的修改)
            
        inputs = self.tokenizer(texts, max_length=max_length, padding=True, truncation=True, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            outputs = self.model(**inputs)
            
            # (!!!) 使用 CLS Pooling
            embeddings = self._cls_pool(outputs.last_hidden_state)
            
            # (!!!) BGE 需要 Normalize
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
        return embeddings.detach().cpu().numpy()