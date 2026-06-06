import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os

class ContrieverEncoder:
    def __init__(self, model_name, device='cuda:0'):
        self.device = device
        print(f"Loading Contriever model from: {model_name}")
        
        # 检查是否使用了 safetensors，以规避 torch.load 漏洞限制
        use_safe = False
        if os.path.exists(os.path.join(model_name, "model.safetensors")):
            use_safe = True
            print("Detected model.safetensors, using safetensors loading (Secured).")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 关键修改：添加 use_safetensors=True
        # 如果 convert 成功，这里将直接读取 safetensors 文件，不再调用受限的 torch.load
        self.model = AutoModel.from_pretrained(
            model_name, 
            use_safetensors=use_safe
        ).eval()
        
        self.model.to(self.device)

    def mean_pooling(self, token_embeddings, mask):
        token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
        sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
        return sentence_embeddings

    def encode(self, texts, titles=None, max_length=512):
        if isinstance(texts, str):
            texts = [texts]
            
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            outputs = self.model(**inputs)
            embeddings = self.mean_pooling(outputs[0], inputs['attention_mask'])
            # 归一化，这对检索至关重要
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            
        return embeddings.detach().cpu().numpy()