import os
import torch
from safetensors.torch import save_file

# 模型路径
model_path = "/home/ubuntu/lisl/model/bge-m3"
bin_file = os.path.join(model_path, "pytorch_model.bin")
safetensors_file = os.path.join(model_path, "model.safetensors")

def convert():
    if not os.path.exists(bin_file):
        print(f"❌ 错误: 找不到文件 {bin_file}")
        return
    
    if os.path.exists(safetensors_file):
        print(f"✅ model.safetensors 已存在，无需转换: {safetensors_file}")
        return

    print(f"正在加载: {bin_file} ...")
    try:
        # 尝试直接使用 torch.load 加载 state_dict
        # 如果环境限制非常严格，这一步可能会失败，那就必须升级 PyTorch 了
        state_dict = torch.load(bin_file, map_location="cpu")
        
        print(f"正在保存为 Safetensors: {safetensors_file} ...")
        save_file(state_dict, safetensors_file)
        print("✅ 转换成功！")
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        print("提示: 如果 torch.load 被完全禁用，你需要在一个 PyTorch 版本较高(v2.6+)的环境中进行转换，或者直接下载 model.safetensors 文件。")

if __name__ == "__main__":
    convert()