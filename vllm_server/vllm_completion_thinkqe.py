from vllm import LLM, SamplingParams
import os
from time import sleep
from transformers import AutoTokenizer
import torch
from vllm.sampling_params import GuidedDecodingParams
import json

import inspect
print("LLM loaded from:", inspect.getfile(LLM))


class VLLMCompletion(object):
    def __init__(
            self,
            model_name="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
            eos_token="<|endoftext|>",
            api_key=None,  # kept for interface compatibility
            control_thinking=False
    ):

        self.model_name = model_name
        self.eos_token = eos_token
        self.control_thinking = control_thinking
        
        # Initialize vLLM engine
        #MY_GPU_COUNT = torch.cuda.device_count()
        MY_GPU_COUNT = 2
        print(f"MY_GPU_COUNT: {MY_GPU_COUNT}")
        
        # Initialize vLLM using the new LLM class
        self.engine = LLM(
            model=model_name,
            gpu_memory_utilization=0.9,
            max_model_len=8192,
            tensor_parallel_size=MY_GPU_COUNT,
            disable_custom_all_reduce=True,
            dtype="float16",
            enforce_eager=True,
            # 新增
            distributed_executor_backend="mp",
            trust_remote_code=True,

            #swap_space=4,                  # 临时缓存
            #cpu_offload_gb=8,             # ✅ 模型权重卸载到 CPU (单位 GB)
            #enforce_eager=True,            # 动态执行模式，防止显存碎片化
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
    '''
    def _generate(self, prompt, sampling_params):
        outputs = self.engine.generate(prompt, sampling_params, streaming=True)

        results = []
        for output in outputs:
            for generated_output in output.outputs:
                results.append(generated_output.text)
                #obj = json.loads(generated_output.text)
                #results.append(obj["answer"])
        return results
    '''
    def _generate(self, prompt, sampling_params, max_retries=3):
        """
        调用 vLLM 生成，若 outputs 为空则最多 retry max_retries 次。
        """
        for attempt in range(1, max_retries + 1):
            try:
                outputs = self.engine.generate(prompt, sampling_params)
                print(f"outputs: {outputs}")

                results = []
                for output in outputs:
                    candidates = []
                    for generated_output in output.outputs:
                        if generated_output.text.strip():  # 确保不是空
                            candidates.append(generated_output.text)
                            #results.append(generated_output.text)
                    results.append(candidates)

                if results:  # 如果有结果就返回
                    return results
                else:
                    print(f"[Retry {attempt}/{max_retries}] Empty output, retrying...")

            except Exception as e:
                import traceback
                print(f"[Retry {attempt}/{max_retries}] Exception type: {type(e)}")
                print(f"[Retry {attempt}/{max_retries}] Exception details: {e}")
                traceback.print_exc()

        # 最终还是失败
        print("❌ Generation failed after maximum retries.")
        return []


    def completion_chat(self, messages, top_passages=None, max_tokens=32768, temperature=1, top_p=1, n=1):
        print(f"args: max_tokens={max_tokens}, temperature={temperature}, top_p={top_p}, n={n}")
        def parse_messages(messages):
            if self.control_thinking:
                print('Adding no-thinking messages.')
                base_message = self.tokenizer.decode(self.tokenizer.apply_chat_template(messages, add_generation_prompt=True))
                return base_message + 'Okay, I think I have finished thinking.' + "\n</think>\n"
            else:
                return self.tokenizer.decode(self.tokenizer.apply_chat_template(messages, add_generation_prompt=True))
            
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            n=n,
            #guided_decoding=guided_params
        )

        prompt = parse_messages(messages)
        #prompt = messages
        print(f"INPUT TO the model: {prompt}")
        '''
        get_result = False
        while not get_result:
            try:
                responses = self._generate(prompt, sampling_params)
                get_result = True
            except:
                sleep(1)
        '''
        responses = self._generate(prompt, sampling_params)
        if isinstance(prompt, str) and len(responses) == 1 and isinstance(responses[0], list):
            return responses[0]

        return responses 
