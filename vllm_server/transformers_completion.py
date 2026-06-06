import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class TransformersCompletion:
    def __init__(self, model_name, api_key=None, control_thinking=False, device="cuda:0"):
        self.model_name = model_name
        self.control_thinking = control_thinking
        self.device = device
        print(f"Loading Transformers generation model: {model_name} on {device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map={"": device},
            trust_remote_code=True,
        )
        self.model.eval()

    def _format_prompt(self, message):
        if isinstance(message, list):
            prompt = self.tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = str(message)
        if self.control_thinking:
            prompt += "Okay, I think I have finished thinking.\n</think>\n"
        return prompt

    def _generate_one(self, prompt, max_tokens, temperature, top_p, n):
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        do_sample = temperature is not None and temperature > 0
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                num_return_sequences=n,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[-1]
        return [self.tokenizer.decode(out[prompt_len:], skip_special_tokens=True) for out in outputs]

    def completion_chat(self, messages, top_passages=None, max_tokens=32768, temperature=1, top_p=1, n=1):
        print(f"args: max_tokens={max_tokens}, temperature={temperature}, top_p={top_p}, n={n}")
        if isinstance(messages, str):
            batch = [messages]
        else:
            batch = messages
        results = []
        for message in batch:
            prompt = self._format_prompt(message)
            print(f"INPUT TO the model: {prompt}")
            results.append(self._generate_one(prompt, max_tokens, temperature, top_p, n))
        return results
