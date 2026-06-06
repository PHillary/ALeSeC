import requests


class LlamaCppCompletion:
    def __init__(self, model_name, base_url="http://127.0.0.1:8000/v1", api_key="none", control_thinking=False):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "none"
        self.control_thinking = control_thinking
        self.chat_url = f"{self.base_url}/chat/completions"

    def _format_messages(self, message):
        if isinstance(message, list):
            messages = message
        else:
            messages = [{"role": "user", "content": str(message)}]
        if self.control_thinking:
            messages = list(messages)
            messages.append({"role": "assistant", "content": "Okay, I think I have finished thinking.\n</think>\n"})
        return messages

    def _generate_one(self, message, max_tokens, temperature, top_p, n):
        payload = {
            "model": self.model_name,
            "messages": self._format_messages(message),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": n,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        response = requests.post(self.chat_url, json=payload, headers=headers, timeout=600)
        response.raise_for_status()
        data = response.json()
        
        outputs = []
        for choice in data.get("choices", []):
            message = choice.get("message", {})
            content = message.get("content") or message.get("reasoning_content") or ""
            outputs.append(content)
        return outputs

    def completion_chat(self, messages, top_passages=None, max_tokens=32768, temperature=1, top_p=1, n=1):
        print(f"args: max_tokens={max_tokens}, temperature={temperature}, top_p={top_p}, n={n}")
        if isinstance(messages, str):
            batch = [messages]
        else:
            batch = messages
        results = []
        for message in batch:
            print(f"INPUT TO the model: {message}")
            results.append(self._generate_one(message, max_tokens, temperature, top_p, n))
        return results
