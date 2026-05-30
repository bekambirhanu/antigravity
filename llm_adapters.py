import os
from typing import Optional, Dict
import json

class LLMAdapter:
    """Base class for LLM integrations."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
    
    def query(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        raise NotImplementedError
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count (4 chars ≈ 1 token for English)."""
        return len(text) // 4


class ChatGPTAdapter(LLMAdapter):
    """OpenAI ChatGPT integration."""
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
            self.model = "gpt-3.5-turbo"  # Fast and cheap for testing
        except ImportError:
            raise ImportError("Install openai: pip install openai")
    
    def query(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,
            max_tokens=1000
        )
        
        return response.choices[0].message.content


class ClaudeAdapter(LLMAdapter):
    """Anthropic Claude integration."""
    
    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)
        try:
            import anthropic
            self.client = anthropic.Anthropic(
                api_key=api_key or os.getenv('ANTHROPIC_API_KEY')
            )
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")
    
    def query(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        message = self.client.messages.create(
            model="claude-3-haiku-20240307",  # Fast model for testing
            max_tokens=1000,
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text


class LocalLLMAdapter(LLMAdapter):
    """Local LLM via Ollama or similar."""
    
    def __init__(self, base_url: str = "http://localhost:11434"):
        super().__init__(None)
        self.base_url = base_url
        import requests
        self.requests = requests
    
    def query(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        try:
            response = self.requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": "codellama",
                    "prompt": prompt,
                    "stream": False
                }
            )
            return response.json()['response']
        except Exception as e:
            return f"[Local LLM Error: {e}]"


def get_adapter(model_type: str = "chatgpt", **kwargs) -> LLMAdapter:
    """Factory function to get the right adapter."""
    adapters = {
        "chatgpt": ChatGPTAdapter,
        "claude": ClaudeAdapter,
        "local": LocalLLMAdapter
    }
    
    if model_type not in adapters:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(adapters.keys())}")
    
    return adapters[model_type](**kwargs)