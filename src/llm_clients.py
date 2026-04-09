import os
import openai
import anthropic

class OpenAIClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        openai.api_key = self.api_key

    def generate(self, model: str, prompt: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()

class AnthropicClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = anthropic.Client(api_key=self.api_key)

    def generate(self, model: str, prompt: str, max_tokens: int = 256, temperature: float = 0.2) -> str:
        response = self.client.completions.create(
            model=model,
            max_tokens_to_sample=max_tokens,
            temperature=temperature,
            prompt=anthropic.HUMAN_PROMPT + prompt + anthropic.AI_PROMPT,
        )
        return response.completion.strip()
