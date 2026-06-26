from openai import OpenAI
from typing import Iterator
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from rag.config import config

_CLIENT = None


def get_client(api_key: str, base_url: str) -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(api_key=api_key, base_url=base_url)
    return _CLIENT


class LLM:
    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        base_url: str = None,
    ):
        self.model = model or config.DEEPSEEK_MODEL
        self.api_key = api_key or config.DEEPSEEK_API_KEY
        self.base_url = base_url or config.DEEPSEEK_BASE_URL
        self.client = get_client(self.api_key, self.base_url)

    def chat(self, prompt: str) -> str:
        """阻塞式调用，返回完整字符串（兼容旧调用方）"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ LLM调用失败: {e}")
            return f"[错误] 大模型调用失败: {e}"

    def chat_stream(self, prompt: str) -> Iterator[str]:
        """
        流式调用，逐 token yield 字符串片段。
        首个 token 通常在 200-400ms 内到达，用户立刻看到输出。

        用法示例：
            for chunk in llm.chat_stream(prompt):
                print(chunk, end="", flush=True)

        如果你用 FastAPI，配合 StreamingResponse + EventSourceResponse 使用。
        """
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=300,
                stream=True,   # ← 关键：开启流式
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            print(f"❌ LLM流式调用失败: {e}")
            yield f"[错误] 大模型调用失败: {e}"