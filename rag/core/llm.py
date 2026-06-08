from openai import OpenAI
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from rag.config import config


class LLM:
    def __init__(self, model: str = None, api_key: str = None, base_url: str = None):
        self.model = model or config.DEEPSEEK_MODEL
        api_key = api_key or config.DEEPSEEK_API_KEY
        base_url = base_url or config.DEEPSEEK_BASE_URL

        # 初始化DeepSeek客户端
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )

    def chat(self, prompt: str) -> str:
        """调用大模型生成回答"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM调用失败: {e}")
            return f"[错误] 大模型调用失败: {e}\n\n原始prompt:\n{prompt}"