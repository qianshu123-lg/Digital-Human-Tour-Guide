# rag/ingestion/extractor.py - 完整版

import json
from openai import AsyncOpenAI
from rag.config import config

_PROMPT = """
你是景区数据结构化助手。从下面的景区文档中抽取结构化信息。

返回 JSON 数组，每个元素代表一个条目，字段如下（没有的留空字符串）：
- name: 景点/项目名称
- category: 类别，只能是"景点/票务/表演/餐饮/交通"之一
- description: 简介，不超过150字
- open_time: 开放时间
- ticket_price: 票价
- duration: 游览时长建议
- tips: 注意事项

只返回 JSON 数组，不要任何解释，不要 markdown 代码块。

文档内容：
{text}
"""


class StructuredExtractor:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )

    async def extract_async(self, text: str, scenic_id: str = "") -> dict:
        """
        从文本中抽取结构化数据

        Args:
            text: 文档纯文本内容
            scenic_id: 景区ID（仅用于日志）

        Returns:
            dict: 包含 items, status, error 的字典
        """
        if not text or len(text.strip()) < 10:
            return {
                "scenic_id": scenic_id,
                "items": [],
                "status": "error",
                "error": "文本内容过短或为空"
            }

        try:
            # 截断过长的文本（防止超出 token 限制）
            max_length = 8000
            if len(text) > max_length:
                text = text[:max_length]
                print(f"⚠️ 文本过长，已截断至 {max_length} 字符")

            resp = await self.client.chat.completions.create(
                model=config.DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": _PROMPT.format(text=text)}],
                temperature=0.0,
                max_tokens=3000,
            )

            raw = resp.choices[0].message.content.strip()
            # 清理 markdown 代码块标记
            raw = raw.replace("```json", "").replace("```", "").strip()

            items = json.loads(raw)

            # 确保返回的是列表
            if not isinstance(items, list):
                items = [items] if items else []

            return {
                "scenic_id": scenic_id,
                "items": items,
                "status": "ok",
                "error": None
            }

        except json.JSONDecodeError as e:
            return {
                "scenic_id": scenic_id,
                "items": [],
                "status": "error",
                "error": f"JSON解析失败: {str(e)}"
            }
        except Exception as e:
            return {
                "scenic_id": scenic_id,
                "items": [],
                "status": "error",
                "error": f"LLM调用失败: {str(e)}"
            }