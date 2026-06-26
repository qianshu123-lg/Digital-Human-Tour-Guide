import json
import re
from openai import AsyncOpenAI
from rag.config import config

_PROMPT = """
你是景区数据结构化助手。从下面的景区文档中抽取结构化信息。

返回 JSON 数组，每个元素代表一个条目，字段如下（没有的留空字符串）：
- name: 景点/项目名称
- category: 类别，只能是"景点/票务/表演/餐饮/交通/路线"之一
- description: 简介，不超过150字
- open_time: 开放时间（非路线类填写）
- ticket_price: 票价（非路线类填写）
- duration: 游览时长建议（如果是路线，填写预计花费的小时数）
- tips: 注意事项
- waypoints: 如果是路线类别，需要提供顺序节点数组，每个节点包含：
  * name: 节点名称
  * order: 顺序编号（从1开始）
  * description: 该节点的简要说明（可选）

如果不是路线类别，waypoints 为空数组。

特别说明：
1. 对于路线类条目，duration 填写预计小时数（纯数字，如"2.5"）
2. 路线的 description 填写整体路线简介
3. 路线的 open_time、ticket_price 留空字符串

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
                max_tokens=4000,
            )

            raw = resp.choices[0].message.content.strip()
            # 清理 markdown 代码块标记
            raw = raw.replace("```json", "").replace("```", "").strip()

            items = json.loads(raw)

            # 确保返回的是列表
            if not isinstance(items, list):
                items = [items] if items else []

            # 后处理：确保每个条目都有正确的字段
            for item in items:
                # 确保必填字段存在
                item.setdefault("name", "")
                item.setdefault("category", "")
                item.setdefault("description", "")
                item.setdefault("open_time", "")
                item.setdefault("ticket_price", "")
                item.setdefault("duration", "")
                item.setdefault("tips", "")
                item.setdefault("waypoints", [])

                # 如果是路线类别但没有 waypoints，尝试从 description 中解析（降级方案）
                if item.get("category") == "路线" and not item.get("waypoints"):
                    item["waypoints"] = self._parse_waypoints_from_desc(
                        item.get("description", "")
                    )

                # 确保 waypoints 中的每个节点都有正确的字段
                if item.get("waypoints"):
                    for wp in item["waypoints"]:
                        wp.setdefault("name", "")
                        wp.setdefault("order", 0)
                        wp.setdefault("description", "")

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

    def _parse_waypoints_from_desc(self, desc: str) -> list:
        """
        降级方案：从描述文本中简单解析顺序
        处理类似 "南门→九龙灌浴→佛手广场" 或 "南门 -> 九龙灌浴" 的格式
        """
        if not desc:
            return []

        waypoints = []

        # 匹配箭头分隔的序列
        parts = re.split(r'[→>]\s*', desc)
        if len(parts) > 1:
            for idx, part in enumerate(parts):
                # 去除前缀如"1."、"南门入园"中的"入园"
                name = re.sub(r'^[\d\.\s]+', '', part.strip())

                # 提取括号内的描述
                desc_match = re.search(r'([^（(]+)(?:[（(]([^）)]+)[）)])?', name)
                if desc_match:
                    clean_name = desc_match.group(1).strip()
                    extra_desc = desc_match.group(2).strip() if desc_match.group(2) else ""
                else:
                    clean_name = name
                    extra_desc = ""

                # 清理名称中的后缀词
                clean_name = re.sub(r'(入园|出口|入口)$', '', clean_name).strip()

                if clean_name:
                    waypoints.append({
                        "name": clean_name,
                        "order": idx + 1,
                        "description": extra_desc
                    })

        return waypoints