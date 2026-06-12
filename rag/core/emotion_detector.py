import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.config import config
from openai import OpenAI, AsyncOpenAI


# =========================
# 情绪语气映射
# =========================

TONE_GUIDE = {
    "excited": "游客很兴奋，用热情活泼的语气共鸣，语调轻快",

    "curious": "游客很好奇，用生动有趣的方式介绍，可以加有意思的细节",

    "anxious": "游客有些担心，用平静温和的语气给出明确信息，让他安心",

    "confused": "游客有些困惑，耐心用简单语言解释，可以分步骤说",

    "dissatisfied": "游客不太满意，先认可他的感受，再给出实际帮助，不要过度道歉",

    "fatigued": "游客可能有些疲惫，优先推荐轻松路线、观光车和就近景点",

    "neutral": "用自然亲切的朋友语气回答，不要太正式",
}


# =========================
# 一级规则匹配
# =========================

RULES = {
    "fatigued": [
        "累",
        "好累",
        "走不动",
        "好热",
        "热死",
        "太热",
        "脚酸",
        "脚疼",
        "腿酸",
        "腿疼",
        "不想走",
        "太远",
        "休息",
        "坐车",
    ],

    "dissatisfied": [
        "贵",
        "太贵",
        "好贵",
        "坑",
        "坑人",
        "排队",
        "人太多",
        "失望",
        "不值",
        "差评",
        "不好玩",
        "浪费",
        "无聊",
    ],

    "anxious": [
        "怎么办",
        "来不及",
        "赶不上",
        "迷路",
        "找不到",
        "走散",
        "丢了",
        "着急",
        "晚了",
        "来得及吗",
    ],

    "confused": [
        "看不懂",
        "不明白",
        "什么意思",
        "怎么走",
        "怎么看",
        "搞不懂",
    ],

    "curious": [
        "为什么",
        "介绍一下",
        "是什么",
        "历史",
        "由来",
        "典故",
        "讲讲",
        "有什么",
        "值得",
    ],
}


# =========================
# DeepSeek 分类 Prompt
# =========================

_CLASSIFY_PROMPT = """
你是景区服务情感分析助手。

判断游客这句话的主要情绪。

情绪只能从以下选项选一个：

- excited（兴奋/开心）
- curious（好奇/感兴趣）
- anxious（担心/焦虑）
- confused（困惑/不明白）
- dissatisfied（不满/抱怨）
- fatigued（疲劳/走累了）
- neutral（平静/普通）

只返回JSON，不要任何解释，不要markdown：

{
  "emotion":"选项之一",
  "reason":"一句话原因"
}

游客的话：
{text}
"""


class EmotionDetector:

    def __init__(self):

        self.client = OpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )

        self.async_client = AsyncOpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )

        self.model = config.DEEPSEEK_MODEL

    # ==================================
    # 一级规则匹配
    # ==================================

    def _rule_detect(self, text: str):

        text = text.lower().strip()

        for emotion, keywords in RULES.items():

            for keyword in keywords:

                if keyword in text:

                    return {
                        "emotion": emotion,
                        "reason": f"规则命中关键词: {keyword}",
                        "tone_guide": TONE_GUIDE[emotion],
                        "source": "rule",
                    }

        return None

    # ==================================
    # 同步接口
    # ==================================

    def detect(self, text: str) -> dict:

        # 一级规则
        result = self._rule_detect(text)

        if result:
            return result

        # 二级 DeepSeek
        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": _CLASSIFY_PROMPT.format(text=text)
                    }
                ],
                temperature=0.0,
                max_tokens=100,
            )

            return self._parse(
                response.choices[0].message.content
            )

        except Exception as e:

            return self._fallback(str(e))

    # ==================================
    # 异步接口
    # ==================================

    async def detect_async(self, text: str) -> dict:

        # 一级规则
        result = self._rule_detect(text)

        if result:
            return result

        # 二级 DeepSeek
        try:

            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": _CLASSIFY_PROMPT.format(text=text)
                    }
                ],
                temperature=0.0,
                max_tokens=100,
            )

            return self._parse(
                response.choices[0].message.content
            )

        except Exception as e:

            return self._fallback(str(e))

    # ==================================
    # 解析 DeepSeek 返回
    # ==================================

    def _parse(self, raw: str) -> dict:

        try:

            raw = (
                raw.replace("```json", "")
                   .replace("```", "")
                   .strip()
            )

            result = json.loads(raw)

            emotion = result.get(
                "emotion",
                "neutral"
            )

            if emotion not in TONE_GUIDE:
                emotion = "neutral"

            return {
                "emotion": emotion,
                "reason": result.get("reason", ""),
                "tone_guide": TONE_GUIDE[emotion],
                "source": "deepseek",
            }

        except Exception:

            return self._fallback("JSON解析失败")

    # ==================================
    # 兜底
    # ==================================

    @staticmethod
    def _fallback(reason=""):

        return {
            "emotion": "neutral",
            "reason": f"情感识别失败: {reason}",
            "tone_guide": TONE_GUIDE["neutral"],
            "source": "fallback",
        }


# =========================
# 独立测试
# =========================

if __name__ == "__main__":

    detector = EmotionDetector()

    test_cases = [
        "灵山大佛太壮观了！！",
        "九龙灌浴是什么意思？",
        "我孩子走散了怎么办！",
        "这地图看不懂",
        "排队这么久就这几分钟？",
        "门票多少钱？",
        "好贵啊",
        "我好累啊",
        "我不想走了",
        "梵宫为什么这么有名",
    ]

    print("\n=== 情感识别测试 ===\n")

    for text in test_cases:

        result = detector.detect(text)

        print(f"输入: {text}")
        print(f"情绪: {result['emotion']}")
        print(f"来源: {result['source']}")
        print(f"原因: {result['reason']}")
        print("-" * 50)