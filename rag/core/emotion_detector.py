import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rag.config import config
from openai import OpenAI, AsyncOpenAI

TONE_GUIDE = {
    "excited":      "游客很兴奋，用热情活泼的语气共鸣，语调轻快",
    "curious":      "游客很好奇，用生动有趣的方式介绍，可以加有意思的细节",
    "anxious":      "游客有些担心，用平静温和的语气给出明确信息，让他安心",
    "confused":     "游客有些困惑，耐心用简单语言解释，可以分步骤说",
    "dissatisfied": "游客不太满意，先认可他的感受，再给出实际帮助，不要过度道歉",
    "neutral":      "用自然亲切的朋友语气回答，不要太正式",
}

VALID_EMOTIONS = set(TONE_GUIDE.keys())

# Qwen 本地推理用的 Prompt
_LOCAL_PROMPT = """判断下面这句游客的话属于哪种情绪。

只能从以下选项中选一个，直接输出这一个词，不要输出任何其他内容：
excited / curious / anxious / confused / dissatisfied / neutral

含义说明：
- excited：兴奋、开心、赞叹
- curious：好奇、想了解、询问详情
- anxious：担心、焦虑、着急
- confused：困惑、看不懂、不明白
- dissatisfied：不满、抱怨、失望
- neutral：普通提问、平静陈述

游客的话：{text}
情绪："""

# DeepSeek 降级用的 Prompt
_DEEPSEEK_PROMPT = """你是景区服务情感分析助手。判断游客这句话的主要情绪。

情绪只能从以下选项选一个：
- excited（兴奋/开心）
- curious（好奇/感兴趣）
- anxious（担心/焦虑）
- confused（困惑/不明白）
- dissatisfied（不满/抱怨）
- neutral（平静/普通）

只返回JSON，不要其他内容，不要markdown代码块：
{{"emotion": "选项之一", "reason": "一句话说明"}}

游客的话：{text}"""


class EmotionDetector:
    """
    情感识别器（Qwen 本地 + DeepSeek 降级）

    优先级：
    1. Qwen2.5-0.5B 本地推理（0.5~1秒，六分类，离线）
    2. DeepSeek API（网络请求，降级备用）
    3. neutral 兜底（两者都失败时）
    """

    def __init__(self):
        self._tokenizer = None
        self._model = None
        self._load_local_model()

        self.client = OpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )
        self.async_client = AsyncOpenAI(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.DEEPSEEK_BASE_URL,
        )
        self.model = config.DEEPSEEK_MODEL

    def _load_local_model(self):
        """启动时加载 Qwen2.5-0.5B，只执行一次"""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            model_name = "Qwen/Qwen2.5-0.5B-Instruct"
            print(f"⏳ 加载本地情感模型 {model_name}...")

            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,   # CPU 用 float32
                device_map="cpu",
                trust_remote_code=True,
            )
            self._model.eval()
            print("✅ 本地情感模型加载完成（Qwen2.5-0.5B）")

        except Exception as e:
            print(f"⚠️  本地模型加载失败，将使用 DeepSeek 降级: {e}")
            self._tokenizer = None
            self._model = None

    # ─────────────────────────────────────────
    # 同步入口
    # ─────────────────────────────────────────

    def detect(self, text: str) -> dict:
        if self._model is not None:
            result = self._detect_local(text)
            if result:
                return result
        return self._detect_deepseek_sync(text)

    # ─────────────────────────────────────────
    # 异步入口（pipeline 并发调用）
    # ─────────────────────────────────────────

    async def detect_async(self, text: str) -> dict:
        # 本地模型推理虽然是同步的，但速度够快，不会阻塞太久
        if self._model is not None:
            result = self._detect_local(text)
            if result:
                return result
        return await self._detect_deepseek_async(text)

    # ─────────────────────────────────────────
    # Qwen 本地推理
    # ─────────────────────────────────────────

    def _detect_local(self, text: str) -> dict | None:
        try:
            import torch

            prompt = _LOCAL_PROMPT.format(text=text)

            messages = [
                {"role": "system", "content": "你是情感分析助手，只输出一个情绪词。"},
                {"role": "user", "content": prompt},
            ]

            # 用 apply_chat_template 格式化输入
            input_ids = self._tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )

            with torch.no_grad():
                output_ids = self._model.generate(
                    input_ids,
                    max_new_tokens=10,   # 只需输出一个词，限制生成长度
                    do_sample=False,     # 贪心解码，速度更快
                    temperature=None,
                    top_p=None,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            # 只取新生成的部分
            new_tokens = output_ids[0][input_ids.shape[-1]:]
            raw = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip().lower()

            # 提取第一个有效情绪词
            emotion = None
            for word in raw.split():
                if word in VALID_EMOTIONS:
                    emotion = word
                    break

            if emotion is None:
                # 模型没输出合法标签，触发降级
                return None

            return {
                "emotion": emotion,
                "reason": f"本地Qwen推理: {raw}",
                "tone_guide": TONE_GUIDE[emotion],
                "source": "local_qwen",
            }

        except Exception as e:
            print(f"⚠️  本地推理失败: {e}")
            return None

    # ─────────────────────────────────────────
    # DeepSeek 降级（同步）
    # ─────────────────────────────────────────

    def _detect_deepseek_sync(self, text: str) -> dict:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": _DEEPSEEK_PROMPT.format(text=text)}],
                temperature=0.0,
                max_tokens=100,
            )
            return self._parse_deepseek(response.choices[0].message.content)
        except Exception as e:
            return self._fallback(str(e))

    # ─────────────────────────────────────────
    # DeepSeek 降级（异步）
    # ─────────────────────────────────────────

    async def _detect_deepseek_async(self, text: str) -> dict:
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": _DEEPSEEK_PROMPT.format(text=text)}],
                temperature=0.0,
                max_tokens=100,
            )
            return self._parse_deepseek(response.choices[0].message.content)
        except Exception as e:
            return self._fallback(str(e))

    # ─────────────────────────────────────────
    # 工具方法
    # ─────────────────────────────────────────

    def _parse_deepseek(self, raw: str) -> dict:
        try:
            raw = raw.replace("```json", "").replace("```", "").strip()
            result = json.loads(raw)
            emotion = result.get("emotion", "neutral")
            if emotion not in VALID_EMOTIONS:
                emotion = "neutral"
            return {
                "emotion": emotion,
                "reason": result.get("reason", ""),
                "tone_guide": TONE_GUIDE[emotion],
                "source": "deepseek",
            }
        except json.JSONDecodeError:
            return self._fallback("JSON解析失败")

    @staticmethod
    def _fallback(reason: str = "") -> dict:
        return {
            "emotion": "neutral",
            "reason": f"情感识别失败，已降级: {reason}",
            "tone_guide": TONE_GUIDE["neutral"],
            "source": "fallback",
        }


# ── 独立测试 ──────────────────────────────────────────────────
if __name__ == "__main__":
    detector = EmotionDetector()

    test_cases = [
        "灵山大佛太壮观了！！",
        "九龙灌浴是什么意思？",
        "我孩子走散了怎么办！",
        "这地图看不懂",
        "排队这么久就这几分钟？",
        "门票多少钱？",
        "好热啊，好累",
    ]
    print("\n=== 情感识别测试 ===")
    for text in test_cases:
        result = detector.detect(text)
        print(f"输入: {text}")
        print(f"  情绪: {result['emotion']}  来源: {result['source']}  {result['reason']}\n")