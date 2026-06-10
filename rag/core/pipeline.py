import asyncio
from typing import Optional

from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.core.emotion_detector import EmotionDetector
from rag.core.conversation import ConversationManager
from rag.config import config


class RAGPipeline:
    """
    完整 RAG 问答管道（并发优化版）。

    执行顺序：
    1. 情感识别 + 向量检索  ← 并发同时跑，不互相等待
    2. 读取对话历史
    3. 构建 Prompt
    4. LLM 生成回答
    5. 写入对话历史
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        prompt_builder: PromptBuilder,
        emotion_detector: Optional[EmotionDetector] = None,
        conversation_manager: Optional[ConversationManager] = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.emotion_detector = emotion_detector or EmotionDetector()
        self.conversation_manager = conversation_manager or ConversationManager(max_turns=10)

    def ask(
        self,
        query: str,
        session_id: str = "default",
        top_k: Optional[int] = None,
        db_context: Optional[str] = None,
        visitor_name: Optional[str] = None,
    ) -> str:
        """
        同步入口，内部自动处理异步并发。
        外部调用方式与原来完全一致，无需改动 main.py。
        """
        return asyncio.run(self._ask_async(
            query=query,
            session_id=session_id,
            top_k=top_k,
            db_context=db_context,
            visitor_name=visitor_name,
        ))

    async def _ask_async(
        self,
        query: str,
        session_id: str,
        top_k: Optional[int],
        db_context: Optional[str],
        visitor_name: Optional[str],
    ) -> str:
        if top_k is None:
            top_k = config.TOP_K_FINAL

        # ── Step 1：情感识别 + 向量检索 并发执行 ────────────
        # 两个任务同时跑，总耗时 = max(情感识别, 向量检索)
        # 而不是 情感识别 + 向量检索 相加
        emotion_task = asyncio.create_task(
            self.emotion_detector.detect_async(query)
        )
        retrieve_task = asyncio.create_task(
            asyncio.to_thread(self.retriever.retrieve, query, top_k)
        )

        emotion_result, contexts = await asyncio.gather(
            emotion_task, retrieve_task
        )

        emotion = emotion_result["emotion"]
        if not contexts:
            contexts = []

        # ── Step 2：读取对话历史（本地操作，极快）───────────
        history_text = self.conversation_manager.format_for_prompt(session_id)
        emotion_trend = self.conversation_manager.get_emotion_trend(session_id)

        # ── Step 3：构建 Prompt ──────────────────────────────
        prompt = self.prompt_builder.build(
            query=query,
            contexts=contexts,
            emotion=emotion,
            history_text=history_text,
            db_context=db_context,
            visitor_name=visitor_name,
            emotion_trend=emotion_trend,
        )

        # ── Step 4：LLM 生成回答 ─────────────────────────────
        answer = await asyncio.to_thread(self.llm.chat, prompt)

        # ── Step 5：写入对话历史 ─────────────────────────────
        self.conversation_manager.add_user(session_id, query, emotion=emotion)
        self.conversation_manager.add_assistant(session_id, answer)

        return answer

    def clear_session(self, session_id: str):
        self.conversation_manager.clear(session_id)

    def get_session_info(self, session_id: str) -> dict:
        return {
            "session_id": session_id,
            "turn_count": self.conversation_manager.turn_count(session_id),
            "emotion_trend": self.conversation_manager.get_emotion_trend(session_id),
            "history": self.conversation_manager.get_history(session_id),
        }