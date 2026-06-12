import concurrent.futures
from typing import Optional, Iterator

from rag.core.query_router import QueryRouter
from rag.db.repository import ScenicRepository
from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.core.emotion_detector import EmotionDetector
from rag.core.conversation import ConversationManager
from rag.config import config


class RAGPipeline:
    """
    完整 RAG 问答管道（并发 + 流式版）。

    执行顺序：
    1. 情感识别 + 向量检索  ← 并发同时跑
    2. 读取对话历史
    3. 构建 Prompt
    4. LLM 生成回答（支持流式/阻塞两种模式）
    5. 写入对话历史

    注意：retriever 由 admin_backend 按 scenic_id 动态注入，
    pipeline 本身不感知景区切换逻辑。
    """

    def __init__(
        self,
        retriever: Optional[Retriever],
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

    def _query_database(
            self,
            query,
            area_id
    ):

        route = QueryRouter.route(query)

        if route != "db":
            return None

        if "门票" in query or "票价" in query:
            return ScenicRepository.get_ticket_info(area_id)

        if "路线" in query:
            return ScenicRepository.get_route_info(area_id)

        return None

    def _prepare(self, query: str, session_id: str, top_k: int, db_context, visitor_name):
        """并发跑情感识别 + 向量检索，返回 (prompt, emotion)"""
        with concurrent.futures.ThreadPoolExecutor() as executor:
            emotion_future = executor.submit(self.emotion_detector.detect, query)
            retrieve_future = executor.submit(self.retriever.retrieve, query, top_k)
            emotion_result = emotion_future.result()
            contexts = retrieve_future.result()

        emotion = emotion_result["emotion"]
        history_text = self.conversation_manager.format_for_prompt(session_id)
        emotion_trend = self.conversation_manager.get_emotion_trend(session_id)

        prompt = self.prompt_builder.build(
            query=query,
            contexts=contexts,
            emotion=emotion,
            history_text=history_text,
            db_context=db_context,
            visitor_name=visitor_name,
            emotion_trend=emotion_trend,
        )
        return prompt, emotion

    def ask(
            self,
            query,
            area_id,
            session_id="default",
            top_k=None,
            visitor_name=None
    ) -> tuple[str, list[str]]:  # 返回 (回答, 来源列表)
        """阻塞式调用，返回 (完整回答字符串, 检索到的知识片段列表)"""
        if top_k is None:
            top_k = config.TOP_K_FINAL

        db_context = self._query_database(query, area_id)

        # 修改 _prepare 也返回 contexts
        prompt, emotion, contexts = self._prepare_with_contexts(
            query, session_id, top_k, db_context, visitor_name
        )

        answer = self.llm.chat(prompt)

        self.conversation_manager.add_user(session_id, query, emotion=emotion)
        self.conversation_manager.add_assistant(session_id, answer)

        return answer, contexts  # 返回来源

    def _prepare_with_contexts(self, query: str, session_id: str, top_k: int, db_context, visitor_name):
        """并发跑情感识别 + 向量检索，返回 (prompt, emotion, contexts)"""
        with concurrent.futures.ThreadPoolExecutor() as executor:
            emotion_future = executor.submit(self.emotion_detector.detect, query)
            retrieve_future = executor.submit(self.retriever.retrieve, query, top_k)
            emotion_result = emotion_future.result()
            contexts = retrieve_future.result()  # 这就是来源

        emotion = emotion_result["emotion"]
        history_text = self.conversation_manager.format_for_prompt(session_id)
        emotion_trend = self.conversation_manager.get_emotion_trend(session_id)

        prompt = self.prompt_builder.build(
            query=query,
            contexts=contexts,
            emotion=emotion,
            history_text=history_text,
            db_context=db_context,
            visitor_name=visitor_name,
            emotion_trend=emotion_trend,
        )
        return prompt, emotion, contexts

    def ask_stream(
            self,
            query,
            area_id,
            session_id="default",
            top_k=None,
            visitor_name=None
    ):
        """
        流式调用，逐 token yield 文字片段。
        首字节延迟约 200-400ms，用户几乎立刻看到回答开始输出。

        用法（终端）：
            for chunk in rag.ask_stream("九龙灌浴几点有？"):
                print(chunk, end="", flush=True)

        用法（FastAPI StreamingResponse）：
            return StreamingResponse(rag.ask_stream(query), media_type="text/plain")
        """
        if top_k is None:
            top_k = config.TOP_K_FINAL

        db_context = self._query_database(
            query,
            area_id
        )

        prompt, emotion = self._prepare(
            query,
            session_id,
            top_k,
            db_context,
            visitor_name
        )

        full_answer_parts = []
        for chunk in self.llm.chat_stream(prompt):
            full_answer_parts.append(chunk)
            yield chunk

        full_answer = "".join(full_answer_parts)
        self.conversation_manager.add_user(session_id, query, emotion=emotion)
        self.conversation_manager.add_assistant(session_id, full_answer)

    def clear_session(self, session_id: str):
        self.conversation_manager.clear(session_id)

    def get_session_info(self, session_id: str) -> dict:
        return {
            "session_id": session_id,
            "turn_count": self.conversation_manager.turn_count(session_id),
            "emotion_trend": self.conversation_manager.get_emotion_trend(session_id),
            "history": self.conversation_manager.get_history(session_id),
        }
