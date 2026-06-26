import concurrent.futures
from typing import Optional

from rag.core.query_router import QueryRouter
from rag.db.repository import ScenicRepository
from rag.core.emotion_detector import EmotionDetector
from rag.core.conversation import ConversationManager
from rag.config import config


FALLBACK_PHRASES = [
    "不太清楚", "不确定", "建议咨询", "服务中心"
]


class RAGPipeline:

    def __init__(self, retriever, llm, prompt_builder,
                 emotion_detector: Optional[EmotionDetector] = None,
                 conversation_manager: Optional[ConversationManager] = None):

        self.retriever = retriever
        self.llm = llm
        self.prompt_builder = prompt_builder
        self.emotion_detector = emotion_detector or EmotionDetector()
        self.conversation_manager = conversation_manager or ConversationManager(max_turns=10)

    def _query_database(self, query, area_id):
        route = QueryRouter.route(query)
        if route != "db":
            return None

        if "门票" in query or "票价" in query:
            return ScenicRepository.get_ticket_info(area_id)

        if "路线" in query:
            return ScenicRepository.get_route_info(area_id)

        return None

    def _prepare(self, query, session_id, top_k, db_context, visitor_name):

        print(f"🟡 [_prepare] 开始, top_k={top_k!r}")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            f1 = executor.submit(self.emotion_detector.detect, query)
            f2 = executor.submit(self.retriever.retrieve, query, top_k)

            try:
                emotion_result = f1.result()
                print(f"🟡 [_prepare] emotion_result={emotion_result!r}")
            except Exception as e:
                print(f"🔴 [_prepare] emotion_detector.detect 异常: {e!r}")
                import traceback; traceback.print_exc()
                raise

            try:
                contexts = f2.result()
                print(f"🟡 [_prepare] contexts数量={len(contexts) if contexts else 0}")
            except Exception as e:
                print(f"🔴 [_prepare] retriever.retrieve 异常: {e!r}")
                import traceback; traceback.print_exc()
                raise

        emotion = emotion_result["emotion"]

        history_text = self.conversation_manager.format_for_prompt(session_id)
        emotion_trend = self.conversation_manager.get_emotion_trend(session_id)

        try:
            prompt = self.prompt_builder.build(
                query=query,
                contexts=contexts,
                emotion=emotion,
                history_text=history_text,
                db_context=db_context,
                visitor_name=visitor_name,
                emotion_trend=emotion_trend,
            )
            print(f"🟡 [_prepare] prompt构建完成, 长度={len(prompt) if prompt else 0}")
        except Exception as e:
            print(f"🔴 [_prepare] prompt_builder.build 异常: {e!r}")
            import traceback; traceback.print_exc()
            raise

        return prompt, emotion, contexts

    def ask_stream(self, query, area_id, session_id="default",
                   top_k=None, visitor_name=None):

        print(f"🟢 [ask_stream] ===== 开始 ===== query={query!r}, area_id={area_id!r}, session_id={session_id!r}")

        if top_k is None:
            top_k = config.TOP_K_FINAL

        db_context = self._query_database(query, area_id)
        print(f"🟡 [ask_stream] db_context={db_context!r}")

        prompt, emotion, contexts = self._prepare(
            query, session_id, top_k, db_context, visitor_name
        )

        # ===== 1. 先发 meta =====
        print(f"🟢 [ask_stream] 准备yield meta, emotion={emotion!r}")
        yield {
            "type": "meta",
            "emotion": emotion,
            "session_id": session_id
        }
        print("🟢 [ask_stream] meta已yield")

        full_text = ""

        # ===== 2. 真正流式 LLM =====
        print(f"🟢 [ask_stream] 即将调用 self.llm.chat_stream(...), llm类型={type(self.llm)!r}")
        print(f"🟢 [ask_stream] prompt前150字={prompt[:150]!r}")

        try:
            chunk_count = 0
            for chunk in self.llm.chat_stream(prompt):
                chunk_count += 1

                if not chunk:
                    print(f"🔴 [ask_stream] 第{chunk_count}个chunk为空被跳过")
                    continue

                full_text += chunk

                yield {
                    "type": "token",
                    "content": chunk
                }

            print(f"🟢 [ask_stream] chat_stream循环结束, 共{chunk_count}个chunk, full_text长度={len(full_text)}")
            if chunk_count == 0:
                print("🔴 [ask_stream] 严重: self.llm.chat_stream(prompt) 一个chunk都没产出!")

        except Exception as e:
            print(f"🔴 [ask_stream] self.llm.chat_stream 抛出异常: {e!r}")
            import traceback; traceback.print_exc()
            raise

        # ===== 3. 写入记忆 =====
        self.conversation_manager.add_user(session_id, query, emotion=emotion)
        self.conversation_manager.add_assistant(session_id, full_text)
        print("🟢 [ask_stream] 对话记忆已写入")

        hit = bool(contexts or db_context)
        print(f"🟢 [ask_stream] hit={hit!r}")

        # ===== 4. done =====
        yield {
            "type": "done",
            "hit": hit
        }
        print("🟢 [ask_stream] ===== done已yield, 函数正常结束 =====")