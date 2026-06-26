# rag/api/chat.py
"""
游客问答 API（后端调用版）
- 供 SpringBoot 后端调用
- 一次性返回完整回答
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from fastapi.responses import StreamingResponse
import json
import time
import uuid
import traceback

from rag.core.pipeline import RAGPipeline
from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.core.scenic_store import ScenicStore
from rag.embedding.embedder import get_embedder

router = APIRouter(prefix="/api/chat", tags=["游客问答"])

# 全局组件（单例）
_embedder = get_embedder()
_scenic_store = ScenicStore()
_llm = LLM()
_prompt_builder = PromptBuilder()
_pipelines: dict = {}

def _get_pipeline(scenic_id: str) -> RAGPipeline:
    if scenic_id in _pipelines:
        return _pipelines[scenic_id]  # ← 第二次起直接返回

    if not _scenic_store.is_available(scenic_id):
        raise HTTPException(404, f"景区 [{scenic_id}] 知识库不存在")

    vectorstore = _scenic_store.get(scenic_id)
    retriever = Retriever(vectorstore, _embedder)
    pipeline = RAGPipeline(
        retriever=retriever,
        llm=_llm,
        prompt_builder=_prompt_builder
    )
    _pipelines[scenic_id] = pipeline
    return pipeline


class AskRequest(BaseModel):
    """SpringBoot 后端传来的请求"""
    question: str  # 游客问题
    area_id: str  # 景区ID
    session_id: Optional[str] = None  # 会话ID（不传则自动生成）
    visitor_name: Optional[str] = None  # 游客称呼


class AskResponse(BaseModel):
    """返回给 SpringBoot 的响应"""
    code: int  # 状态码：0成功，非0失败
    message: str  # 提示信息
    data: Optional["AskResponseData"] = None


class AskResponseData(BaseModel):
    answer: str  # 完整回答
    session_id: str  # 会话ID（用于保持对话）
    emotion: str  # 识别的情绪
    hit:bool  # 引用的知识片段（调试用）
    elapsed_ms: int  # 耗时（毫秒）


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    start_time = time.time()
    session_id = req.session_id or str(uuid.uuid4())

    try:
        t0 = time.time()
        pipeline = _get_pipeline(req.area_id)
        print(f"⏱️ pipeline构建: {time.time() - t0:.2f}s")

        t1 = time.time()
        answer, hit = pipeline.ask(
            query=req.question,
            area_id=req.area_id,
            session_id=session_id,
            visitor_name=req.visitor_name
        )
        print(f"⏱️ LLM回答: {time.time() - t1:.2f}s")

        t2 = time.time()
        session_info = pipeline.get_session_info(session_id)
        print(f"⏱️ session获取: {time.time() - t2:.2f}s")

        print(f"⏱️ 总耗时: {time.time() - start_time:.2f}s")

        # 下面不用动
        emotion = "neutral"
        ...
        emotion = "neutral"
        if session_info.get("history"):
            # 取最后一轮用户消息的情绪
            for turn in reversed(session_info["history"]):
                if turn["role"] == "user" and turn.get("emotion"):
                    emotion = turn["emotion"]
                    break


        elapsed_ms = int((time.time() - start_time) * 1000)

        return AskResponse(
            code=0,
            message="success",
            data=AskResponseData(
                answer=answer,
                session_id=session_id,
                emotion=emotion,
                hit=hit,
                elapsed_ms=elapsed_ms
            )
        )

    except HTTPException as e:
        return AskResponse(
            code=e.status_code,
            message=e.detail,
            data=None
        )
    except Exception as e:
        return AskResponse(
            code=500,
            message=str(e),
            data=None
        )


@router.post("/ask/stream")
async def ask_stream(req: AskRequest):

    print(f"🟣 [ask_stream路由] 收到请求: question={req.question!r}, area_id={req.area_id!r}, session_id={req.session_id!r}")

    session_id = req.session_id or str(uuid.uuid4())

    try:
        pipeline = _get_pipeline(req.area_id)
        print(f"🟣 [ask_stream路由] pipeline获取成功: {pipeline!r}")
    except HTTPException as e:
        print(f"🔴 [ask_stream路由] _get_pipeline 失败: {e.detail!r}")
        # 注意：这里原代码 return 了一个 AskResponse 对象，但函数声明的是 StreamingResponse 路由，
        # FastAPI 不会自动转换，極可能导致响应格式不对。先保留原逻辑，仅加日志，不改变行为。
        return AskResponse(code=e.status_code, message=e.detail, data=None)

    def generate():

        print("🟢 [generate] 生成器函数体开始执行（第一次被next()驱动）")

        start_time = time.time()
        emotion = "neutral"
        hit = False

        try:

            print("🟢 [generate] 即将调用 pipeline.ask_stream(...) 并开始遍历")

            event_count = 0

            # ===== meta + token =====
            for event in pipeline.ask_stream(
                query=req.question,
                area_id=req.area_id,
                session_id=session_id,
                visitor_name=req.visitor_name
            ):
                event_count += 1

                event_type = event.get("type")

                # -------- meta --------
                if event_type == "meta":

                    emotion = event.get("emotion", "neutral")

                    payload = json.dumps({
                        'type': 'meta',
                        'session_id': session_id,
                        'emotion': emotion
                    }, ensure_ascii=False)
                    print(f"🟢 [generate] 即将yield meta帧: {payload!r}")
                    yield f"data: {payload}\n\n"
                    print("🟢 [generate] meta帧已yield")

                # -------- token --------
                elif event_type == "token":

                    content = event.get('content', '')
                    payload = json.dumps({
                        'type': 'token',
                        'content': content
                    }, ensure_ascii=False)
                    yield f"data: {payload}\n\n"

                # -------- done --------
                elif event_type == "done":

                    elapsed_ms = int((time.time() - start_time) * 1000)
                    hit = event.get("hit", False)

                    payload = json.dumps({
                        'type': 'done',
                        'emotion': emotion,
                        'hit': hit,
                        'elapsed_ms': elapsed_ms
                    }, ensure_ascii=False)
                    print(f"🟢 [generate] 即将yield done帧: {payload!r}")
                    yield f"data: {payload}\n\n"
                    print("🟢 [generate] done帧已yield")

                else:
                    print(f"🔴 [generate] 未识别的event_type={event_type!r}, 完整event={event!r} —— 这个事件被静默忽略，什么都不会发给前端！")

            print(f"🟢 [generate] for循环正常结束（pipeline.ask_stream生成器耗尽），共处理{event_count}个事件")

            if event_count == 0:
                print("🔴 [generate] 严重: pipeline.ask_stream(...) 一个事件都没产出，for循环体一次都没进入！")

        except HTTPException as e:
            # _get_pipeline 抛出的 404 等业务异常，如果发生在循环内部不会到这里，
            # 但保留以防 pipeline 内部某处也抛了 HTTPException
            print(f"🔴 [generate] 捕获到HTTPException: status={e.status_code}, detail={e.detail!r}")
            payload = json.dumps({'type': 'error', 'message': e.detail}, ensure_ascii=False)
            yield f"data: {payload}\n\n"

        except Exception as e:
            print(f"🔴 [generate] 捕获到异常: {e!r}")
            print("🔴 [generate] 完整堆栈如下：")
            traceback.print_exc()

            payload = json.dumps({
                'type': 'error',
                'message': str(e)
            }, ensure_ascii=False)
            yield f"data: {payload}\n\n"

        print("🟢 [generate] 生成器函数体执行完毕，即将关闭流")

    print("🟣 [ask_stream路由] 即将返回 StreamingResponse(generate(), ...)")

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

@router.delete("/session/{session_id}")
async def clear_session(session_id: str, area_id: str):
    """清除对话历史"""
    pipeline = _get_pipeline(area_id)
    pipeline.clear_session(session_id)
    return {"code": 0, "message": "ok"}


@router.get("/session/{session_id}/history")
async def get_session_history(session_id: str, area_id: str):
    """获取对话历史（调试用）"""
    pipeline = _get_pipeline(area_id)
    info = pipeline.get_session_info(session_id)
    return {"code": 0, "data": info}