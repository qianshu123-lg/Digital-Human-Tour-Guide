# rag/api/chat.py
"""
游客问答 API（后端调用版）
- 供 SpringBoot 后端调用
- 一次性返回完整回答
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import time
import uuid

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


def _get_pipeline(scenic_id: str) -> RAGPipeline:
    """动态构建 pipeline（按景区加载知识库）"""
    if not _scenic_store.is_available(scenic_id):
        raise HTTPException(404, f"景区 [{scenic_id}] 知识库不存在")

    vectorstore = _scenic_store.get(scenic_id)
    retriever = Retriever(vectorstore, _embedder)

    return RAGPipeline(
        retriever=retriever,
        llm=_llm,
        prompt_builder=_prompt_builder
    )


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
    sources: List[str]  # 引用的知识片段（调试用）
    elapsed_ms: int  # 耗时（毫秒）


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    """
    问答接口（供 SpringBoot 后端调用）

    - 一次性返回完整回答
    - 自动处理对话历史
    - 返回情绪识别结果和引用来源
    """
    start_time = time.time()

    # 自动生成 session_id
    session_id = req.session_id or str(uuid.uuid4())

    try:
        pipeline = _get_pipeline(req.area_id)

        # 阻塞式调用，获取完整回答和来源
        answer, sources = pipeline.ask(
            query=req.question,
            area_id=req.area_id,
            session_id=session_id,
            visitor_name=req.visitor_name
        )

        # 获取情绪信息（从 pipeline 内部获取）
        session_info = pipeline.get_session_info(session_id)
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
                sources=sources,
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