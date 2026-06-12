# main_api.py
"""
FastAPI 主入口
启动命令: uvicorn main_api:app --reload --port 8001
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from rag.api.routes import register_routes
from rag.core.scenic_store import ScenicStore
from rag.embedding.embedder import get_embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务启动时预加载"""
    print("🚀 预加载中...")

    # 预热 embedder（首次加载模型较慢）
    get_embedder()
    print("  ✅ Embedder 已加载")

    # 预热高频景区
    scenic_store = ScenicStore()
    for sid in ["lingshan"]:
        if scenic_store.is_available(sid):
            scenic_store.get(sid)
            print(f"  ✅ 预加载景区：{sid}")

    print("✅ 服务就绪")
    yield


app = FastAPI(
    title="灵山胜境 AI 导游 API",
    description="多景区 RAG 智能问答系统",
    version="2.0.0",
    lifespan=lifespan
)

# CORS 配置（对接 SpringBoot）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册所有路由
register_routes(app)


@app.get("/")
async def root():
    return {
        "service": "灵山胜境 AI 导游",
        "version": "2.0.0",
        "endpoints": {
            "admin": "/api/admin/*",
            "chat": "/api/chat/*"
        }
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)