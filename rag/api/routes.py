# rag/api/routes.py
"""
统一路由注册入口
"""
from fastapi import FastAPI
from rag.api.chat import router as chat_router
from rag.api.extract import router as extract_router

def register_routes(app: FastAPI):
    """注册所有 API 路由"""
    app.include_router(chat_router)
    app.include_router(extract_router)