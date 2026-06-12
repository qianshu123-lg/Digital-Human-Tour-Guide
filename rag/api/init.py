# rag/api/__init__.py
from rag.api.chat import router as chat_router
from rag.api.extract import router as extract_router  # ← 添加这一行

__all__ = ["chat_router", "extract_router"]  # ← 添加 extract_router