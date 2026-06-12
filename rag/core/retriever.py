from rag.vectorstore.faiss_store import FaissStore
from rag.embedding.embedder import Embedder
from typing import List


class Retriever:
    def __init__(self, vectorstore, embedder):
        self.vectorstore = vectorstore
        self.embedder = embedder
        self._loaded = True  # 默认已加载

    def _ensure_loaded(self):
        # lazy hook（以后可以扩展多库）
        if hasattr(self.vectorstore, "lazy_loaded"):
            if not self.vectorstore.lazy_loaded:
                self.vectorstore.load_if_needed()

    def retrieve(self, query: str, top_k: int = 5):

        query_vec = self.embedder.embed(query)
        results = self.vectorstore.search(query_vec, top_k)

        return [r["text"] for r in results]

    def add_document(self, text: str):
        """
        单条知识写入
        """
        vec = self.embedder.embed(text)
        self.vectorstore.add(vec, text)