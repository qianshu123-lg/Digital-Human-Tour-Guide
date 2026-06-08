from rag.vectorstore.faiss_store import FaissStore
from rag.embedding.embedder import Embedder
from typing import List


class Retriever:
    def __init__(self, vectorstore: FaissStore, embedder: Embedder):
        self.vectorstore = vectorstore
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5) -> List[str]:
        """
        只做一件事：
        query → 向量 → FAISS检索 → 返回文本
        """

        query_vec = self.embedder.embed(query)

        results = self.vectorstore.search(query_vec, top_k)

        return [r["text"] for r in results]

    def add_document(self, text: str):
        """
        单条知识写入
        """
        vec = self.embedder.embed(text)
        self.vectorstore.add(vec, text)