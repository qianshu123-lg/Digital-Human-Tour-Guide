from rag.embedding.embedder import Embedder
from rag.vectorstore.faiss_store import FaissStore
from rag.ingestion.splitter import TextSplitter


class KnowledgeBuilder:
    def __init__(self, vectorstore: FaissStore, embedder: Embedder):
        self.vectorstore = vectorstore
        self.embedder = embedder
        self.splitter = TextSplitter()

    def build(self, texts: list[str]):
        all_chunks = []

        for text in texts:
            chunks = self.splitter.split(text)
            all_chunks.extend(chunks)

        # ⭐ 写入向量库（关键）
        vectors = [self.embedder.embed(t) for t in all_chunks]

        self.vectorstore.add_batch(vectors, all_chunks)