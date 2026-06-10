import numpy as np
import faiss
from typing import List, Dict, Any
import os


class FaissStore:
    def __init__(self, dimension: int = None):
        # 如果没有传入维度，自动获取
        if dimension is None:
            from rag.embedding.embedder import Embedder
            dimension = Embedder().get_dimension()
            print(f"📐 自动检测向量维度: {dimension}")

        self.dimension = dimension
        self.index = None
        self.docs = []
        self._init_index()

    def _init_index(self):
        """初始化FAISS索引"""
        self.index = faiss.IndexFlatIP(self.dimension)  # 内积索引，需要向量归一化

    # 其他方法保持不变（add, add_batch, search, save, load）

    def add(self, vector: np.ndarray, text: str, metadata: Dict = None):
        """添加向量和文档"""
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)

        self.index.add(vector)
        self.docs.append({
            "text": text,
            "metadata": metadata or {}
        })

    def add_batch(self, vectors: List[np.ndarray], texts: List[str], metadatas: List[Dict] = None):
        """批量添加"""
        vectors_array = np.vstack(vectors)
        self.index.add(vectors_array)

        for i, text in enumerate(texts):
            self.docs.append({
                "text": text,
                "metadata": metadatas[i] if metadatas else {}
            })

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Dict]:
        """搜索最相似的文档"""
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)

        if len(self.docs) == 0:
            return []

        # 限制top_k不超过文档数量
        top_k = min(top_k, len(self.docs))

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.docs):
                results.append({
                    "text": self.docs[idx]["text"],
                    "metadata": self.docs[idx]["metadata"],
                    "score": float(scores[0][i])
                })

        return results

    def save(self, path: str):
        """保存索引和文档"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self.index, f"{path}.index")
        import pickle
        with open(f"{path}.docs.pkl", 'wb') as f:
            pickle.dump(self.docs, f)

    def load(self, path: str):
        """加载索引和文档"""
        import pickle
        self.index = faiss.read_index(f"{path}.index")
        with open(f"{path}.docs.pkl", 'rb') as f:
            self.docs = pickle.load(f)