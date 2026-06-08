from sentence_transformers import SentenceTransformer
import numpy as np


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> np.ndarray:
        vec = self.model.encode(text)

        # ⭐关键：归一化（必须加，不然检索乱）
        vec = vec / (np.linalg.norm(vec) + 1e-8)

        return vec.astype("float32")

    def embed_batch(self, texts: list) -> list:
        vecs = self.model.encode(texts)
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
        return vecs.astype("float32")