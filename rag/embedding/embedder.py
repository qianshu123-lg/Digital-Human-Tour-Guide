from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        self.model = SentenceTransformer(model_name)

    def get_dimension(self):
        """返回向量维度"""
        return self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        vec = self.model.encode(text)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        return vec.astype("float32")

    def embed_batch(self, texts: list) -> list:
        vecs = self.model.encode(texts)
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
        return vecs.astype("float32")