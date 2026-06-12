from sentence_transformers import SentenceTransformer
import numpy as np

_MODEL = None
_EMBEDDER = None  # Embedder 单例


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(
            "BAAI/bge-small-zh-v1.5",
            local_files_only=True
        )
    return _MODEL


def get_embedder() -> "Embedder":
    """获取 Embedder 单例，全局只初始化一次"""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = Embedder()
    return _EMBEDDER


class Embedder:
    def __init__(self):
        self.model = get_model()

    def get_dimension(self):
        return self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        vec = self.model.encode(text)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        return vec.astype("float32")

    def embed_batch(self, texts: list):
        vecs = self.model.encode(texts)
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8)
        return vecs.astype("float32")