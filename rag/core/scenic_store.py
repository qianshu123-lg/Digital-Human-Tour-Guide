import os
import time
from collections import defaultdict
from threading import Lock

from rag.vectorstore.faiss_store import FaissStore
from rag.embedding.embedder import get_embedder

SCENIC_META = {
    "lingshan":   "灵山胜境",
    "nianhuawan": "拈花湾禅意小镇",
}

# 缓存配置
MAX_CACHED_SCENICS = 10        # 最多同时缓存几个景区
TTL_SECONDS = 3600             # 1小时无人访问则释放


class _CacheEntry:
    """单个景区的缓存条目"""
    def __init__(self, store: FaissStore):
        self.store = store
        self.access_count = 1           # LFU 计数
        self.last_access = time.time()  # TTL 计时


class ScenicStore:
    """
    多景区知识库管理器，LFU + TTL 缓存策略。

    - 同一景区所有用户共用一个 FaissStore 实例
    - 超过 MAX_CACHED_SCENICS 时淘汰访问频率最低的景区
    - 超过 TTL_SECONDS 未访问自动释放
    """

    BASE_PATH = "data/faiss"

    def __init__(self):
        self.embedder = get_embedder()
        self._cache: dict[str, _CacheEntry] = {}
        self._lock = Lock()  # 多线程并发安全

    # ─────────────────────────────────────────
    # 对外接口
    # ─────────────────────────────────────────

    def get(self, scenic_id: str) -> FaissStore:
        """
        获取指定景区的向量库。
        已缓存 → 直接返回并更新频率；未缓存 → 从磁盘加载。
        """
        with self._lock:
            self._evict_expired()          # 先清掉 TTL 过期的

            if scenic_id in self._cache:
                entry = self._cache[scenic_id]
                entry.access_count += 1
                entry.last_access = time.time()
                return entry.store

            # 缓存未命中，需要加载
            if len(self._cache) >= MAX_CACHED_SCENICS:
                self._evict_lfu()          # 容量满了，淘汰频率最低的

            store = self._load(scenic_id)
            self._cache[scenic_id] = _CacheEntry(store)
            return store

    def get_name(self, scenic_id: str) -> str:
        return SCENIC_META.get(scenic_id, scenic_id)

    def reload(self, scenic_id: str):
        """管理员更新知识库后调用，强制刷新指定景区缓存"""
        with self._lock:
            self._cache.pop(scenic_id, None)
        self.get(scenic_id)  # 重新加载进缓存
        print(f"🔄 已热重载景区知识库：{scenic_id}")

    def is_available(self, scenic_id: str) -> bool:
        return os.path.exists(f"{self.BASE_PATH}/{scenic_id}.index")

    def list_available(self) -> list[str]:
        if not os.path.exists(self.BASE_PATH):
            return []
        return [
            f.replace(".index", "")
            for f in os.listdir(self.BASE_PATH)
            if f.endswith(".index")
        ]

    def cache_status(self) -> list[dict]:
        """查看当前缓存状态，调试用"""
        with self._lock:
            return [
                {
                    "scenic_id": sid,
                    "access_count": e.access_count,
                    "idle_seconds": int(time.time() - e.last_access),
                    "name": self.get_name(sid),
                }
                for sid, e in self._cache.items()
            ]

    # ─────────────────────────────────────────
    # 内部：缓存淘汰
    # ─────────────────────────────────────────

    def _evict_expired(self):
        """TTL 淘汰：清掉超过 TTL_SECONDS 未访问的景区"""
        now = time.time()
        expired = [
            sid for sid, e in self._cache.items()
            if now - e.last_access > TTL_SECONDS
        ]
        for sid in expired:
            del self._cache[sid]
            print(f"♻️  TTL过期，释放景区缓存：{sid}")

    def _evict_lfu(self):
        """LFU 淘汰：踢掉访问频率最低的景区"""
        if not self._cache:
            return
        lfu_sid = min(self._cache, key=lambda sid: self._cache[sid].access_count)
        del self._cache[lfu_sid]
        print(f"♻️  LFU淘汰，释放景区缓存：{lfu_sid}")

    # ─────────────────────────────────────────
    # 内部：磁盘加载
    # ─────────────────────────────────────────

    def _load(self, scenic_id: str) -> FaissStore:
        path = f"{self.BASE_PATH}/{scenic_id}"
        if not os.path.exists(f"{path}.index"):
            raise FileNotFoundError(
                f"景区 [{scenic_id}] 的知识库不存在，请先构建索引。\n"
                f"期望路径：{path}.index"
            )
        store = FaissStore()
        store.load(path)
        print(f"✅ 已加载景区知识库：{scenic_id}（{self.get_name(scenic_id)}）")
        return store