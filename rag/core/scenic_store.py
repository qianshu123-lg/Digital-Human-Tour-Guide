import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.vectorstore.faiss_store import FaissStore
from rag.embedding.embedder import Embedder


# 景区 ID → 中文名映射
SCENIC_META = {
    "lingshan":   "灵山胜境",
    "nianhuawan": "拈花湾禅意小镇",
}


class ScenicStore:
    """
    多景区知识库管理器。

    职责：
    - 按 scenic_id 懒加载对应的 FAISS 索引（第一次用到才从磁盘读）
    - 已加载的索引缓存在内存，避免重复 IO
    - 支持热重载（管理员上传新文档后刷新索引，不需要重启服务）
    - 提供景区列表查询
    """

    BASE_PATH = "data/faiss"

    def __init__(self, embedder: Embedder = None):
        self.embedder = embedder or Embedder()
        # scenic_id -> FaissStore 实例
        self._stores: dict[str, FaissStore] = {}

    # ─────────────────────────────────────────
    # 核心：获取指定景区的 FaissStore
    # ─────────────────────────────────────────

    def get(self, scenic_id: str) -> FaissStore:
        """
        获取指定景区的向量库。
        第一次调用时从磁盘加载，之后直接返回缓存。

        scenic_id 示例："lingshan" / "nianhuawan"
        """
        if scenic_id not in self._stores:
            self._load(scenic_id)
        return self._stores[scenic_id]

    def get_name(self, scenic_id: str) -> str:
        """返回景区中文名，用于 Prompt 里的景区称呼"""
        return SCENIC_META.get(scenic_id, scenic_id)

    # ─────────────────────────────────────────
    # 热重载：管理员更新知识库后调用
    # ─────────────────────────────────────────

    def reload(self, scenic_id: str):
        """
        热重载指定景区的索引。
        管理员通过后台上传新文档、重建索引后，调用此方法刷新内存缓存。
        不需要重启 Python 服务。
        """
        # 先移除旧缓存
        self._stores.pop(scenic_id, None)
        # 重新从磁盘加载
        self._load(scenic_id)
        print(f"🔄 已热重载景区知识库：{scenic_id}")

    def reload_all(self):
        """重载所有已存在的景区索引"""
        for scenic_id in self.list_available():
            self.reload(scenic_id)

    # ─────────────────────────────────────────
    # 查询
    # ─────────────────────────────────────────

    def list_available(self) -> list[str]:
        """
        返回磁盘上已存在的景区 ID 列表。
        扫描 data/faiss/ 目录，找到有对应索引文件的景区。
        """
        available = []
        if not os.path.exists(self.BASE_PATH):
            return available

        for scenic_id in os.listdir(self.BASE_PATH):
            index_path = os.path.join(self.BASE_PATH, scenic_id)
            # 判断是否是有效的 FAISS 索引目录
            if os.path.isdir(index_path):
                if os.path.exists(f"{index_path}.index"):
                    available.append(scenic_id)
            # 兼容非目录形式（直接以文件名存储）
            elif scenic_id.endswith(".index"):
                available.append(scenic_id.replace(".index", ""))

        return available

    def is_available(self, scenic_id: str) -> bool:
        """判断某个景区的知识库是否已构建"""
        index_file = f"{self.BASE_PATH}/{scenic_id}.index"
        return os.path.exists(index_file)

    # ─────────────────────────────────────────
    # 内部
    # ─────────────────────────────────────────

    def _load(self, scenic_id: str):
        """从磁盘加载景区索引到内存"""
        path = f"{self.BASE_PATH}/{scenic_id}"
        index_file = f"{path}.index"

        if not os.path.exists(index_file):
            raise FileNotFoundError(
                f"景区 [{scenic_id}] 的知识库不存在，请先运行 --init 构建索引。\n"
                f"期望路径：{index_file}"
            )

        store = FaissStore()
        store.load(path)
        self._stores[scenic_id] = store
        print(f"✅ 已加载景区知识库：{scenic_id}（{self.get_name(scenic_id)}）")


# ── 独立测试 ──────────────────────────────────────────────────
if __name__ == "__main__":
    manager = ScenicStore()

    print("磁盘上已有的景区知识库：", manager.list_available())

    print("灵山胜境是否已构建：", manager.is_available("lingshan"))
    print("拈花湾是否已构建：",   manager.is_available("nianhuawan"))