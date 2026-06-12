# config.py — 全局配置，所有参数集中在这里修改

import os

# ── DeepSeek API ──────────────────────────────────────────────
DEEPSEEK_API_KEY = "sk-de5cb413c941473e9a001fcd745f16d5"   # ← 填入你的 Key
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# ── Embedding 模型（本地，无需 API）────────────────────────────
# 首次运行会自动从 HuggingFace 下载到本地缓存
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

# ── 数据库路径 ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "data", "scenic.db")          # SQLite
CHROMA_PATH = os.path.join(BASE_DIR, "data", "chroma_db")      # 向量库
WHOOSH_PATH = os.path.join(BASE_DIR, "data", "whoosh_index")   # 全文索引

# ── RAG 检索参数 ───────────────────────────────────────────────
CHUNK_SIZE = 400          # 每个文本块的最大字符数
CHUNK_OVERLAP = 60        # 相邻块重叠字符数
TOP_K_VECTOR = 5          # 向量检索召回数
TOP_K_KEYWORD = 5         # 关键词检索召回数
TOP_K_FINAL = 3           # 送给大模型的最终条数
EMBEDDING_DIM = 512       #向量维度

# ── 景区基本信息 ───────────────────────────────────────────────
SCENIC_NAME = "灵山胜境"
SCENIC_AREA_ID = "LS"

# 在文件末尾追加，其余内容不动
MYSQL_HOST     = "localhost"
MYSQL_PORT     = 3306
MYSQL_USER     = "root"
MYSQL_PASSWORD = "your_password"
MYSQL_DB       = "scenic_rag"