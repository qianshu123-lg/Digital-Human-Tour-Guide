import sys
import os
import uuid

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag.core.pipeline import RAGPipeline
from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.core.scenic_store import ScenicStore
from rag.embedding.embedder import Embedder
from rag.vectorstore.faiss_store import FaissStore
from rag.ingestion.knowledge_builder import KnowledgeBuilder
from rag.ingestion.loader import DataLoader


BANNER = """
╔══════════════════════════════════════════╗
║    灵山胜境 · AI 数字人导游系统          ║
║    智能导游：灵山小慧                    ║
╚══════════════════════════════════════════╝
输入问题与我对话，输入 exit 退出
输入 route 查看推荐路线，输入 ticket 查询票价
"""

# 文档路径（集中管理，方便修改）
DOC_HISTORY = "C:\\Users\\26655\\Desktop\\示范景区公开资料包\\灵山胜境：历史、文化、景点特色与个性化游览指南.docx"
DOC_DATASET = "C:\\Users\\26655\\Desktop\\示范景区公开资料包\\灵山胜境 景点结构化数据集.docx"

# 拈花湾数据集在 DOC_DATASET 里的分隔标志（原文第一个字）
NH_SPLIT_KEYWORD = "表2：拈花湾禅意小镇 景点数据集"


# =========================
# 构建 RAG 管道（单景区，兼容旧逻辑）
# =========================
def build_pipeline(scenic_id: str = "lingshan"):
    embedder = Embedder()
    scenic_store = ScenicStore(embedder)

    if not scenic_store.is_available(scenic_id):
        print(f"⚠️ 景区 [{scenic_id}] 知识库不存在，请先运行 --init 或 --init-multi")
        vectorstore = FaissStore()
    else:
        vectorstore = scenic_store.get(scenic_id)

    scenic_name = scenic_store.get_name(scenic_id)

    retriever = Retriever(vectorstore=vectorstore, embedder=embedder)
    llm = LLM()
    prompt_builder = PromptBuilder(scenic_name=scenic_name)

    return RAGPipeline(retriever, llm, prompt_builder)


# =========================
# 原有单知识库初始化（保留，不删）
# =========================
def run_init():
    print("🚀 初始化知识库（单库模式）...")
    os.makedirs("data", exist_ok=True)

    embedder = Embedder()
    vectorstore = FaissStore()
    kb = KnowledgeBuilder(vectorstore, embedder)
    loader = DataLoader()

    doc_text_1 = loader.load_docx(DOC_HISTORY)
    doc_text_2 = loader.load_docx(DOC_DATASET)
    combined = doc_text_1 + "\n" + doc_text_2

    kb.build([combined])
    vectorstore.save("data/faiss/lingshan")

    print("✅ 单库初始化完成 → data/faiss/lingshan")


# =========================
# 多景区知识库初始化（新增）
# =========================
def run_init_multi():
    print("🚀 初始化多景区知识库...")
    os.makedirs("data/faiss", exist_ok=True)

    embedder = Embedder()
    loader = DataLoader()

    # ── 读取两个文档 ────────────────────────────────
    print("📄 读取文档...")
    doc_history = loader.load_docx(DOC_HISTORY)
    doc_dataset = loader.load_docx(DOC_DATASET)

    # ── 按分隔关键词切割数据集文档 ──────────────────
    if NH_SPLIT_KEYWORD in doc_dataset:
        ls_dataset = doc_dataset.split(NH_SPLIT_KEYWORD)[0]
        nh_dataset = doc_dataset.split(NH_SPLIT_KEYWORD)[1]
        print(f"✂️  数据集已切割：灵山部分 {len(ls_dataset)} 字 / 拈花湾部分 {len(nh_dataset)} 字")
    else:
        print(f"⚠️  未找到分隔标志「{NH_SPLIT_KEYWORD}」，数据集全部归入灵山胜境")
        ls_dataset = doc_dataset
        nh_dataset = ""

    # ── 历史文化文档是否包含拈花湾内容 ──────────────
    # 如果历史文档只写灵山，不含拈花湾，直接全给灵山
    # 如果历史文档也有拈花湾章节，同样按关键词切割
    if NH_SPLIT_KEYWORD in doc_history:
        ls_history = doc_history.split(NH_SPLIT_KEYWORD)[0]
        nh_history = doc_history.split(NH_SPLIT_KEYWORD)[1]
    else:
        ls_history = doc_history
        nh_history = ""

    # ── 构建灵山胜境知识库 ──────────────────────────
    print("\n📦 构建灵山胜境知识库...")
    vs_ls = FaissStore()
    kb_ls = KnowledgeBuilder(vs_ls, embedder)
    kb_ls.build([ls_history, ls_dataset])
    vs_ls.save("data/faiss/lingshan")
    print("✅ 灵山胜境知识库完成 → data/faiss/lingshan")

    # ── 构建拈花湾知识库 ────────────────────────────
    if nh_dataset or nh_history:
        print("\n📦 构建拈花湾知识库...")
        vs_nh = FaissStore()
        kb_nh = KnowledgeBuilder(vs_nh, embedder)
        texts = [t for t in [nh_history, nh_dataset] if t]
        kb_nh.build(texts)
        vs_nh.save("data/faiss/nianhuawan")
        print("✅ 拈花湾知识库完成 → data/faiss/nianhuawan")
    else:
        print("\n⚠️  未找到拈花湾内容，跳过拈花湾知识库构建")

    print("\n🎉 多景区知识库初始化完成！")
    print("   运行 python main.py --chat lingshan    启动灵山导游")
    print("   运行 python main.py --chat nianhuawan  启动拈花湾导游")


# =========================
# 聊天模式
# =========================
def run_chat(scenic_id: str = None):
    # 如果没有通过命令行指定，就在终端里让用户选
    if not scenic_id:
        print("\n请选择景区：")
        print("  1. 灵山胜境")
        print("  2. 拈花湾禅意小镇")
        choice = input("请输入编号（1/2）: ").strip()
        scenic_id = "lingshan" if choice == "1" else "nianhuawan"
    pipeline = build_pipeline(scenic_id)
    scenic_name = ScenicStore().get_name(scenic_id)

    banner = BANNER.replace("灵山胜境", scenic_name).replace("灵山小慧", f"{scenic_name}小慧")
    print(banner)

    session_id = str(uuid.uuid4())[:8]

    tid = input("请输入游客昵称（可跳过）: ").strip()
    if tid:
        print(f"欢迎您，{tid}！")
    else:
        print(f"您好，欢迎来到{scenic_name}！")

    print("\n💬 AI导游已上线，请提问...\n")

    while True:
        try:
            user_input = input("您: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见，祝您旅途愉快！🙏")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "退出"):
            break

        if user_input == "route":
            user_input = "推荐游览路线"
        elif user_input == "ticket":
            user_input = "门票价格是多少"

        try:
            answer = pipeline.ask(
                user_input,
                session_id=session_id,
                visitor_name=tid if tid else None,
            )
            print(f"\n🏯 {scenic_name}小慧: {answer}\n")
        except Exception as e:
            print(f"\n❌ 系统错误: {e}\n")


# =========================
# 测试模式
# =========================
def run_test(scenic_id: str = "lingshan"):
    print(f"🧪 测试模式 - 景区：{scenic_id}")
    pipeline = build_pipeline(scenic_id)

    test_questions = [
        "景区什么时候开放？",
        "门票多少钱？",
        "九龙灌浴什么时候表演？",
        "灵山大佛有多高？"
    ]

    for q in test_questions:
        print(f"\n问题: {q}")
        print(f"回答: {pipeline.ask(q)}")
        print("-" * 40)


# =========================
# 启动入口
# =========================
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"
    # 第二个参数为景区 ID，默认灵山
    scenic = sys.argv[2] if len(sys.argv) > 2 else "lingshan"

    if mode == "--init":
        run_init()
    elif mode == "--init-multi":
        run_init_multi()
    elif mode == "--test":
        run_test(scenic)
    elif mode == "--chat":
        run_chat(scenic)
    else:
        run_chat(scenic)