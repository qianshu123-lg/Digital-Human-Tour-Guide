# main.py — 系统主入口
import sys
import os
import uuid


# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag.core.pipeline import RAGPipeline
from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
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


def build_pipeline():
    embedder = Embedder()
    vectorstore = FaissStore()

    # ⭐ 加载已有知识库
    try:
        vectorstore.load("data/faiss")
    except:
        print("⚠️ 未找到知识库，将使用空库")

    retriever = Retriever(vectorstore=vectorstore, embedder=embedder)
    llm = LLM()
    prompt_builder = PromptBuilder()

    return RAGPipeline(retriever, llm, prompt_builder)


def run_init():
    print("🚀 初始化知识库...")

    os.makedirs("data", exist_ok=True)

    embedder = Embedder()
    vectorstore = FaissStore()
    kb = KnowledgeBuilder(vectorstore, embedder)

    loader = DataLoader()

    # ===== 1️⃣ 加载 docx（核心知识）=====
    doc_text_1 = loader.load_docx(
        "C:\\Users\\26655\\Desktop\\示范景区公开资料包\\灵山胜境：历史、文化、景点特色与个性化游览指南.docx")
    doc_text_2 = loader.load_docx("C:\\Users\\26655\\Desktop\\示范景区公开资料包\\灵山胜境 景点结构化数据集.docx")

    combined_doc_text = doc_text_1 + "\n" + doc_text_2

    # ===== 2️⃣ 加载 excel（游客行为数据）=====
    excel_data = loader.load_excel("C:\\Users\\26655\\Desktop\\示范景区公开资料包\\景点景区旅游数据行为分析数据.xlsx")

    # 把行为数据转成文本（使用正确的列名）
    behavior_texts = []
    for row in excel_data:
        behavior_texts.append(
            f"游客{row['tourist_id']}（{row['user_nickname']}），年龄{row['age']}岁，性别{row['gender']}，"
            f"在{row['visit_date']}参观了{row['attraction_name']}（{row['attraction_type']}），"
            f"停留{row['stay_duration']}小时，门票{row['ticket_cost']}元，餐饮{row['food_cost']}元，"
            f"购物{row['shopping_cost']}元，交通{row['transport_cost']}元，娱乐{row['entertainment_cost']}元，"
            f"总计消费{row['total_cost']}元，同行{row['group_size']}人，满意度评分{row['satisfaction']}"
        )

    # ===== 3️⃣ 合并知识 =====
    all_texts = [combined_doc_text] + behavior_texts

    # ===== 4️⃣ 写入向量库 =====
    kb.build(all_texts)

    # ===== 5️⃣ 保存 =====
    vectorstore.save("data/faiss")

    print(f"✅ 初始化完成，共加载 {len(all_texts)} 条知识（1个文档 + {len(behavior_texts)}条游客数据）")



def run_chat():
    """命令行交互式对话"""
    pipeline = build_pipeline()

    print(BANNER)

    session_id = str(uuid.uuid4())[:8]
    tourist_id = None
    history = []

    tid = input("请输入您的游客ID（直接回车跳过）: ").strip()
    if tid:
        tourist_id = tid
        print(f"欢迎您，游客 {tid}！")
    else:
        print("您好，欢迎来到灵山胜境！")

    print("\n💬 灵山小慧已就绪，请开始提问…\n")

    while True:
        try:
            user_input = input("您: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n感恩相遇，祝您平安吉祥！🙏")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "退出", "bye"):
            print("感恩相遇，祝您平安吉祥！🙏")
            break

        # 快捷命令
        if user_input == "route":
            user_input = "有哪些游览路线推荐？"
        elif user_input == "ticket":
            user_input = "门票多少钱？有哪些优惠？"

        # ===== RAG 核心调用 =====
        try:
            result = pipeline.ask(user_input)
            print(f"\n🏯 灵山小慧: {result}\n")
        except Exception as e:
            print(f"\n❌ 系统错误: {e}\n")

        # 更新历史
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result})


def run_test():
    """运行标准测试集"""
    print("🧪 运行自动化测试集…")

    # 简单的测试
    pipeline = build_pipeline()

    test_questions = [
        "景区什么时候开放？",
        "门票多少钱？",
        "九龙灌浴表演是什么时候？",
        "灵山大佛有多高？"
    ]

    print("\n开始测试...\n")
    for q in test_questions:
        print(f"问题: {q}")
        answer = pipeline.ask(q)
        print(f"回答: {answer}\n")
        print("-" * 50)


def run_admin():
    """管理后台：数据大屏 + 报告"""
    print("\n=== 📊 数据大屏 ===")
    print("当前版本: 灵山胜境 AI 导游系统 v1.0")
    print("知识库状态: 已加载")
    print("AI 模型: DeepSeek")
    print("\n提示: 完整的管理功能正在开发中...")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "chat"

    if mode == "--init":
        run_init()
    elif mode == "--test":
        run_test()
    elif mode == "--admin":
        run_admin()
    else:
        run_chat()