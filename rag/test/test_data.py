# rag/test/test_data.py
from rag.embedding.embedder import Embedder
from rag.vectorstore.faiss_store import FaissStore
from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.core.pipeline import RAGPipeline


def test_rag():
    print("=== RAG系统测试 ===\n")

    # 1. 初始化组件
    print("1. 初始化组件...")
    embedder = Embedder()
    store = FaissStore()
    retriever = Retriever(store, embedder)
    llm = LLM()
    prompt_builder = PromptBuilder()
    pipeline = RAGPipeline(retriever, llm, prompt_builder)

    # 2. 模拟知识库
    print("2. 添加知识...")
    texts = [
        "灵山胜境景区的开放时间是每天早上8点到下午5点30分。",
        "景区内有九龙灌浴表演，表演时间为每天10:00、11:30、14:00、16:00。",
        "灵山大佛高88米，是景区的标志性景点。",
        "景区有游船项目，可以在梵宫前的湖上游览，票价30元/人。",
        "景区门票为210元，包含所有主要景点。"
    ]

    for text in texts:
        vec = embedder.embed(text)
        store.add(vec, text)

    print(f"已添加 {len(texts)} 条知识\n")

    # 3. 测试查询
    test_questions = [
        "景区有什么可以坐船的地方？",
        "九龙灌浴表演是什么时候？",
        "灵山大佛有多高？",
        "景区门票多少钱？"
    ]

    for question in test_questions:
        print(f"问题: {question}")
        answer = pipeline.ask(question)
        print(f"回答: {answer}\n")
        print("-" * 50)


if __name__ == "__main__":
    test_rag()