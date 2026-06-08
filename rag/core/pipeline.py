from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.config import config


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLM, prompt_builder: PromptBuilder):
        self.retriever = retriever
        self.llm = llm
        self.prompt_builder = prompt_builder

    def ask(self, query: str, top_k: int = None) -> str:
        if top_k is None:
            top_k = config.TOP_K_FINAL

        # 1️⃣ 检索
        contexts = self.retriever.retrieve(query, top_k)

        # ❗没找到资料
        if not contexts:
            return "当前资料中未找到相关信息。"

        # 2️⃣ 构建prompt
        prompt = self.prompt_builder.build(query, contexts)

        # 3️⃣ LLM回答
        answer = self.llm.chat(prompt)

        return answer