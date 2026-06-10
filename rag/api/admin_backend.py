from rag.ingestion.knowledge_builder import KnowledgeBuilder
from rag.core.pipeline import RAGPipeline
from rag.core.retriever import Retriever
from rag.core.llm import LLM
from rag.core.prompt import PromptBuilder
from rag.vectorstore.faiss_store import FaissStore
from rag.embedding.embedder import Embedder

embedder = Embedder()
vectorstore = FaissStore()
retriever = Retriever(vectorstore, embedder)

llm = LLM()
prompt_builder = PromptBuilder()

kb = KnowledgeBuilder(vectorstore, embedder)
rag = RAGPipeline(retriever, llm, prompt_builder)


def add_knowledge(text: str):
    kb.build([text])


def ask_question(question: str):
    return rag.ask(question)


def clear_knowledge():
    global vectorstore, retriever, rag, kb
    vectorstore = FaissStore()
    retriever = Retriever(vectorstore, embedder)
    rag = RAGPipeline(retriever, llm, prompt_builder)
    kb = KnowledgeBuilder(retriever)
    return "OK"