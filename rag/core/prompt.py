class PromptBuilder:
    def __init__(self, scenic_name: str = "景区"):
        self.scenic_name = scenic_name

    def build(self, query: str, contexts: list[str]) -> str:
        context_text = "\n".join(contexts)

        return f"""
你是【{self.scenic_name}】的专业导游AI。

【重要规则】
- 只能使用【资料】回答问题
- 不允许编造信息
- 如果资料没有答案，必须回答：
  “当前资料中未找到相关信息”

【资料】
{context_text}

【问题】
{query}

请用清晰、简洁的中文回答游客：
"""