# rag/core/query_router.py

class QueryRouter:

    DB_KEYWORDS = [
        "门票",
        "票价",
        "多少钱",
        "开放时间",
        "几点开门",
        "几点关门",
        "营业时间",
        "路线",
        "怎么走",
        "景点",
        "位置",
        "演出时间",
        "表演时间"
    ]

    @classmethod
    def route(cls, query: str):
        query = query.lower()

        for keyword in cls.DB_KEYWORDS:
            if keyword in query:
                return "db"

        return "knowledge"