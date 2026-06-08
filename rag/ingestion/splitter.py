from typing import List


class TextSplitter:
    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 60):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> List[str]:
        """将文本分割成块"""
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # 如果还没到结尾，尝试在句号、问号等处断开
            if end < len(text):
                # 寻找最近的句号、问号、感叹号或换行
                for i in range(end, max(start, end - 100), -1):
                    if text[i] in '。！？；\n':
                        end = i + 1
                        break

            chunks.append(text[start:end].strip())
            start = end - self.chunk_overlap

        return chunks