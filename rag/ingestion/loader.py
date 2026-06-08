import pandas as pd
from docx import Document


class DataLoader:

    def load_docx(self, path: str):
        doc = Document(path)
        text = []

        for para in doc.paragraphs:
            if para.text.strip():
                text.append(para.text.strip())

        return "\n".join(text)

    def load_excel(self, path: str):
        df = pd.read_excel(path)
        return df.to_dict(orient="records")