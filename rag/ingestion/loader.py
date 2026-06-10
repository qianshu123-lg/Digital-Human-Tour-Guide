import pandas as pd
from docx import Document


class DataLoader:

    def load_docx(self, path: str):
        from docx.oxml.ns import qn
        doc = Document(path)
        text = []

        # 按文档原始顺序遍历，段落和表格都处理
        for block in doc.element.body:
            # 段落
            if block.tag == qn('w:p'):
                para_text = block.text if hasattr(block, 'text') else ''.join(
                    node.text or '' for node in block.iter() if node.tag == qn('w:t')
                )
                if para_text.strip():
                    text.append(para_text.strip())

            # 表格
            elif block.tag == qn('w:tbl'):
                for row in block.findall('.//' + qn('w:tr')):
                    cells = row.findall('.//' + qn('w:tc'))
                    row_text = '\t'.join(
                        ''.join(node.text or '' for node in cell.iter() if node.tag == qn('w:t'))
                        for cell in cells
                    ).strip()
                    if row_text:
                        text.append(row_text)

        result = "\n".join(text)
        print(f"📄 读取完成：{path.split(chr(92))[-1]}（{len(result)} 字）")
        return result

    def load_excel(self, path: str):
        df = pd.read_excel(path)
        return df.to_dict(orient="records")