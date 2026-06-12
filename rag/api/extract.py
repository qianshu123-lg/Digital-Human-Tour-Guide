# rag/api/extract.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List

from rag.ingestion.extractor import StructuredExtractor

router = APIRouter(
    prefix="/api/extract",
    tags=["LLM抽取"]
)

extractor = StructuredExtractor()


class ExtractRequest(BaseModel):
    scenic_id: str
    text: str


class ExtractedItem(BaseModel):
    name: str
    category: str
    description: str
    open_time: str
    ticket_price: str
    duration: str
    tips: str


class ExtractResponse(BaseModel):
    code: int
    message: str
    data: Optional[List[ExtractedItem]] = None


@router.post("", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    if not req.text.strip():
        return ExtractResponse(
            code=400,
            message="文本不能为空",
            data=None
        )

    result = await extractor.extract_async(
        req.text,
        req.scenic_id
    )

    if result["status"] == "ok":
        return ExtractResponse(
            code=0,
            message="success",
            data=result["items"]
        )
    else:
        return ExtractResponse(
            code=500,
            message=result["error"],
            data=None
        )