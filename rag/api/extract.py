from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from rag.ingestion.extractor import StructuredExtractor

router = APIRouter(
    prefix="/api/extract",
    tags=["LLM抽取"]
)

extractor = StructuredExtractor()


class RouteWaypoint(BaseModel):
    """路线中的顺序节点"""
    name: str
    order: int
    description: Optional[str] = ""


class ExtractedItem(BaseModel):
    name: str
    category: str
    description: str
    open_time: str
    ticket_price: str
    duration: str
    tips: str
    waypoints: List[RouteWaypoint] = []


class ExtractRequest(BaseModel):
    scenic_id: str
    text: str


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
        # 将 dict 转换为 Pydantic 模型
        items = []
        for item in result["items"]:
            # 处理 waypoints
            waypoints = []
            if item.get("waypoints"):
                for wp in item["waypoints"]:
                    waypoints.append(RouteWaypoint(
                        name=wp.get("name", ""),
                        order=wp.get("order", 0),
                        description=wp.get("description", "")
                    ))

            items.append(ExtractedItem(
                name=item.get("name", ""),
                category=item.get("category", ""),
                description=item.get("description", ""),
                open_time=item.get("open_time", ""),
                ticket_price=item.get("ticket_price", ""),
                duration=item.get("duration", ""),
                tips=item.get("tips", ""),
                waypoints=waypoints
            ))

        return ExtractResponse(
            code=0,
            message="success",
            data=items
        )
    else:
        return ExtractResponse(
            code=500,
            message=result["error"],
            data=None
        )