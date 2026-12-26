from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.model import detector

router = APIRouter()


@router.get("/health")
async def health_check():
    """200 when the trained model is loaded, 503 when it is missing."""
    info = {"service": "text-service", **detector.health()}
    return JSONResponse(info, status_code=200 if detector.is_ready() else 503)
