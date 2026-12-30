from fastapi import APIRouter

from app.core.config import settings
from app.schemas.common import HealthResponse, APIInfoResponse


router = APIRouter(tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API health"
)
async def health_check():
    return HealthResponse(
        status="healthy",
        application=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT
    )


@router.get(
    "/api/v1/info",
    response_model=APIInfoResponse,
    summary="Get API information"
)
async def api_information():
    return APIInfoResponse(
        name=settings.APP_NAME,
        version=settings.APP_VERSION,
        description=settings.APP_DESCRIPTION,
        model_loaded=False
    )
