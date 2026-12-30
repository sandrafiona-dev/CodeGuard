from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from app.schemas.project import ProjectAnalysisRequest, RepositoryAnalysisResponse
from app.services.repository_analysis import analyze_repository


class _SanitizedValidationRoute(APIRoute):
    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def sanitized_handler(request: Request):
            try:
                return await original_handler(request)
            except RequestValidationError:
                return JSONResponse(
                    status_code=422,
                    content={
                        "error": "Invalid analysis request",
                        "path": request.url.path,
                    },
                )

        return sanitized_handler


router = APIRouter(
    prefix="/api/v1",
    tags=["Repository Analysis"],
    route_class=_SanitizedValidationRoute,
)


@router.post(
    "/repositories/analyze",
    response_model=RepositoryAnalysisResponse,
    summary="Analyze a Git repository commit",
)
async def analyze_repository_endpoint(
    analysis_request: ProjectAnalysisRequest,
) -> RepositoryAnalysisResponse:
    return analyze_repository(
        repository_path=analysis_request.repository_path,
        commit_hash=analysis_request.commit_hash,
    )
