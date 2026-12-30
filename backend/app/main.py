
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.api.routes.health import router as health_router
from app.api.routes.repository_analysis import router as repository_analysis_router
from app.core.logging_config import configure_logging
from app.core.exceptions import CodeGuardException
from app.core.exception_handlers import (
    codeguard_exception_handler,
    general_exception_handler
)

def create_app() -> FastAPI:
    configure_logging()

    application = FastAPI(
        title=settings.APP_NAME,
        description=settings.APP_DESCRIPTION,
        version=settings.APP_VERSION,
        docs_url="/docs",
        redoc_url="/redoc"
    )

    application.add_exception_handler(
        CodeGuardException,
        codeguard_exception_handler
    )

    application.add_exception_handler(
        Exception,
        general_exception_handler
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"]
    )

    application.include_router(health_router)
    application.include_router(repository_analysis_router)

    @application.get("/")
    async def root():
        return {
            "message": "Welcome to CodeGuard API",
            "status": "running",
            "documentation": "/docs",
            "health": "/health"
        }

    return application


app = create_app()
