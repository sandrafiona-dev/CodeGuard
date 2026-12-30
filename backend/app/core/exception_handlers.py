
import logging

from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.exceptions import CodeGuardException


logger = logging.getLogger(__name__)


async def codeguard_exception_handler(
    request: Request,
    exc: CodeGuardException
):
    logger.warning(
        "Application error on %s: %s",
        request.url.path,
        exc.message
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.message,
            "path": request.url.path
        }
    )


async def general_exception_handler(
    request: Request,
    exc: Exception
):
    logger.exception(
        "Unexpected error on %s",
        request.url.path
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "path": request.url.path
        }
    )
