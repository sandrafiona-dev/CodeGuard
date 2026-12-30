
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    application: str
    version: str
    environment: str


class APIInfoResponse(BaseModel):
    name: str
    version: str
    description: str
    model_loaded: bool = False


class ErrorResponse(BaseModel):
    error: str
    detail: str | list | dict | None = None
