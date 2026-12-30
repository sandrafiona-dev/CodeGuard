
from fastapi.testclient import TestClient
from app.core.exceptions import CodeGuardException
from fastapi import APIRouter
from app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "CodeGuard API"
    assert data["version"] == "1.0.0"


def test_api_information():
    response = client.get("/api/v1/info")

    assert response.status_code == 200

    data = response.json()

    assert data["name"] == "CodeGuard API"
    assert data["model_loaded"] is False


def test_swagger_documentation():
    response = client.get("/docs")

    assert response.status_code == 200

def test_custom_exception_handler():
    test_router = APIRouter()

    @test_router.get("/test-error")
    async def trigger_error():
        raise CodeGuardException(
            message="Test error",
            status_code=400
        )

    app.include_router(test_router)

    response = client.get("/test-error")

    assert response.status_code == 400
    assert response.json()["error"] == "Test error"
    assert response.json()["path"] == "/test-error"