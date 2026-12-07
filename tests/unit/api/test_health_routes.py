import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_root(client: AsyncClient):
    """Test GET /health/ returns healthy status"""
    # Act
    response = await client.get("/health/")

    # Assert
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


@pytest.mark.asyncio
async def test_health_liveness(client: AsyncClient):
    """Test GET /health/live returns alive status"""
    # Act
    response = await client.get("/health/live")

    # Assert
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "alive"


@pytest.mark.asyncio
async def test_health_readiness(client: AsyncClient, fake_session):
    """Test GET /health/ready checks database connectivity"""
    # Arrange: fake_session answers every query, like a database that is up

    # Act
    response = await client.get("/health/ready")

    # Assert
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert data["database"] == "connected"
    assert data["service"] == "Road-Network-Information-Completion API"
    fake_session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_health_readiness_without_database(client: AsyncClient, fake_session):
    """Test GET /health/ready returns 503 when the database cannot be reached"""
    # Arrange: every query fails, like when the database is down
    fake_session.execute.side_effect = Exception("connection refused")

    # Act
    response = await client.get("/health/ready")

    # Assert
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["status"] == "not ready"
    assert detail["database"] == "disconnected"
    assert detail["error"] == "connection refused"
