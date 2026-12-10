"""Fixtures for the API integration tests.

`db_client` is for the routes that read our tables. Those tables only exist in Postgres, so these
tests need TEST_DATABASE_URL (they are skipped without it). They use the rolled back session from
tests/integration/conftest.py, so they never change the database.
"""

import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.api.main import app
from src.db.engine import get_session


@pytest_asyncio.fixture
async def db_client(session):
    """An HTTP client for the app whose routes use the rolled back test session."""
    # make the routes use the test session instead of a normal one
    async def override_get_session():
        yield session

    app.dependency_overrides[get_session] = override_get_session
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()
