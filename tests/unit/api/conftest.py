"""Fixtures for the API unit tests.

`client` calls the API like a browser would. The health tests only need that.

`fake_session` makes the routes use a mocked database session instead of a real one, so the error
cases can be tested without a database. A test sets what the session does, e.g. that a query fails.
"""

from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.api.main import app
from src.db.engine import get_session


@pytest_asyncio.fixture
async def client():
    """An HTTP client that sends requests straight to the app, without starting a server."""
    # raise_app_exceptions=False: a crash in a route becomes a 500 answer (like on the server)
    # instead of an error in the test, so the 500 handler can be tested
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def fake_session():
    """Makes every route get this AsyncMock as its database session. The override is removed again after the test."""
    session = AsyncMock()

    # make the routes use the fake session instead of a normal one
    async def override_get_session():
        yield session

    app.dependency_overrides[get_session] = override_get_session
    yield session
    app.dependency_overrides.clear()
