"""Fixtures for the data layer unit tests."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.fixture
def fake_database(monkeypatch):
    """Replaces session_scope and engine in a script module, so the script runs without a database.

    Use it like this: session, engine = fake_database(create_trips)
    Every session_scope() gives the same fake session. engine.dispose() can be checked with assert_awaited_once().
    """
    def replace(module):
        session = AsyncMock()
        engine = Mock(dispose=AsyncMock())

        @asynccontextmanager
        async def fake_session_scope():
            yield session

        monkeypatch.setattr(module, "session_scope", fake_session_scope)
        monkeypatch.setattr(module, "engine", engine)
        return session, engine

    return replace
