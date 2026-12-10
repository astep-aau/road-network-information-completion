"""Tests for session_scope in src/db/engine.py, without a database (the session is mocked)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.db import engine as engine_module


def make_fake_session(monkeypatch):
    """Replaces SessionLocal with a fake one and returns the fake session."""
    session = AsyncMock()
    fake_context = MagicMock()
    fake_context.__aenter__ = AsyncMock(return_value=session)
    fake_context.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(engine_module, "SessionLocal", lambda: fake_context)
    return session


async def test_session_scope_commits(monkeypatch):
    """When the with block finishes without an error, the changes are committed."""
    session = make_fake_session(monkeypatch)
    async with engine_module.session_scope():
        pass
    session.commit.assert_awaited_once()
    session.rollback.assert_not_awaited()


async def test_session_scope_rolls_back_on_error(monkeypatch):
    """When the with block raises an error, the changes are rolled back and the error is passed on."""
    session = make_fake_session(monkeypatch)
    with pytest.raises(ValueError):
        async with engine_module.session_scope():
            raise ValueError("something went wrong")
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()
