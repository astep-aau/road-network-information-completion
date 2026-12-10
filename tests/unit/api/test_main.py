"""Tests for the startup and shutdown of the API in src/api/main.py, without a database (the database calls are mocked)."""

from unittest.mock import AsyncMock, Mock

import pytest

from src.api import main


@pytest.fixture
def fake_database(monkeypatch):
    """Replaces the database check and the engine, and returns them so a test can see if they were called"""
    check_database = AsyncMock()
    engine = Mock(dispose=AsyncMock())
    monkeypatch.setattr(main, "check_database", check_database)
    monkeypatch.setattr(main, "engine", engine)
    return check_database, engine


async def test_startup_checks_the_database(fake_database, monkeypatch):
    """On Postgres with DB_CHECK_MIGRATIONS on, startup checks the database, and shutdown closes the connections."""
    # Arrange: a Postgres database with the migration check turned on, like on the server
    check_database, engine = fake_database
    monkeypatch.setattr(main.settings, "database_url", "postgresql+asyncpg://user:password@db/data")
    monkeypatch.setattr(main.settings, "db_check_migrations", True)

    # Act: start and stop the API
    async with main.lifespan(main.app):
        check_database.assert_awaited_once()

    # Assert: the connections are closed when the API stops
    engine.dispose.assert_awaited_once()


async def test_startup_skips_the_check_for_sqlite(fake_database, monkeypatch):
    """SQLite (used in CI) does not have our tables, so there is nothing to check"""
    check_database, engine = fake_database
    monkeypatch.setattr(main.settings, "database_url", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setattr(main.settings, "db_check_migrations", True)

    async with main.lifespan(main.app):
        pass

    check_database.assert_not_awaited()
    engine.dispose.assert_awaited_once()


async def test_startup_skips_the_check_when_turned_off(fake_database, monkeypatch):
    """With DB_CHECK_MIGRATIONS off, startup does not check the database, even on Postgres."""
    check_database, engine = fake_database
    monkeypatch.setattr(main.settings, "database_url", "postgresql+asyncpg://user:password@db/data")
    monkeypatch.setattr(main.settings, "db_check_migrations", False)

    async with main.lifespan(main.app):
        pass

    check_database.assert_not_awaited()
