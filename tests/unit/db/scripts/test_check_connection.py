"""Tests for src/db/scripts/check_connection.py that do not need a database (the engine is mocked)."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest

from src.db.scripts import check_connection
from src.db.config import EXPECTED_MIGRATION


@pytest.fixture
def fake_engine(monkeypatch):
    """Replaces the engine and the migration check. connection.scalar gives the answers of the queries in order:
    the version, the number of segments and the number of labels."""
    connection = Mock(scalar=AsyncMock(side_effect=["PostgreSQL 18.1, compiled by gcc", 180000, 120000]))

    @asynccontextmanager
    async def connect():
        yield connection

    engine = Mock(connect=connect, dispose=AsyncMock())
    monkeypatch.setattr(check_connection, "engine", engine)
    monkeypatch.setattr(check_connection, "check_database", AsyncMock())
    monkeypatch.setattr(check_connection.settings, "database_url", "postgresql+asyncpg://user:secret@localhost:5432/data")
    return engine, connection


async def test_prints_what_it_finds(fake_engine, capsys):
    """The script prints where it connects, the Postgres version, the migration and the counts, and closes the
    connections."""
    engine, _ = fake_engine

    await check_connection.main()

    output = capsys.readouterr().out
    assert "Connecting to localhost:5432/data" in output
    assert "Connected: PostgreSQL 18.1" in output
    assert f"Migrations OK (found {EXPECTED_MIGRATION})" in output
    assert "Segments: 180000, labels: 120000" in output
    engine.dispose.assert_awaited_once()


async def test_password_is_not_printed(fake_engine, capsys):
    """The database password from DATABASE_URL is never printed."""
    await check_connection.main()

    assert "secret" not in capsys.readouterr().out


async def test_tells_how_to_make_labels_when_there_are_none(fake_engine, capsys):
    """With 0 labels, the script prints the command that creates them."""
    _, connection = fake_engine
    connection.scalar.side_effect = ["PostgreSQL 18.1", 180000, 0]

    await check_connection.main()

    assert "python -m src.db.scripts.create_road_type_labels" in capsys.readouterr().out


async def test_prints_failed_and_closes_the_connections(fake_engine, capsys):
    """When a check fails, the script prints FAILED with the reason, and still closes the connections."""
    engine, _ = fake_engine
    check_connection.check_database.side_effect = RuntimeError("migration 007 is missing")

    await check_connection.main()

    assert "FAILED: migration 007 is missing" in capsys.readouterr().out
    engine.dispose.assert_awaited_once()
