"""Tests for the batching in src/db/scripts/create_trips.py, without a database (the queries are mocked). The SQL itself is
tested against a real database in tests/integration/db/scripts/test_create_trips.py."""

from unittest.mock import AsyncMock

import pytest

from src.db.scripts import create_trips


async def test_taxis_are_done_in_batches(fake_database, monkeypatch, capsys):
    """The taxis are handled TAXIS_PER_BATCH at a time, the trip ids go on across batches, and the totals add up."""
    # Arrange: 5 taxis, 2 per batch, and every batch makes 3 trips, 10 traversals and skips 1 road point
    fake_database(create_trips)
    monkeypatch.setattr(create_trips, "TAXIS_PER_BATCH", 2)
    monkeypatch.setattr(create_trips, "get_taxi_ids", AsyncMock(return_value=["a", "b", "c", "d", "e"]))
    create_batch = AsyncMock(return_value=(3, 10, 1))
    monkeypatch.setattr(create_trips, "create_trips_for_taxis", create_batch)

    # Act
    await create_trips.create_trips()

    # Assert: 3 batches, and the trip ids go on where the last batch stopped
    assert [(call.args[2], call.args[3]) for call in create_batch.await_args_list] == [
        (["a", "b"], 1), (["c", "d"], 4), (["e"], 7),
    ]
    assert "Done! 9 trips, 30 traversals, 3 road points skipped" in capsys.readouterr().out


async def test_old_trips_are_deleted_first(fake_database, monkeypatch):
    """The first query empties the trip table (and with CASCADE the traversals), so running the script twice does not
    make duplicates."""
    session, _ = fake_database(create_trips)
    monkeypatch.setattr(create_trips, "get_taxi_ids", AsyncMock(return_value=["a"]))
    monkeypatch.setattr(create_trips, "create_trips_for_taxis", AsyncMock(return_value=(1, 1, 0)))

    await create_trips.create_trips()

    truncate = session.execute.await_args_list[0].args[0]
    assert str(truncate) == "TRUNCATE attribute_prediction.trip CASCADE"


async def test_without_trajectories(fake_database, monkeypatch):
    """Without any trajectories the script stops with an error instead of making 0 trips."""
    fake_database(create_trips)
    monkeypatch.setattr(create_trips, "get_taxi_ids", AsyncMock(return_value=[]))

    with pytest.raises(RuntimeError, match="No trajectories found"):
        await create_trips.create_trips()


async def test_main_closes_the_connections(fake_database, monkeypatch):
    """main() closes the database connections when it is done."""
    _, engine = fake_database(create_trips)
    monkeypatch.setattr(create_trips, "create_trips", AsyncMock())

    await create_trips.main()

    engine.dispose.assert_awaited_once()
