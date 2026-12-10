"""Tests for BaseRepository in src/db/repositories/base.py, without a database (the session is mocked)."""

from unittest.mock import AsyncMock

import pytest

from src.db.exceptions import NotFoundError
from src.db.repositories import AttributeRepository


async def test_update_missing_row_raises_not_found():
    """update() on an id that does not exist raises NotFoundError (the API turns it into a 404)."""
    session = AsyncMock()
    session.get.return_value = None
    with pytest.raises(NotFoundError):
        await AttributeRepository(session).update(42, description="x")
