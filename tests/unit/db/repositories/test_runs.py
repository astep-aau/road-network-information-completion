"""Tests for src/db/repositories/runs.py that do not need a database (the session is mocked)."""

from unittest.mock import AsyncMock

import pytest

from src.db.repositories import PredictionRepository


async def test_save_predictions_checks_lengths():
    with pytest.raises(ValueError):
        await PredictionRepository(AsyncMock()).save_predictions(1, [10, 20], [1])
