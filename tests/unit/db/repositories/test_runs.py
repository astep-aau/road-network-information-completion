"""Tests for src/db/repositories/runs.py that do not need a database (the session is mocked)."""

from unittest.mock import AsyncMock, Mock

import pytest

from src.db.repositories import PredictionRepository, runs


async def test_save_predictions_checks_lengths():
    """Saving predictions fails when there are not as many predictions as segments."""
    with pytest.raises(ValueError):
        await PredictionRepository(AsyncMock()).save_predictions(1, [10, 20], [1])


def test_git_commit_is_none_without_git(monkeypatch):
    """The code version is None when git is not installed, e.g. in the Docker image."""
    monkeypatch.setattr(runs.subprocess, "run", Mock(side_effect=FileNotFoundError("git")))

    assert runs.get_git_commit() is None


def test_git_commit_is_none_outside_a_repo(monkeypatch):
    """The code version is None outside a git repo, where git prints nothing to stdout."""
    monkeypatch.setattr(runs.subprocess, "run", Mock(return_value=Mock(stdout="")))

    assert runs.get_git_commit() is None
