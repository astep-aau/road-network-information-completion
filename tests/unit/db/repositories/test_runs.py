"""Tests for src/db/repositories/runs.py that do not need a database (the session is mocked)."""

from unittest.mock import AsyncMock, Mock

import pytest

from src.db.repositories import PredictionRepository, runs


async def test_save_predictions_checks_lengths():
    with pytest.raises(ValueError):
        await PredictionRepository(AsyncMock()).save_predictions(1, [10, 20], [1])


def test_git_commit_is_none_without_git(monkeypatch):
    # e.g. in the Docker image, where git is not installed
    monkeypatch.setattr(runs.subprocess, "run", Mock(side_effect=FileNotFoundError("git")))

    assert runs.get_git_commit() is None


def test_git_commit_is_none_outside_a_repo(monkeypatch):
    # git prints nothing to stdout when it is not run inside a git repo
    monkeypatch.setattr(runs.subprocess, "run", Mock(return_value=Mock(stdout="")))

    assert runs.get_git_commit() is None
