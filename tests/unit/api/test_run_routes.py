"""Tests for the run routes and the error handlers in src/api/main.py, without a database (the repositories are mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.db.exceptions import NotFoundError
from src.db.models import MetricLevel, Partition, RunStatus
from src.db.repositories import EpochRepository, MetricRepository, ModelRunRepository


def fake_run(run_id):
    """A run row with every field the API sends back"""
    return SimpleNamespace(
        run_id=run_id, attribute_id=1, label_rule_version=1, split_id=2, feature_set_id=3, architecture="mlp",
        hyperparameters={"lr": 0.01}, seed=0, code_version=None, started_at=None, status=RunStatus.RUNNING,
    )


async def test_list_runs_newest_first(client, fake_session, monkeypatch):
    """GET /runs/ returns the runs sorted with the newest (highest run_id) first."""
    # Arrange: the repository returns the runs in a random order
    monkeypatch.setattr(ModelRunRepository, "get_all", AsyncMock(return_value=[fake_run(1), fake_run(3), fake_run(2)]))

    # Act
    response = await client.get("/runs/")

    # Assert
    assert response.status_code == 200
    assert [run["run_id"] for run in response.json()] == [3, 2, 1]


async def test_get_run_with_epochs_and_metrics(client, fake_session, monkeypatch):
    """GET /runs/{run_id} returns the run with its epochs (sorted by epoch) and its scores."""
    # Arrange: the epochs come in the wrong order on purpose, the API should sort them
    epochs = [
        SimpleNamespace(epoch=2, train_loss=0.4, val_loss=0.5, val_macro_f1=0.6),
        SimpleNamespace(epoch=1, train_loss=0.8, val_loss=0.9, val_macro_f1=0.3),
    ]
    metric = SimpleNamespace(partition=Partition.TEST, level=MetricLevel.FINE, metric_name="macro_f1", class_id=None,
                             value=0.7)
    monkeypatch.setattr(ModelRunRepository, "get", AsyncMock(return_value=fake_run(5)))
    monkeypatch.setattr(EpochRepository, "get_all", AsyncMock(return_value=epochs))
    monkeypatch.setattr(MetricRepository, "get_all", AsyncMock(return_value=[metric]))

    # Act
    response = await client.get("/runs/5")

    # Assert
    assert response.status_code == 200
    data = response.json()
    assert data["run_id"] == 5
    assert data["architecture"] == "mlp"
    assert [epoch["epoch"] for epoch in data["epochs"]] == [1, 2]
    assert data["metrics"] == [
        {"partition": "test", "level": "fine", "metric_name": "macro_f1", "class_id": None, "value": 0.7}
    ]


async def test_get_missing_run_returns_404(client, fake_session, monkeypatch):
    """GET /runs/{run_id} answers 404 when the run does not exist."""
    # Arrange: the database has no run with this id
    monkeypatch.setattr(ModelRunRepository, "get", AsyncMock(return_value=None))

    # Act
    response = await client.get("/runs/999")

    # Assert
    assert response.status_code == 404
    assert response.json() == {"detail": "Run 999 was not found"}


async def test_run_id_must_be_a_number(client, fake_session):
    """A run_id that is not a number is rejected by FastAPI with 422."""
    response = await client.get("/runs/abc")
    assert response.status_code == 422


async def test_not_found_error_returns_404(client, fake_session, monkeypatch):
    """A NotFoundError from a repository is turned into a 404 by the handler in main.py"""
    monkeypatch.setattr(ModelRunRepository, "get", AsyncMock(side_effect=NotFoundError("Row 5 does not exist")))

    response = await client.get("/runs/5")

    assert response.status_code == 404
    assert response.json() == {"detail": "Row 5 does not exist"}


async def test_unexpected_error_returns_500(client, fake_session, monkeypatch):
    """Any other error is turned into a 500 by the handler in main.py, without showing the error message"""
    monkeypatch.setattr(ModelRunRepository, "get_all", AsyncMock(side_effect=RuntimeError("secret details")))

    response = await client.get("/runs/")

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
