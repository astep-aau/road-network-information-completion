"""What the API sends back. FastAPI uses these classes to check the responses and to make the /docs page."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from src.db.models import MetricLevel, Partition, RunStatus


class EpochResponse(BaseModel):
    """One epoch of a run's training curve (a row of the epoch table)."""

    # from_attributes lets us make it straight from a database row
    model_config = ConfigDict(from_attributes=True)

    epoch: int
    train_loss: float | None
    val_loss: float | None
    val_macro_f1: float | None


class MetricResponse(BaseModel):
    """One score of a run (a row of the metric table). class_id is None for overall scores like macro_f1."""

    model_config = ConfigDict(from_attributes=True)

    partition: Partition
    level: MetricLevel
    metric_name: str
    class_id: int | None
    value: float


class RunResponse(BaseModel):
    """A training run (a row of the model_run table), used in the list of runs."""

    model_config = ConfigDict(from_attributes=True)

    run_id: int
    attribute_id: int
    label_rule_version: int
    split_id: int
    feature_set_id: int
    architecture: str
    hyperparameters: dict | None
    seed: int
    code_version: str | None
    started_at: datetime | None
    status: RunStatus


class RunDetailResponse(RunResponse):
    """A run together with its training curve and its scores, the answer of GET /runs/{run_id}."""
    epochs: list[EpochResponse]
    metrics: list[MetricResponse]
