import enum

from sqlalchemy.dialects.postgresql import ENUM
from sqlalchemy.orm import DeclarativeBase

# Our tables are in this schema. The raw dataset tables (osm_edges etc.) are in "public".
SCHEMA = "attribute_prediction"


class Base(DeclarativeBase):
    """All our table classes inherit from this, so SQLAlchemy knows they are tables.
    The tables are made by the migrations in the data repo, we never create them from here, so a model only
    has to match its table (tests/integration/db/test_schema.py checks that).

    How to read a model: Mapped[int] is a column that is never empty, Mapped[int | None] can be NULL.
    mapped_column(...) gives the database type when Python's type is not enough, e.g. BigInteger or Text.
    """


# The enum types in the database. With these Python classes a typo like Partition.TSET is an error right away,
# instead of a string "tset" that the database only rejects when it is saved.

class TaskType(enum.StrEnum):
    """Whether an attribute is predicted as a class (road type) or as a number."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


class Partition(enum.StrEnum):
    """Which part of a split a segment is in, or which part a score was measured on."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class RunStatus(enum.StrEnum):
    """Where a training run is: still training, done, or crashed/stopped (set by ModelRunRepository)."""

    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


class MetricLevel(enum.StrEnum):
    """Whether a score is about the single road types or about the coarse categories."""

    FINE = "fine"  # scores per road type (ROAD_CLASSES in src/db/road_type_labels.py)
    COARSE = "coarse"  # scores per road category (highways, main_roads, ...)


def _values(enum_class):
    """Makes the database store the value ("train") and not the name ("TRAIN"), as the enum types expect."""
    return [member.value for member in enum_class]


# Connects each Python enum to its type in the database. create_type=False because the migrations already made them.
task_type_enum = ENUM(TaskType, name="task_type", schema=SCHEMA, create_type=False, values_callable=_values)
partition_enum = ENUM(Partition, name="partition", schema=SCHEMA, create_type=False, values_callable=_values)
run_status_enum = ENUM(RunStatus, name="run_status", schema=SCHEMA, create_type=False, values_callable=_values)
metric_level_enum = ENUM(MetricLevel, name="metric_level", schema=SCHEMA, create_type=False, values_callable=_values)
