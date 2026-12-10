# Lets the rest of the code write "from src.db.models import ModelRun" without knowing which file it is in.
# It also loads every model as soon as one is imported. Without that SQLAlchemy would not know the tables the
# ForeignKeys point to, and tests/integration/db/test_schema.py (which checks all of Base.metadata) would miss some.
from src.db.models.base import SCHEMA, Base, MetricLevel, Partition, RunStatus, TaskType
from src.db.models.labels import Attribute, AttributeClass, LabelRule, SegmentLabel, Split, SplitAssignment
from src.db.models.network import OsmEdge, Segment
from src.db.models.runs import Epoch, FeatureSet, FeatureSetFeature, Metric, ModelRun, Prediction
from src.db.models.trips import Traversal, Trip
