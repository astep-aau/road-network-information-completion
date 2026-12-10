# Data layer (`src/db`)

This is the code we use to talk to the database, both from the API and from the ML scripts.
The database is PostGIS and the tables are made by the migrations in the
[astep-aau/Database](https://github.com/astep-aau/Database) repo. We never create tables from this repo.

```
src/db/
├── config.py       # reads DATABASE_URL from the environment or .env
├── engine.py       # the connection, session_scope(), get_session() and check_database()
├── exceptions.py   # NotFoundError
├── models/         # one class per table, they have to match the migrations
├── repositories/   # the functions we use to read and write data
├── road_type_labels.py  # the road types, their categories and the label rule
└── scripts/        # code you run with python -m (check_connection, create_road_type_labels, create_trips)
```

## Connecting

Everything is set with `DATABASE_URL`. How to set it up, locally or against the server database, is in the
[root README](../../README.md#database). To check that a connection works, run:

```bash
python -m src.db.scripts.check_connection
```

When the API starts it checks that the database has run the migration in `EXPECTED_MIGRATION`
(`config.py`). When our code starts using tables or columns from a newer migration, update the models and that line.

## Labels

The road type classes and the label of every segment are saved in the database by a script.
Run it once on every new database (it is safe to run again):

```bash
python -m src.db.scripts.create_road_type_labels
```

The ML code trains on these labels (`src/ml/data/database_loader.py` reads them). The rule is the
highway tag, with link roads merged into their parent type. Segments with other tags get no label.

The road types and their categories are listed once, in `road_type_labels.py`. The ML code makes its
`ROAD_CLASSES` and `ROAD_GROUPS` from that list, so change it there only. The position of a road type is its
label number in the ML code, so only add new road types at the end.

The class ids are made by the database, so they are not the same as the index in `ROAD_CLASSES`. Always look
classes up by name.

## Trips

The `trip` and `traversal` tables are made from the raw taxi data in `public.trajectories` by a
script. Run it after the trajectories are imported (it is safe to run again, old trips are deleted):

```bash
python -m src.db.scripts.create_trips
```

- One trajectory becomes one `trip`. `trip.trajectory_id` is the id of the raw row.
- Each road point `[segment_id, enter_time, speed_mps, duration_s]` becomes one `traversal`.
  Points with a segment that is not in the map are skipped.
- Trip ids are 1, 2, 3, ... sorted by taxi and trajectory, so the same data gives the same ids.
- It only uses `traj_train_100` (see `DATASET` in the script). The other train files are smaller copies of it.

It needs the migration `attribute_prediction/0019_trip_trajectory_id.sql` from the data repo.
The ML code reads the map from the `segment` view, which needs `attribute_prediction/0020_segment_key.sql`.

## How to use it

The repositories never commit. `session_scope()` commits at the end of the `async with` block, and if an
error happens it rolls everything back, so a training run is saved completely or not at all.

```python
import asyncio
from src.db.engine import session_scope
from src.db.road_type_labels import LABEL_RULE_VERSION
from src.db.models import MetricLevel, Partition
from src.db.repositories import AttributeRepository, MetricRepository, ModelRunRepository, PredictionRepository

async def save_results(split_id, feature_set_id, scores, segment_ids, predictions):
    async with session_scope() as session:
        attribute = await AttributeRepository(session).get_by_name("road_type")
        run = await ModelRunRepository(session).start_run(
            attribute_id=attribute.attribute_id, label_rule_version=LABEL_RULE_VERSION, split_id=split_id,
            feature_set_id=feature_set_id, architecture="graphsage", seed=0, hyperparameters={"lr": 0.01},
        )
        await MetricRepository(session).save_metrics(run.run_id, Partition.TEST, MetricLevel.FINE, scores)
        await PredictionRepository(session).save_predictions(run.run_id, segment_ids, predictions)
        await ModelRunRepository(session).finish_run(run.run_id)

asyncio.run(save_results(...))
```

In a FastAPI route use `session: AsyncSession = Depends(get_session)` instead.

## Functions

All repositories have the basic CRUD functions: `get(id)`, `get_all(**filters)`, `create(**values)`,
`update(id, **values)` and `delete(id)`. On top of that:

| Repository | Functions |
|---|---|
| `SegmentRepository` | `get_highway_tags`, `get_map_features` (read only, the segment table is a view) |
| `AttributeRepository` | `get_by_name`, `get_classes`, `add_class` |
| `LabelRepository` | `get_labels`, `save_labels`, `get_or_create_rule` |
| `SplitRepository` | `create_split`, `get_partitions` |
| `FeatureSetRepository` | `get_or_create` |
| `ModelRunRepository` | `start_run`, `finish_run`, `fail_run` |
| `EpochRepository` | only the basic ones |
| `MetricRepository` | `save_metrics` |
| `PredictionRepository` | `save_predictions` |

We only added the functions we need right now. New ones can be added when we need them.

## Tests

```bash
pytest tests/unit/db           # no database needed
pytest tests/integration/db    # needs TEST_DATABASE_URL in .env
```

The integration tests roll back everything they do, so they do not change your database.
`test_schema.py` checks that the models still match the real tables.
