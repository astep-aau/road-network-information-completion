# Tests for the parts of src/ml/save_run.py that do not need a database. Saving to a real database is tested in
# tests/integration/ml/test_save_run.py.

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch

from src.db.create_road_type_labels import LABEL_RULE_VERSION
from src.db.models import MetricLevel, Partition
from src.db.repositories import (AttributeRepository, EpochRepository, FeatureSetRepository, MetricRepository,
                                 ModelRunRepository, PredictionRepository, SplitRepository)
from src.ml import config, save_run
from src.ml.data.road_graph_builder import ROAD_CLASSES


# A graph of 3 segments. Segment 0 is a two-way road, so it has two database ids (11 and 12). Segment 2 has no label,
# so it is in none of the masks.
@pytest.fixture
def graph_and_masks():
    graph = {"edge_to_segment": {11: 0, 12: 0, 20: 1, 30: 2}}
    masks = {
        "train": torch.tensor([True, False, False]),
        "validation": torch.tensor([False, True, False]),
        "test": torch.tensor([False, False, False]),
    }
    return graph, masks


# Checks that both ids of a two-way road get the partition of their segment, and that unlabelled segments are left
# out (the database only stores the labelled segments of a split)
def test_split_assignments_per_database_id(graph_and_masks):
    graph, masks = graph_and_masks

    assert save_run.split_assignments(graph, masks) == {11: "train", 12: "train", 20: "val"}


# Checks that every database id gets the class_id of the road type predicted for its segment, also the unlabelled
# segment 30
def test_prediction_rows_per_database_id(graph_and_masks):
    graph, _ = graph_and_masks
    # Made-up class ids: 100 for the first road type, 101 for the second, ...
    class_ids = {name: 100 + i for i, name in enumerate(ROAD_CLASSES)}
    predictions = torch.tensor([0, 6, 2])

    segment_ids, predicted_class_ids = save_run.prediction_rows(graph, predictions, class_ids)

    assert segment_ids == [11, 12, 20, 30]
    assert predicted_class_ids == [100, 100, 106, 102]


# Checks that one feature name is saved for every column of x: the 10 map and traffic features and one neighbour
# label share per road type
def test_one_feature_name_per_column():
    assert len(save_run.FEATURE_NAMES) == 10 + len(ROAD_CLASSES)
    assert len(set(save_run.FEATURE_NAMES)) == len(save_run.FEATURE_NAMES)


# Checks that with SAVE_RUNS = False nothing touches the database, so the models can be trained without one
def test_nothing_is_saved_when_save_runs_is_off(monkeypatch, graph_and_masks):
    graph, masks = graph_and_masks
    monkeypatch.setattr(config, "SAVE_RUNS", False)

    def no_database(work):
        raise AssertionError("the database must not be used")

    monkeypatch.setattr(save_run, "run_in_database", no_database)

    assert save_run.save_split(graph, masks) is None
    assert save_run.start_run("GraphSAGE", 0, None, {}) is None
    save_run.finish_run(None, graph, torch.tensor([0, 0, 0]), {})
    save_run.fail_run(None)


# Checks that the split is described by its strategy, seed and shares, so the same split can be found again
def test_split_method_describes_the_split(monkeypatch):
    monkeypatch.setattr(config, "STRATEGY", "random")
    monkeypatch.setattr(config, "SPLIT_SEED", 42)
    monkeypatch.setattr(config, "TRAIN_SHARE", 0.6)
    monkeypatch.setattr(config, "VAL_SHARE", 0.2)

    assert save_run.split_method() == "random (seed 42, train 0.6, val 0.2)"


# Replaces the database session and the engine in save_run, and returns them so a test can see how they were used
@pytest.fixture
def fake_database(monkeypatch):
    session = Mock(name="session")
    engine = Mock(dispose=AsyncMock())

    @asynccontextmanager
    async def fake_session_scope():
        yield session

    monkeypatch.setattr(save_run, "session_scope", fake_session_scope)
    monkeypatch.setattr(save_run, "engine", engine)
    return session, engine


# Checks that run_in_database gives the work a session, returns its result and closes the connections afterwards
def test_run_in_database_returns_the_result(fake_database):
    session, engine = fake_database

    async def work(given_session):
        assert given_session is session
        return 7

    assert save_run.run_in_database(work) == 7
    engine.dispose.assert_awaited_once()


# Checks that the connections are also closed when the work fails, and that the error is not hidden
def test_run_in_database_closes_the_connections_after_an_error(fake_database):
    _, engine = fake_database

    async def work(session):
        raise RuntimeError("the database went away")

    with pytest.raises(RuntimeError, match="the database went away"):
        save_run.run_in_database(work)
    engine.dispose.assert_awaited_once()


# Checks that a clear error is raised when the database has no road_type attribute, instead of saving runs without one
def test_get_road_type_without_road_type(monkeypatch):
    monkeypatch.setattr(AttributeRepository, "get_by_name", AsyncMock(return_value=None))

    with pytest.raises(ValueError, match="road_type is not in the database"):
        asyncio.run(save_run.get_road_type(AsyncMock()))


# Checks that the road type classes are returned as {name: class_id}
def test_get_road_type_returns_the_class_ids(monkeypatch):
    monkeypatch.setattr(AttributeRepository, "get_by_name", AsyncMock(return_value=SimpleNamespace(attribute_id=3)))
    rows = [SimpleNamespace(name="primary", class_id=10), SimpleNamespace(name="residential", class_id=11)]
    session = AsyncMock()
    session.execute.return_value = Mock(scalars=Mock(return_value=rows))

    attribute_id, class_ids = asyncio.run(save_run.get_road_type(session))

    assert attribute_id == 3
    assert class_ids == {"primary": 10, "residential": 11}


# Turns saving on, runs the work of the plain functions with a fake session, and replaces get_road_type, so the
# tests below can check what the plain functions pass on
@pytest.fixture
def saving_on(monkeypatch):
    monkeypatch.setattr(config, "SAVE_RUNS", True)
    session = Mock(name="session")
    monkeypatch.setattr(save_run, "run_in_database", lambda work: asyncio.run(work(session)))
    monkeypatch.setattr(save_run, "get_road_type", AsyncMock(return_value=(3, {"primary": 10})))
    return session


# Checks that save_split saves the split of the road_type attribute and returns its split_id
def test_save_split_when_saving_is_on(saving_on, monkeypatch, graph_and_masks):
    graph, masks = graph_and_masks
    find_or_create_split = AsyncMock(return_value=5)
    monkeypatch.setattr(save_run, "find_or_create_split", find_or_create_split)

    assert save_run.save_split(graph, masks) == 5
    find_or_create_split.assert_awaited_once_with(saving_on, 3, save_run.split_method(),
                                                  {11: "train", 12: "train", 20: "val"})


# Checks that start_run saves a new run and returns its run_id
def test_start_run_when_saving_is_on(saving_on, monkeypatch):
    create_run = AsyncMock(return_value=8)
    monkeypatch.setattr(save_run, "create_run", create_run)

    assert save_run.start_run("GraphSAGE", 0, 5, {"dropout": 0.2}) == 8
    create_run.assert_awaited_once_with(saving_on, 3, 5, "GraphSAGE", 0, {"dropout": 0.2})


# Checks that finish_run saves the predictions of every database id, with the class ids from the database
def test_finish_run_when_saving_is_on(saving_on, monkeypatch, graph_and_masks):
    graph, _ = graph_and_masks
    save_results = AsyncMock()
    monkeypatch.setattr(save_run, "save_results", save_results)
    results = {"val": {"macro_f1": 0.5}}
    history = [{"epoch": 1, "train_loss": 1.0, "val_macro_f1": 0.5}]

    # Every segment is predicted as "primary", the only road type in the fake class ids
    primary = ROAD_CLASSES.index("primary")
    save_run.finish_run(8, graph, torch.tensor([primary, primary, primary]), results, history, best_epoch=1)

    save_results.assert_awaited_once_with(saving_on, 8, {"primary": 10}, [11, 12, 20, 30], [10, 10, 10, 10],
                                          results, history, 1)


# Checks that fail_run marks the run as failed
def test_fail_run_when_saving_is_on(saving_on, monkeypatch):
    fail_run = AsyncMock()
    monkeypatch.setattr(ModelRunRepository, "fail_run", fail_run)

    save_run.fail_run(8)

    fail_run.assert_awaited_once_with(8)


# Replaces the SplitRepository functions find_or_create_split uses. Two splits are saved already, and split 2 has
# the assignments {1: "train", 2: "val"}.
@pytest.fixture
def saved_splits(monkeypatch):
    partitions = {1: {"train": [1], "val": [2], "test": [3]}, 2: {"train": [1], "val": [2]}}
    create_split = AsyncMock(return_value=SimpleNamespace(split_id=9))
    monkeypatch.setattr(SplitRepository, "get_all",
                        AsyncMock(return_value=[SimpleNamespace(split_id=1), SimpleNamespace(split_id=2)]))
    monkeypatch.setattr(SplitRepository, "get_partitions", AsyncMock(side_effect=lambda split_id: partitions[split_id]))
    monkeypatch.setattr(SplitRepository, "create_split", create_split)
    return create_split


# Checks that a split with exactly the same assignments is found again instead of saved twice
def test_find_or_create_split_reuses_the_same_split(saved_splits):
    split_id = asyncio.run(save_run.find_or_create_split(Mock(), 3, "random", {1: "train", 2: "val"}))

    assert split_id == 2
    saved_splits.assert_not_awaited()


# Checks that a new split is saved when no saved split has the same assignments
def test_find_or_create_split_saves_a_new_split(saved_splits):
    split_id = asyncio.run(save_run.find_or_create_split(Mock(), 3, "random", {1: "val", 2: "train"}))

    assert split_id == 9
    saved_splits.assert_awaited_once_with("random", {1: "val", 2: "train"}, 3)


# Checks that a run is saved with the feature set of the models and the current label rule
def test_create_run_saves_a_running_run(monkeypatch):
    get_or_create = AsyncMock(return_value=SimpleNamespace(feature_set_id=4))
    start_run = AsyncMock(return_value=SimpleNamespace(run_id=8))
    monkeypatch.setattr(FeatureSetRepository, "get_or_create", get_or_create)
    monkeypatch.setattr(ModelRunRepository, "start_run", start_run)

    run_id = asyncio.run(save_run.create_run(Mock(), 3, 5, "GraphSAGE", 0, {"dropout": 0.2}))

    assert run_id == 8
    get_or_create.assert_awaited_once_with(save_run.FEATURE_SET_NAME, save_run.FEATURE_SET_VERSION,
                                           save_run.FEATURE_NAMES)
    start_run.assert_awaited_once_with(3, LABEL_RULE_VERSION, 5, 4, "GraphSAGE", 0, {"dropout": 0.2})


# Replaces every repository function save_results uses, and returns them so a test can see how they were called.
# The saved run has the settings {"dropout": 0.2}.
@pytest.fixture
def results_repositories(monkeypatch):
    repositories = {
        "run": SimpleNamespace(hyperparameters={"dropout": 0.2}),
        "get": AsyncMock(),
        "finish_run": AsyncMock(),
        "create_epoch": AsyncMock(),
        "save_metrics": AsyncMock(),
        "save_predictions": AsyncMock(),
    }
    repositories["get"].return_value = repositories["run"]
    monkeypatch.setattr(ModelRunRepository, "get", repositories["get"])
    monkeypatch.setattr(ModelRunRepository, "finish_run", repositories["finish_run"])
    monkeypatch.setattr(EpochRepository, "create", repositories["create_epoch"])
    monkeypatch.setattr(MetricRepository, "save_metrics", repositories["save_metrics"])
    monkeypatch.setattr(PredictionRepository, "save_predictions", repositories["save_predictions"])
    return repositories


# Checks a whole run: the best epoch is added to the settings, and the training curve, the scores and the
# predictions are saved before the run is marked as finished
def test_save_results_saves_everything(results_repositories):
    history = [{"epoch": 1, "train_loss": 1.5, "val_macro_f1": None},
               {"epoch": 2, "train_loss": 1.0, "val_macro_f1": 0.5}]
    scores = {"precision": 0.4, "recall": 0.5, "f1": 0.6}
    results = {"val": {"macro_f1": 0.5, "accuracy": 0.6, "grouped_macro_f1": 0.7, "per_class": {"primary": scores}}}

    asyncio.run(save_run.save_results(Mock(), 8, {"primary": 10}, [11, 12], [10, 10], results, history, best_epoch=2))

    assert results_repositories["run"].hyperparameters == {"dropout": 0.2, "best_epoch": 2}
    assert [call.kwargs["epoch"] for call in results_repositories["create_epoch"].await_args_list] == [1, 2]
    # The overall scores, the scores of primary (with its class_id) and the macro-F1 over the coarse categories
    assert [call.args for call in results_repositories["save_metrics"].await_args_list] == [
        (8, Partition.VAL, MetricLevel.FINE, {"macro_f1": 0.5, "accuracy": 0.6}),
        (8, Partition.VAL, MetricLevel.FINE, {"precision": 0.4, "recall": 0.5, "f1": 0.6}),
        (8, Partition.VAL, MetricLevel.COARSE, {"macro_f1": 0.7}),
    ]
    assert results_repositories["save_metrics"].await_args_list[1].kwargs == {"class_id": 10}
    results_repositories["save_predictions"].assert_awaited_once_with(8, [11, 12], [10, 10])
    results_repositories["finish_run"].assert_awaited_once_with(8)


# Checks that a run without a best epoch, a training curve or grouped scores is still saved and finished
def test_save_results_without_the_optional_parts(results_repositories):
    results = {"test": {"macro_f1": 0.5, "accuracy": 0.6, "per_class": {}}}

    asyncio.run(save_run.save_results(Mock(), 8, {}, [11], [10], results, history=None, best_epoch=None))

    results_repositories["get"].assert_not_awaited()
    results_repositories["create_epoch"].assert_not_awaited()
    results_repositories["save_metrics"].assert_awaited_once_with(8, Partition.TEST, MetricLevel.FINE,
                                                                  {"macro_f1": 0.5, "accuracy": 0.6})
    results_repositories["finish_run"].assert_awaited_once_with(8)
