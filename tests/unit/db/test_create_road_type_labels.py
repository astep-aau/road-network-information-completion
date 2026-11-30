"""Tests for src/db/create_road_type_labels.py that do not need a database (the repositories are mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.db import create_road_type_labels as labels_script
from src.db.create_road_type_labels import LABEL_RULE_VERSION, ROAD_CLASSES, road_type_from_tag
from src.db.repositories import AttributeRepository, LabelRepository, SegmentRepository


def test_road_type_from_tag():
    assert road_type_from_tag("residential") == "residential"
    assert road_type_from_tag("primary_link") == "primary"  # link roads are merged
    assert road_type_from_tag("service") is None  # rare type
    assert road_type_from_tag("['residential', 'unclassified']") is None  # more than one tag
    assert road_type_from_tag(None) is None


@pytest.fixture
def repositories(fake_database, monkeypatch):
    """Replaces the repository functions the script uses. The database has the road_type attribute (id 3) with one
    class already (primary, id 10), and three segments."""
    fake_database(labels_script)
    # every new class gets the next id: 11, 12, ...
    new_ids = iter(range(11, 100))
    fakes = {
        "get_by_name": AsyncMock(return_value=SimpleNamespace(attribute_id=3)),
        "get_classes": AsyncMock(return_value=[SimpleNamespace(name="primary", class_id=10)]),
        "add_class": AsyncMock(side_effect=lambda attribute_id, name, category: SimpleNamespace(class_id=next(new_ids))),
        "get_or_create_rule": AsyncMock(),
        "get_highway_tags": AsyncMock(return_value={1: "primary_link", 2: "service", 3: "motorway"}),
        "save_labels": AsyncMock(),
    }
    for name in ("get_by_name", "get_classes", "add_class"):
        monkeypatch.setattr(AttributeRepository, name, fakes[name])
    monkeypatch.setattr(LabelRepository, "get_or_create_rule", fakes["get_or_create_rule"])
    monkeypatch.setattr(LabelRepository, "save_labels", fakes["save_labels"])
    monkeypatch.setattr(SegmentRepository, "get_highway_tags", fakes["get_highway_tags"])
    return fakes


async def test_only_missing_classes_are_added(repositories):
    await labels_script.create_road_type_labels()

    # primary is there already, so every other road type is added once
    added = [call.args[1] for call in repositories["add_class"].await_args_list]
    assert added == [name for name in ROAD_CLASSES if name != "primary"]


async def test_labels_follow_the_rule(repositories):
    await labels_script.create_road_type_labels()

    # primary_link becomes primary (10), service gets no label, motorway gets the first new class id (11)
    repositories["save_labels"].assert_awaited_once_with(3, LABEL_RULE_VERSION, {1: 10, 3: 11})
    repositories["get_or_create_rule"].assert_awaited_once_with(3, LABEL_RULE_VERSION,
                                                                labels_script.LABEL_RULE_DESCRIPTION)


async def test_without_road_type_attribute(repositories):
    repositories["get_by_name"].return_value = None

    with pytest.raises(RuntimeError, match="Run the migrations"):
        await labels_script.create_road_type_labels()
    repositories["save_labels"].assert_not_awaited()


async def test_main_closes_the_connections_after_an_error(fake_database, monkeypatch):
    _, engine = fake_database(labels_script)
    monkeypatch.setattr(labels_script, "create_road_type_labels", AsyncMock(side_effect=RuntimeError("failed")))

    with pytest.raises(RuntimeError):
        await labels_script.main()
    engine.dispose.assert_awaited_once()
