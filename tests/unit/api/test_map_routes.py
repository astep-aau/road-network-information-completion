"""Tests for the map routes that do not need a database (the repositories are mocked)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api.routes import map as map_routes
from src.db.repositories import AttributeRepository, SegmentRepository

# One segment as the repository returns it (a GeoJSON feature)
FEATURE = {"type": "Feature", "geometry": None, "properties": {"segment_id": 1, "name": None, "label": None}}


# All map routes need the road_type attribute, so they all answer 404 without it
@pytest.mark.parametrize("url", [
    "/map/road-types",
    "/map/missing",
    "/map/segments?min_lon=116.3&min_lat=39.9&max_lon=116.4&max_lat=40.0",
])
async def test_map_route_without_road_type_returns_404(client, fake_session, monkeypatch, url):
    """Every map route answers 404 when the road_type attribute is missing."""
    # Arrange: the database has no attribute called road_type
    monkeypatch.setattr(AttributeRepository, "get_by_name", AsyncMock(return_value=None))

    # Act
    response = await client.get(url)

    # Assert
    assert response.status_code == 404
    assert response.json() == {"detail": "The attribute road_type does not exist"}


async def test_segments_without_box_returns_422(client, fake_session):
    """/map/segments without the box coordinates is rejected."""
    # min_lon, min_lat, max_lon and max_lat are required, so FastAPI answers 422 before the route runs
    response = await client.get("/map/segments")
    assert response.status_code == 422


@pytest.fixture
def road_type(monkeypatch):
    """Arrange for the tests below: the database has the road_type attribute (with attribute_id 3)"""
    monkeypatch.setattr(AttributeRepository, "get_by_name", AsyncMock(return_value=SimpleNamespace(attribute_id=3)))


async def test_road_types_lists_the_classes(client, fake_session, monkeypatch, road_type):
    """/map/road-types returns the road types of the road_type attribute, with their category."""
    classes = [
        SimpleNamespace(class_id=1, name="primary", category="main_roads"),
        SimpleNamespace(class_id=2, name="residential", category="minor_roads"),
    ]
    get_classes = AsyncMock(return_value=classes)
    monkeypatch.setattr(AttributeRepository, "get_classes", get_classes)

    response = await client.get("/map/road-types")

    assert response.status_code == 200
    assert response.json() == [
        {"class_id": 1, "name": "primary", "category": "main_roads"},
        {"class_id": 2, "name": "residential", "category": "minor_roads"},
    ]
    # the classes of the road_type attribute are asked for
    get_classes.assert_awaited_once_with(3)


async def test_missing_returns_only_missing_segments(client, fake_session, monkeypatch, road_type):
    """/map/missing asks the repository for the segments without a road type, with the predictions of the given run."""
    get_map_features = AsyncMock(return_value=[FEATURE])
    monkeypatch.setattr(SegmentRepository, "get_map_features", get_map_features)

    response = await client.get("/map/missing?run_id=7")

    assert response.status_code == 200
    assert response.json() == {"type": "FeatureCollection", "features": [FEATURE]}
    assert get_map_features.await_args.kwargs["only_missing"] is True
    assert get_map_features.await_args.kwargs["run_id"] == 7


async def test_segments_returns_the_segments_in_the_box(client, fake_session, monkeypatch, road_type):
    """/map/segments passes the box to the repository and returns the segments as a GeoJSON FeatureCollection."""
    get_map_features = AsyncMock(return_value=[FEATURE])
    monkeypatch.setattr(SegmentRepository, "get_map_features", get_map_features)

    response = await client.get("/map/segments?min_lon=116.3&min_lat=39.9&max_lon=116.4&max_lat=40.0")

    assert response.status_code == 200
    assert response.json() == {"type": "FeatureCollection", "features": [FEATURE], "truncated": False}
    assert get_map_features.await_args.kwargs["bbox"] == (116.3, 39.9, 116.4, 40.0)


async def test_segments_says_when_the_answer_is_cut_off(client, fake_session, monkeypatch, road_type):
    """truncated is True when the answer hit MAX_SEGMENTS, so the frontend knows there may be more segments."""
    # With at most 1 segment per answer, getting 1 segment back means there could be more
    monkeypatch.setattr(map_routes, "MAX_SEGMENTS", 1)
    monkeypatch.setattr(SegmentRepository, "get_map_features", AsyncMock(return_value=[FEATURE]))

    response = await client.get("/map/segments?min_lon=116.3&min_lat=39.9&max_lon=116.4&max_lat=40.0")

    assert response.json()["truncated"] is True
