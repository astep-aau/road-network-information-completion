"""Tests for SegmentRepository.get_map_features in src/db/repositories/labels.py, without a database (the session is
mocked). The query itself is tested against a real database through the map routes in tests/integration/api."""

from unittest.mock import AsyncMock, Mock

from src.db.repositories import SegmentRepository

GEOMETRY = '{"type": "LineString", "coordinates": [[116.3, 39.9], [116.4, 40.0]]}'


def session_returning(rows):
    """A fake session whose query gives back these rows."""
    session = AsyncMock()
    session.execute.return_value = Mock(all=Mock(return_value=rows))
    return session


async def test_map_features_without_run():
    """Every row becomes a GeoJSON feature with its id, name and label, and without a predicted road type."""
    session = session_returning([(1, "Main Street", GEOMETRY, "primary"), (2, None, GEOMETRY, None)])

    features = await SegmentRepository(session).get_map_features(attribute_id=3, label_rule_version=1)

    assert features == [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[116.3, 39.9], [116.4, 40.0]]},
         "properties": {"segment_id": 1, "name": "Main Street", "label": "primary"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[116.3, 39.9], [116.4, 40.0]]},
         "properties": {"segment_id": 2, "name": None, "label": None}},
    ]


async def test_map_features_with_run_box_and_only_missing():
    """With run_id, the box and only_missing: the feature also gets the predicted road type, and the query only
    asks for the segments in the box without a label."""
    # with run_id every row has a fifth column: the predicted class
    session = session_returning([(2, None, GEOMETRY, None, "residential")])

    features = await SegmentRepository(session).get_map_features(
        attribute_id=3, label_rule_version=1, run_id=7, bbox=(116.3, 39.9, 116.4, 40.0), only_missing=True)

    assert features[0]["properties"] == {"segment_id": 2, "name": None, "label": None, "predicted": "residential"}
    # the query asks for the box and only the segments without a label
    query = str(session.execute.await_args.args[0])
    assert "ST_Intersects" in query
    assert "segment_label.segment_id IS NULL" in query
