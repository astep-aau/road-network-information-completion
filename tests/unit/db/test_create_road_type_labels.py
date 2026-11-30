"""Tests for src/db/create_road_type_labels.py that do not need a database."""

from src.db.create_road_type_labels import road_type_from_tag


def test_road_type_from_tag():
    assert road_type_from_tag("residential") == "residential"
    assert road_type_from_tag("primary_link") == "primary"  # link roads are merged
    assert road_type_from_tag("service") is None  # rare type
    assert road_type_from_tag("['residential', 'unclassified']") is None  # more than one tag
    assert road_type_from_tag(None) is None
