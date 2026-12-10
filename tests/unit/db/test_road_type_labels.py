"""Tests for the label rule in src/db/road_type_labels.py."""

from src.db.road_type_labels import ROAD_CLASSES, road_type_from_tag


def test_road_type_from_tag():
    """The rule that turns an OpenStreetMap highway tag into one of our road types, or None."""
    assert road_type_from_tag("residential") == "residential"
    assert road_type_from_tag("primary_link") == "primary"  # link roads are merged
    assert road_type_from_tag("service") is None  # rare type
    assert road_type_from_tag("['residential', 'unclassified']") is None  # more than one tag
    assert road_type_from_tag(None) is None


def test_road_type_order_does_not_change():
    """The position is the label number in the ML code, so reordering would mix up the labels of saved runs."""
    # If you add a road type, add it at the end here too.
    assert list(ROAD_CLASSES) == ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                                  "residential", "living_street"]
