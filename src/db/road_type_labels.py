"""The rule for the road type labels. src/db/scripts/create_road_type_labels.py saves them in the database.

If you change the rule, use a new LABEL_RULE_VERSION instead of changing version 1.
"""

# Change the rule version to add a new labeling rule. Always increment by one
LABEL_RULE_VERSION = 1
LABEL_RULE_DESCRIPTION = "highway tag, link roads merged into parent type, other tags not labelled"

# The road types we label, each with its coarse category. This is the only list: ROAD_CLASSES in
# src/ml/data/road_graph_builder.py and ROAD_GROUPS in src/ml/evaluation.py are made from it.
# The position of a road type is its label number in the ML code (motorway = 0, trunk = 1, ...). Only add new road
# types at the end and never reorder, or the label numbers of saved runs no longer match.
ROAD_CLASSES = {
    "motorway": "highways",
    "trunk": "highways",
    "primary": "main_roads",
    "secondary": "main_roads",
    "tertiary": "main_roads",
    "unclassified": "main_roads",
    "residential": "minor_roads",
    "living_street": "minor_roads",
}

LINK_ROAD_MAPPINGS = {
    "motorway_link": "motorway",
    "trunk_link": "trunk",
    "primary_link": "primary",
    "secondary_link": "secondary",
    "tertiary_link": "tertiary",
}


def road_type_from_tag(highway):
    """Returns the road type for a highway tag, or None if the segment should not get a label."""
    if highway in LINK_ROAD_MAPPINGS:
        highway = LINK_ROAD_MAPPINGS[highway]
    if highway in ROAD_CLASSES:
        return highway
    return None
