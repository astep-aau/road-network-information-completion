"""Fills the database with the road type classes and a label for every segment.

Run it once on every new database, from the repo root:
    python -m src.db.scripts.create_road_type_labels

It is safe to run more than once. Existing classes are kept, and the labels of the current
LABEL_RULE_VERSION are deleted and saved again.

The ML code trains on these labels (src/ml/data/database_loader.py reads them).
The rule that decides each label is in src/db/road_type_labels.py.
"""

import asyncio

from src.db.engine import engine, session_scope
from src.db.repositories import AttributeRepository, LabelRepository, SegmentRepository
from src.db.road_type_labels import LABEL_RULE_DESCRIPTION, LABEL_RULE_VERSION, ROAD_CLASSES, road_type_from_tag


async def create_road_type_labels():
    """Adds the missing road type classes, makes sure the label rule exists, and saves a label for every segment
    whose highway tag has a road type. All in one session, so it is saved completely or not at all."""
    async with session_scope() as session:
        attributes = AttributeRepository(session)
        label_repo = LabelRepository(session)

        # The road_type attribute is made by the migrations in the data repo
        road_type = await attributes.get_by_name("road_type")
        if road_type is None:
            raise RuntimeError("The attribute road_type does not exist. Run the migrations in the data repo first.")

        # Add the classes that are missing. The database picks the class ids, so we keep a {name: class_id} dict.
        existing = await attributes.get_classes(road_type.attribute_id)
        class_ids = {}
        for road_class in existing:
            class_ids[road_class.name] = road_class.class_id
        for name, category in ROAD_CLASSES.items():
            if name not in class_ids:
                new_class = await attributes.add_class(road_type.attribute_id, name, category)
                class_ids[name] = new_class.class_id
        print(f"Road type classes: {class_ids}")

        await label_repo.get_or_create_rule(road_type.attribute_id, LABEL_RULE_VERSION, LABEL_RULE_DESCRIPTION)

        # Find the label of every segment
        highway_tags = await SegmentRepository(session).get_highway_tags()
        labels = {}
        for segment_id, highway in highway_tags.items():
            road_type_name = road_type_from_tag(highway)
            if road_type_name is not None:
                labels[segment_id] = class_ids[road_type_name]

        unlabelled = len(highway_tags) - len(labels)
        print(f"Saving {len(labels)} labels ({unlabelled} of {len(highway_tags)} segments have no label)")
        await label_repo.save_labels(road_type.attribute_id, LABEL_RULE_VERSION, labels)

    print("Done")


async def main():
    """Runs the script and always closes the database connections at the end."""
    try:
        await create_road_type_labels()
    finally:
        # close the database connections before the script ends, also if it failed
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
