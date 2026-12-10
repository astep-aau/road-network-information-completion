# src/ml/scripts/analyse_residential_confusion.py

"""
Looks at why unclassified and living street roads are often predicted as residential.
Uses the saved predictions and split of one run, so nothing is trained again.

It prints three tables:
1. Class imbalance: how many training segments each road type has, and its recall on the test set.
2. Neighbour labels: for each road type, the average share of neighbours with the same type and with residential.
3. Correct vs. wrong: for unclassified and living street, the neighbour shares of the segments that were
   predicted correctly, compared with the ones that were predicted as residential.

Run with: python -m src.ml.scripts.analyse_residential_confusion [run_id]
"""

import asyncio
import sys

import torch
from sqlalchemy import text

from src.db.engine import engine, session_scope
from src.ml.data.database_loader import load_segments
from src.ml.data.road_graph_builder import RoadGraphBuilder, ROAD_CLASSES, neighbour_label_shares

# The run to look at if no run id is given on the command line
RUN_ID = 140

# The road types the analysis is about
RESIDENTIAL = ROAD_CLASSES.index("residential")
CONFUSED_TYPES = ["unclassified", "living_street"]

# The predictions of the run, with the road type name instead of the class id
SELECT_PREDICTIONS = text("""
    SELECT p.segment_id, c.name
    FROM attribute_prediction.prediction p
    JOIN attribute_prediction.attribute_class c ON c.class_id = p.predicted_class_id
    WHERE p.run_id = :run_id
""")

# Which split (train, validation or test) each segment was in for the run
SELECT_SPLIT = text("""
    SELECT a.segment_id, a.partition
    FROM attribute_prediction.split_assignment a
    JOIN attribute_prediction.model_run r ON r.split_id = a.split_id
    WHERE r.run_id = :run_id
""")


async def read_run(run_id):
    # returns the predictions and the split of the run as two lists of (segment_id, value) rows
    async with session_scope() as session:
        predictions = (await session.execute(SELECT_PREDICTIONS, {"run_id": run_id})).all()
        split = (await session.execute(SELECT_SPLIT, {"run_id": run_id})).all()
    await engine.dispose()
    return predictions, split


def average(values):
    # mean of a tensor, or 0 if it is empty
    if len(values) == 0:
        return 0.0
    return values.float().mean().item()


def main(run_id):
    segments = load_segments()
    graph = RoadGraphBuilder(segments)
    num_segments = len(segments)
    y = graph.y

    predictions, split = asyncio.run(read_run(run_id))
    print(f"Loaded {len(predictions)} predictions and {len(split)} split rows for run {run_id}.")

    # A two-way road is one segment in the graph but two rows in the database (one per direction).
    # edge_to_segment finds the graph segment of each row, so both rows end up on the same segment.
    predicted = torch.full((num_segments,), -1, dtype=torch.long)
    for segment_id, name in predictions:
        predicted[graph.edge_to_segment[segment_id]] = ROAD_CLASSES.index(name)

    train_mask = torch.zeros(num_segments, dtype=torch.bool)
    test_mask = torch.zeros(num_segments, dtype=torch.bool)
    for segment_id, partition in split:
        index = graph.edge_to_segment[segment_id]
        if partition == "train":
            train_mask[index] = True
        elif partition == "test":
            test_mask[index] = True

    # The neighbour label shares the model saw when it made its predictions (only training labels are known)
    shares = neighbour_label_shares(graph.edge_index, y, train_mask, len(ROAD_CLASSES))

    # Table 1: class imbalance
    print("\n1. Class imbalance (training segments and test recall)")
    print(f"{'road type':<15}{'train':>8}{'share':>8}{'recall':>8}  most common mistake")
    total_train = train_mask.sum().item()
    for c in range(len(ROAD_CLASSES)):
        is_class = test_mask & (y == c)
        train_count = (train_mask & (y == c)).sum().item()
        recall = average(predicted[is_class] == c)

        # The road type this class is most often wrongly predicted as
        wrong = predicted[is_class & (predicted != c)]
        mistake = "-"
        if len(wrong) > 0:
            most_common = torch.bincount(wrong, minlength=len(ROAD_CLASSES)).argmax().item()
            mistake = f"{ROAD_CLASSES[most_common]} ({len(wrong[wrong == most_common]) / is_class.sum().item():.1%})"

        print(f"{ROAD_CLASSES[c]:<15}{train_count:>8}{train_count / total_train:>8.1%}{recall:>8.1%}  {mistake}")

    # Table 2: neighbour labels per road type (test segments)
    print("\n2. Neighbour labels per road type (test segments, average share of neighbours)")
    print(f"{'road type':<15}{'same type':>11}{'residential':>13}{'no known':>10}")
    for c in range(len(ROAD_CLASSES)):
        rows = shares[test_mask & (y == c)]
        no_known = average(rows.sum(dim=1) == 0)
        print(f"{ROAD_CLASSES[c]:<15}{average(rows[:, c]):>11.1%}{average(rows[:, RESIDENTIAL]):>13.1%}{no_known:>10.1%}")

    # Table 3: correct vs. predicted as residential
    print("\n3. Correct vs. predicted as residential (test segments, average share of neighbours)")
    print(f"{'road type':<15}{'prediction':<14}{'count':>7}{'same type':>11}{'residential':>13}")
    for name in CONFUSED_TYPES:
        c = ROAD_CLASSES.index(name)
        is_class = test_mask & (y == c)
        groups = [("correct", is_class & (predicted == c)),
                  ("residential", is_class & (predicted == RESIDENTIAL))]
        for label, group in groups:
            rows = shares[group]
            print(f"{name:<15}{label:<14}{len(rows):>7}{average(rows[:, c]):>11.1%}{average(rows[:, RESIDENTIAL]):>13.1%}")


if __name__ == "__main__":
    # e.g. "python -m src.ml.scripts.analyse_residential_confusion 152" looks at run 152
    if len(sys.argv) > 1:
        main(int(sys.argv[1]))
    else:
        main(RUN_ID)
