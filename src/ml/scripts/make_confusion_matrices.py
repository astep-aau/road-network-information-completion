# src/ml/scripts/make_confusion_matrices.py

"""
Makes a test set confusion matrix for each saved run, from the predictions in the database, and saves it as a picture
in artifacts/. Each row shows how the segments of one true road type were predicted, in percent of that road type.

It also prints the recall of every road type for every run, so the runs can be compared in one table.

Run with: python -m src.ml.scripts.make_confusion_matrices 150 151 152
"""

import asyncio
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # only save pictures, don't open a window
import matplotlib.pyplot as plt
import torch
from sqlalchemy import text

from src.db.engine import engine, session_scope
from src.ml.data.database_loader import load_segments
from src.ml.data.road_graph_builder import RoadGraphBuilder, ROAD_CLASSES
from src.ml.scripts.analyse_residential_confusion import SELECT_PREDICTIONS, SELECT_SPLIT

OUTPUT_FOLDER = Path("artifacts")

# The names shown on the axes, e.g. "living_street" -> "Living street"
NAMES = [name.replace("_", " ").capitalize() for name in ROAD_CLASSES]

SELECT_POWER = text("SELECT hyperparameters ->> 'class_weight_power' FROM attribute_prediction.model_run WHERE run_id = :run_id")


async def read_runs(run_ids):
    # returns {run_id: (predictions, split rows, class weight power)}
    runs = {}
    async with session_scope() as session:
        for run_id in run_ids:
            predictions = (await session.execute(SELECT_PREDICTIONS, {"run_id": run_id})).all()
            split = (await session.execute(SELECT_SPLIT, {"run_id": run_id})).all()
            power = (await session.execute(SELECT_POWER, {"run_id": run_id})).scalar()
            runs[run_id] = (predictions, split, power)
    await engine.dispose()
    return runs


def confusion_in_percent(graph, predictions, split):
    # Returns the confusion matrix of the test segments, with every row in percent of its true road type
    num_segments = len(graph.y)
    num_classes = len(ROAD_CLASSES)

    # A two-way road is two rows in the database but one segment in the graph, so it is only counted once
    predicted = torch.full((num_segments,), -1, dtype=torch.long)
    for segment_id, name in predictions:
        predicted[graph.edge_to_segment[segment_id]] = ROAD_CLASSES.index(name)

    test_mask = torch.zeros(num_segments, dtype=torch.bool)
    for segment_id, partition in split:
        if partition == "test":
            test_mask[graph.edge_to_segment[segment_id]] = True

    counts = torch.zeros(num_classes, num_classes)
    for true, pred in zip(graph.y[test_mask].tolist(), predicted[test_mask].tolist()):
        counts[true][pred] = counts[true][pred] + 1

    return 100 * counts / counts.sum(dim=1, keepdim=True).clamp(min=1)


def save_picture(matrix, title, file):
    # Draws the matrix in the same style as the confusion matrices in the report
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)

    ax.set_xticks(range(len(NAMES)))
    ax.set_xticklabels(NAMES, rotation=40, ha="right")
    ax.set_yticks(range(len(NAMES)))
    ax.set_yticklabels(NAMES)
    ax.set_xlabel("Predicted road type")
    ax.set_ylabel("True road type")
    ax.set_title(title)

    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            value = matrix[i][j].item()
            # white bold text on the dark diagonal, black text everywhere else
            if i == j:
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white", fontweight="bold")
            else:
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="black")

    bar = fig.colorbar(image, ax=ax)
    bar.set_label("Share of true class (%)")
    fig.tight_layout()
    fig.savefig(file, dpi=200)
    plt.close(fig)


def main(run_ids):
    graph = RoadGraphBuilder(load_segments())
    runs = asyncio.run(read_runs(run_ids))
    OUTPUT_FOLDER.mkdir(exist_ok=True)

    recalls = {}
    for run_id in run_ids:
        predictions, split, power = runs[run_id]
        matrix = confusion_in_percent(graph, predictions, split)
        file = OUTPUT_FOLDER / f"confusion_matrix_run_{run_id}.png"
        save_picture(matrix, f"GraphSAGE, class weight power {power} (run {run_id})", file)
        print(f"Saved {file}")
        # the diagonal is the recall of each road type
        recalls[run_id] = (power, matrix.diagonal())

    # One row per road type, one column per run
    print("\nTest recall per road type (%)")
    header = f"{'road type':<15}"
    for run_id in run_ids:
        header = header + f"{'run ' + str(run_id) + ' (' + str(recalls[run_id][0]) + ')':>18}"
    print(header)
    for c in range(len(ROAD_CLASSES)):
        row = f"{ROAD_CLASSES[c]:<15}"
        for run_id in run_ids:
            row = row + f"{recalls[run_id][1][c].item():>18.1f}"
        print(row)


if __name__ == "__main__":
    main([int(run_id) for run_id in sys.argv[1:]])
