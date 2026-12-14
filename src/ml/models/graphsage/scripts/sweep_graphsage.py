# Hyperparameter sweep: trains GraphSAGE with every combination of the values in SWEEP and prints which combination
# scored best on the validation set. Use this while tuning, instead of changing graphsage_config.py by hand between
# runs. Run it from the repo root: python -m src.ml.models.graphsage.scripts.sweep_graphsage
# Like the development run, it only scores on the VALIDATION set. The test set is never used here.
#
# How it searches: it tries every combination (a full grid search), so settings that only work well together are not
# missed. That makes the number of combinations the product of the number of values per setting (2 * 2 * 2 * 2 = 16
# below), each trained with every seed in SWEEP_SEEDS for config.EPOCHS epochs. Keep the value lists short.
#
# Every run trains for config.EPOCHS epochs, the same as the dev and final runs, so the results hold for the model
# that is actually used.

"""Imports"""
import contextlib
import csv
import io
import itertools
import os
from src.ml import config
from src.ml.class_weights import compute_class_weights
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.evaluation import evaluate, format_mean_std, summarize_runs
from src.ml.models.graphsage import graphsage_config as sage_config
from src.ml.models.graphsage.train_graphsage import prepare_data, train_graphsage

# The settings to sweep and the values to try for each. Every key must be the name of a setting in graphsage_config.py,
# or CLASS_WEIGHT_POWER, which is in src/ml/config.py (see _settings_module). Settings that are not listed keep their
# value.
# This is the follow-up to the sweep of 26 Nov 2026 (artifacts/graphsage_sweep.csv, see graphsage_config.py). That
# sweep found that every form of regularisation lowered the score and that the largest hidden size (512) won while
# still improving at epoch 500, so:
# - Hidden size adds 768. 1024 is left out to keep the sweep short and because it may not fit in the memory of an
#   8 GB GPU.
# - Dropout tries 0 next to 0.2, since 0.2 was the smallest value tried and won (0.2 > 0.4 > 0.6). 0.1 is left out to
#   keep the grid at 16 combinations: 0 and 0.2 already show whether dropout helps at all.
# - Learning rate drops 0.005 and 0.001 and adds 0.02, to see if faster learning helps within config.EPOCHS. 0.005 tied
#   with 0.01 (0.8752 vs 0.8762, within one standard deviation) while still improving at epoch 500 (best epochs 477 to
#   499), and 0.001 was clearly worse. Both were measured at hidden size 256.
# - WEIGHT_DECAY is no longer swept: 0 clearly beat 5e-4 and 5e-3, so it stays at 0.
# - CLASS_WEIGHT_POWER was tuned on an older GraphSAGE (0.5 beat 1), before the new features and group hiding. 1 is
#   left out, since it made GraphSAGE predict rare road types far too often (see src/ml/config.py).

# Model depth and neighbouring road-type representation remain fixed at
# the configuration selected during Sprint 5 unless additional values
# are explicitly included in the sweep.
SWEEP = {
    "WORKING_SPACE": [512, 768],
    "DROPOUT": [0.0, 0.2],
    "LEARNING_RATE": [0.01, 0.02],
    "CLASS_WEIGHT_POWER": [0.0, 0.5],
    "NUM_LAYERS": [sage_config.NUM_LAYERS],
    "SEPARATE_COVERAGE": [sage_config.SEPARATE_COVERAGE],
}

# The seeds each combination is trained with. Kept separate from config.MODEL_SEEDS, which is shared with the other
# models: the sweep needs several seeds to tell real differences from noise, also when the dev runs use only one.
SWEEP_SEEDS = [0, 1, 2]

# The table is also saved here, so the results are kept after the terminal is closed (artifacts/ is git-ignored).
# It is saved again after every combination, so the results so far are kept if the sweep is stopped early.
# A new name for each sweep, so the results of the earlier sweeps are not overwritten.
RESULTS_FILE = "artifacts/graphsage_sweep_3.csv"

def _settings_module(name):
    """The module a setting is in. CLASS_WEIGHT_POWER is in src/ml/config.py, because it is shared with the other
    models; every other setting is in graphsage_config.py."""
    return config if name == "CLASS_WEIGHT_POWER" else sage_config

def _train_combination(data, values):
    """Trains GraphSAGE with these settings once per seed in SWEEP_SEEDS and returns one result row:
    {"values": the setting values in the order of SWEEP, "summary": summarize_runs() result, "best_epochs": [...]}
    """
    graph, train_mask, val_mask, labels = data

    # train_graphsage reads the settings from graphsage_config when it is called, so changing them here changes the
    # model it trains
    for name, value in zip(SWEEP, values):
        setattr(_settings_module(name), name, value)

    # The class weights depend on CLASS_WEIGHT_POWER, so they are made again for every combination, from the training
    # labels only. This is fast compared to training.
    class_weights = compute_class_weights(graph["y"][train_mask], len(ROAD_CLASSES), config.CLASS_WEIGHT_POWER)

    results = []
    best_epochs = []
    for seed in SWEEP_SEEDS:
        # Hide the two lines per epoch that train_graphsage prints, so the sweep output stays readable
        with contextlib.redirect_stdout(io.StringIO()):
            predictions, best_epoch = train_graphsage(graph, train_mask, val_mask, class_weights, labels, seed)

        result = evaluate(graph["y"][val_mask], predictions[val_mask], labels)
        results.append(result)
        best_epochs.append(best_epoch)
        print(f"    Seed {seed}: best epoch {best_epoch}, validation macro-F1 {result['macro_f1']:.4f}")

    summary = summarize_runs(results)
    print(f"    Validation macro-F1: {format_mean_std(summary['macro_f1'])}")
    return {"values": values, "summary": summary, "best_epochs": best_epochs}

def _save_results(rows):
    """Saves every combination trained so far, best first, with mean and standard deviation in separate columns so it
    is easy to use in a spreadsheet
    """
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(list(SWEEP) + ["macro_f1_mean", "macro_f1_std", "accuracy_mean", "accuracy_std", "best_epochs"])
        for row in sorted(rows, key=lambda row: row["summary"]["macro_f1"]["mean"], reverse=True):
            summary = row["summary"]
            writer.writerow(list(row["values"])
                            + [summary["macro_f1"]["mean"], summary["macro_f1"]["std"],
                               summary["accuracy"]["mean"], summary["accuracy"]["std"],
                               " ".join(str(epoch) for epoch in row["best_epochs"])])

def _print_table(rows):
    """All combinations trained, best macro-F1 first. A combination is only really better than another if the
    difference is clearly bigger than their standard deviations.
    """
    rows = sorted(rows, key=lambda row: row["summary"]["macro_f1"]["mean"], reverse=True)
    headers = list(SWEEP) + ["macro-F1 (mean ± std)", "accuracy (mean ± std)", "best epochs"]
    table = [[str(value) for value in row["values"]]
             + [format_mean_std(row["summary"]["macro_f1"]), format_mean_std(row["summary"]["accuracy"]),
                ", ".join(str(epoch) for epoch in row["best_epochs"])]
             for row in rows]

    widths = [max(len(header), *(len(line[i]) for line in table)) for i, header in enumerate(headers)]
    print("  ".join(header.ljust(width) for header, width in zip(headers, widths)))
    for line in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)))


if __name__ == "__main__":
    # Check the names first, so a typo stops the sweep at once instead of silently training with the default value
    for name in SWEEP:
        if not hasattr(_settings_module(name), name):
            raise ValueError(f"{name} is not a setting in graphsage_config.py")

    names = list(SWEEP)
    # itertools.product gives every combination of the value lists, as tuples in the order of SWEEP
    combinations = list(itertools.product(*SWEEP.values()))
    print(f"Sweeping {', '.join(names)}: {len(combinations)} combinations, {len(SWEEP_SEEDS)} seeds and "
          f"{config.EPOCHS} epochs per run, {len(combinations) * len(SWEEP_SEEDS)} training runs")

    # The data is the same for every combination and seed, so it is prepared once.
    # The first _ is the test mask. It is not given a name, because it must not be used during tuning. The second _ is
    # the class weights, which _train_combination makes again for every combination.
    graph, train_mask, val_mask, _, _, labels = prepare_data()
    data = (graph, train_mask, val_mask, labels)

    # The original values, so the settings can be put back after the sweep
    original = {name: getattr(_settings_module(name), name) for name in names}

    # One result row per combination trained so far
    trained = []

    try:
        for number, values in enumerate(combinations, start=1):
            print()
            print(f"[{number}/{len(combinations)}] "
                  + ", ".join(f"{name} = {value}" for name, value in zip(names, values)))
            trained.append(_train_combination(data, values))
            _save_results(trained)
    finally:
        # Put the original settings back, also if the sweep was stopped with Ctrl+C or crashed
        for name, value in original.items():
            setattr(_settings_module(name), name, value)

    best = max(trained, key=lambda row: row["summary"]["macro_f1"]["mean"])

    print()
    print(f"All combinations trained ({len(trained)}, {len(SWEEP_SEEDS)} seeds each, validation set, best first):")
    _print_table(trained)
    print("Best epochs close to config.EPOCHS mean the model was still improving when training stopped.")
    print()
    print("Best settings found (put these in graphsage_config.py, and CLASS_WEIGHT_POWER in src/ml/config.py):")
    for name, value in zip(names, best["values"]):
        print(f"  {name} = {value}")
    print(f"Saved to {RESULTS_FILE}")
