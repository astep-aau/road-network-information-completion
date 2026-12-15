# Tests for sweep_graphsage.py, without real data or training. The sweep's main part is under
# if __name__ == "__main__", so it is run with runpy, as if started from the command line. runpy runs the file again
# from the top, so SWEEP, SWEEP_SEEDS and RESULTS_FILE always have their values from the file: the tests change the
# working folder instead, so the results file is written to a temporary folder.

"""Imports"""
import csv
import itertools
import runpy
import sys
import pytest
import torch
import src.ml.models.graphsage.scripts.sweep_graphsage as sweep_module
import src.ml.models.graphsage.train_graphsage as train_module
from src.ml import config
from src.ml.class_weights import compute_class_weights
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.models.graphsage import graphsage_config as sage_config

SWEEP_MODULE = "src.ml.models.graphsage.scripts.sweep_graphsage"

# The tiny test graph is missing some road types, so evaluate() warns about it on every run. That warning is tested
# in tests/unit/ml/test_evaluation.py, so it is hidden here.
pytestmark = pytest.mark.filterwarnings("ignore:No segments of road type:UserWarning")


# 12 segments: 0-5 train, 6-8 validation, 9-11 test. The test segments have road type 7 only, so any use of them shows.
@pytest.fixture
def sweep_graph():
    graph = {
        "x": torch.ones((12, 2)),
        "y": torch.tensor([0, 0, 0, 1, 1, 1, 0, 1, 0, 7, 7, 7]),
        "mask": torch.ones(12, dtype=torch.bool),
    }
    train_mask = torch.tensor([True] * 6 + [False] * 6)
    val_mask = torch.tensor([False] * 6 + [True] * 3 + [False] * 3)
    test_mask = torch.tensor([False] * 9 + [True] * 3)
    return graph, train_mask, val_mask, test_mask, torch.ones(8), [0, 1, 7]


# The settings the sweep changes, so the tests can check they are put back afterwards
def current_settings():
    return {name: getattr(sweep_module._settings_module(name), name) for name in sweep_module.SWEEP}


# Runs the whole sweep with a stand-in for training that only predicts the validation set correctly when
# CLASS_WEIGHT_POWER is 0. Checks that the sweep:
# - only trains on the training mask and chooses on the validation mask, never the test mask
# - makes the class weights again for every CLASS_WEIGHT_POWER, from the training labels only
# - trains every combination in the grid once per seed in SWEEP_SEEDS, and never a combination twice
# - finds CLASS_WEIGHT_POWER 0 as the best value
# - saves every combination to the CSV, best first
# - records the selected model depth and neighbouring feature representation
# - puts the settings back afterwards
def test_sweep_finds_best_setting_and_saves_sorted_results(monkeypatch, tmp_path, capsys, sweep_graph):
    graph, train_mask, val_mask, test_mask, weights, labels = sweep_graph
    original = current_settings()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_module, "prepare_data",
                        lambda: (graph, train_mask, val_mask, test_mask, weights, labels))

    train_calls = []

    def fake_train(prepared_graph, training, validation, class_weights, used_labels, seed):
        assert prepared_graph is graph
        assert torch.equal(training, train_mask)
        assert torch.equal(validation, val_mask)
        assert torch.equal(class_weights, compute_class_weights(graph["y"][train_mask], len(ROAD_CLASSES),
                                                                config.CLASS_WEIGHT_POWER))
        assert used_labels == labels

        # The sweep sets the settings in their config modules before training, so train_graphsage reads them there
        train_calls.append((tuple(current_settings().values()), seed))

        predictions = torch.zeros_like(graph["y"])
        if config.CLASS_WEIGHT_POWER == 0.0:
            predictions[val_mask] = graph["y"][val_mask]
        return predictions, seed + 10

    monkeypatch.setattr(train_module, "train_graphsage", fake_train)

    # runpy warns when the module it runs is already imported (this file imports it above). Removing it from
    # sys.modules first avoids that, and monkeypatch puts it back after the test.
    monkeypatch.delitem(sys.modules, SWEEP_MODULE, raising=False)

    # Retrieve the settings from the executed module, since runpy reads the current
    # GraphSAGE configuration again when constructing the sweep.
    executed_module = runpy.run_module(SWEEP_MODULE, run_name="__main__")
    executed_sweep = executed_module["SWEEP"]

    # Every combination is trained with every sweep seed, in order, and no combination twice
    combinations = list(dict.fromkeys(values for values, _ in train_calls))
    assert len(train_calls) == len(combinations) * len(sweep_module.SWEEP_SEEDS)

    for values in combinations:
        assert [seed for trained, seed in train_calls if trained == values] == sweep_module.SWEEP_SEEDS

    # The grid search trains every combination of the values in SWEEP, in the order of itertools.product
    assert combinations == list(itertools.product(*executed_sweep.values()))

    # The settings are put back, so the sweep does not change later runs in the same Python session
    assert current_settings() == original

    output = capsys.readouterr().out
    assert "  CLASS_WEIGHT_POWER = 0.0" in output.split("Best settings found")[1]

    # The CSV has one row per combination, best first, with the best epochs of every seed
    with (tmp_path / sweep_module.RESULTS_FILE).open(newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == len(combinations)
    assert float(rows[0]["CLASS_WEIGHT_POWER"]) == 0.0

    means = [float(row["macro_f1_mean"]) for row in rows]
    assert means == sorted(means, reverse=True)

    assert rows[0]["best_epochs"] == " ".join(str(seed + 10) for seed in sweep_module.SWEEP_SEEDS)

    # Verify that every investigated hyperparameter combination is recorded correctly.
    # CSV values are strings, including Boolean settings such as separate coverage.
    recorded_combinations = {
        tuple(row[name] for name in executed_sweep)
        for row in rows
    }

    expected_combinations = {
        tuple(str(value) for value in values)
        for values in combinations
    }

    assert recorded_combinations == expected_combinations

    # Model depth and neighbouring feature representation remain fixed at
    # their configured values throughout the current hyperparameter sweep.
    assert executed_sweep["NUM_LAYERS"] == [original["NUM_LAYERS"]]
    assert executed_sweep["SEPARATE_COVERAGE"] == [original["SEPARATE_COVERAGE"]]

    for row in rows:
        assert int(row["NUM_LAYERS"]) == original["NUM_LAYERS"]
        assert row["SEPARATE_COVERAGE"] == str(original["SEPARATE_COVERAGE"])


# Checks that the settings are put back also when training crashes halfway, so a failed sweep does not leave
# graphsage_config with the values of the combination it was trying
def test_sweep_restores_settings_when_training_fails(monkeypatch, tmp_path, sweep_graph):
    graph, train_mask, val_mask, test_mask, weights, labels = sweep_graph
    original = current_settings()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_module, "prepare_data",
                        lambda: (graph, train_mask, val_mask, test_mask, weights, labels))

    def fail_training(*args):
        raise RuntimeError("Training failed")

    monkeypatch.setattr(train_module, "train_graphsage", fail_training)

    # runpy warns when the module it runs is already imported (this file imports it above). Removing it from
    # sys.modules first avoids that, and monkeypatch puts it back after the test.
    monkeypatch.delitem(sys.modules, SWEEP_MODULE, raising=False)

    # Unlike the test above, the sweep must crash here, so run_module goes inside pytest.raises.
    # The line above only prepares and should not crash, so it stays outside.
    with pytest.raises(RuntimeError, match="Training failed"):
        runpy.run_module(SWEEP_MODULE, run_name="__main__")

    assert current_settings() == original
    assert not (tmp_path / sweep_module.RESULTS_FILE).exists()


# Checks that _train_combination sets the settings it is given before training, scores on the validation set and
# summarises over the seeds. This also verifies that model depth and neighbouring feature representation can be swept.
def test_train_combination_applies_settings_and_scores_validation(monkeypatch, sweep_graph):
    graph, train_mask, val_mask, _, _, _ = sweep_graph

    # Only the road types in the validation set, so correct predictions give a macro-F1 of exactly 1
    labels = [0, 1]

    monkeypatch.setattr(sweep_module, "SWEEP", {
        "DROPOUT": [0.3],
        "WORKING_SPACE": [7],
        "NUM_LAYERS": [3],
        "SEPARATE_COVERAGE": [True],
    })

    monkeypatch.setattr(sweep_module, "SWEEP_SEEDS", [4, 5])

    # monkeypatch puts these back after the test, even though _train_combination changes them.
    monkeypatch.setattr(sage_config, "DROPOUT", 0.1)
    monkeypatch.setattr(sage_config, "WORKING_SPACE", 5)

    # Use different initial settings to verify that the sweep can change
    # both the model architecture and the neighbouring feature representation.
    monkeypatch.setattr(sage_config, "NUM_LAYERS", 2)
    monkeypatch.setattr(sage_config, "SEPARATE_COVERAGE", False)

    seen = []

    def fake_train(prepared_graph, training, validation, class_weights, used_labels, seed):
        seen.append((
            sage_config.DROPOUT,
            sage_config.WORKING_SPACE,
            sage_config.NUM_LAYERS,
            sage_config.SEPARATE_COVERAGE,
            seed,
        ))

        predictions = torch.zeros_like(graph["y"])
        predictions[val_mask] = graph["y"][val_mask]

        return predictions, 1

    monkeypatch.setattr(sweep_module, "train_graphsage", fake_train)

    row = sweep_module._train_combination(
        (graph, train_mask, val_mask, labels),
        (0.3, 7, 3, True)
    )

    assert seen == [
        (0.3, 7, 3, True, 4),
        (0.3, 7, 3, True, 5),
    ]

    assert row["values"] == (0.3, 7, 3, True)
    assert row["best_epochs"] == [1, 1]
    assert row["summary"]["macro_f1"]["mean"] == 1.0
