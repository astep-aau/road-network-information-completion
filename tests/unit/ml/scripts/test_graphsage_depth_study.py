"""Regression tests for the GraphSAGE depth study without database access or real model training."""

"""Imports"""
import csv
import pytest
import torch
from src.ml import config
from src.ml.scripts import graphsage_depth_study as study_module
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.models.graphsage import graphsage_config as sage_config


def test_graphsage_depth_study(monkeypatch, tmp_path):
    """Verify that the deeper architecture is evaluated using both feature representations."""

    # Use temporary settings and a temporary directory to avoid overwriting real experimental results.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "TRAIN_SHARE", 0.6)
    monkeypatch.setattr(config, "VAL_SHARE", 0.2)
    monkeypatch.setattr(config, "STRATEGY", "random")
    monkeypatch.setattr(config, "SPLIT_SEED", 42)
    monkeypatch.setattr(config, "EPOCHS", 2)
    monkeypatch.setattr(config, "MODEL_SEEDS", [0, 1])
    monkeypatch.setattr(config, "CLASS_WEIGHT_POWER", 0.0)

    # Verify that the study overrides the default GraphSAGE configuration.
    monkeypatch.setattr(sage_config, "NUM_LAYERS", 2)
    monkeypatch.setattr(sage_config, "SEPARATE_COVERAGE", False)

    # Create 160 labelled segments with all eight road types, plus one segment without a usable label.
    # Each road type has 12 training, 4 validation and 4 test segments.
    y = torch.cat([torch.arange(8).repeat(20), torch.tensor([-1])])

    train_mask = torch.tensor([True] * 96 + [False] * 65)
    val_mask = torch.tensor([False] * 96 + [True] * 32 + [False] * 33)
    test_mask = torch.tensor([False] * 128 + [True] * 32 + [False])

    # Create an artificial graph with ten initial features per segment.
    graph = {
        "x": torch.zeros((161, 10)),
        "y": y,
        "mask": y >= 0,
        "edge_index": torch.empty((2, 0), dtype = torch.long),
    }

    segments = list(range(161))

    # Record function calls to verify consistent experimental conditions.
    load_calls, split_calls, standardize_calls, weight_calls, train_calls = [], [], [], [], []

    # Replace database loading with artificial segments.
    def fake_load_segments():
        load_calls.append(True)
        return segments

    # Replace graph construction while recording the training mask used for standardization.
    class FakeRoadGraphBuilder:
        def __init__(self, loaded_segments):
            assert loaded_segments is segments

        def get_static_components(self):
            return graph

        def standardize_features(self, loaded_segments, training):
            assert loaded_segments is segments
            standardize_calls.append(training.clone())

    # Return the predetermined training, validation and test partitions.
    def fake_make_split_masks(used_graph, **kwargs):
        assert used_graph is graph
        split_calls.append(kwargs)

        return {
            "train": train_mask,
            "validation": val_mask,
            "test": test_mask,
        }

    # Record the labels used for class-weight calculation while preserving the real calculation.
    real_compute_class_weights = study_module.compute_class_weights

    def record_class_weights(train_labels, num_classes, power):
        weight_calls.append(train_labels.clone())
        return real_compute_class_weights(train_labels, num_classes, power)

    # Simulate training with predictable results instead of training an actual GraphSAGE model.
    def fake_train(feature_graph, training, validation, weights, labels, seed, *,
                   include_neighbour_labels, separate_coverage, num_layers):

        assert feature_graph is graph
        assert torch.equal(validation, val_mask)
        assert not (training & ~train_mask).any()
        assert torch.equal(training, standardize_calls[-1])
        assert torch.equal(weights, torch.ones(8))
        assert labels == list(range(8))
        assert include_neighbour_labels is True

        # Every training run must use the three-layer architecture.
        assert num_layers == 3

        # Record the training subset, model seed, feature representation and model depth.
        train_calls.append((training.clone(), seed, separate_coverage, num_layers))

        # Initially predict every labelled segment incorrectly.
        predictions = (y + 4) % 8

        # The original representation predicts validation segments correctly for seed 0 only.
        # The alternative representation predicts validation segments correctly for both seeds.
        if seed == 0 or separate_coverage:
            predictions[val_mask] = y[val_mask]

        return predictions, seed + 1

    # Replace database access, graph construction, dataset splitting and expensive model training.
    monkeypatch.setattr(study_module, "load_segments", fake_load_segments)
    monkeypatch.setattr(study_module, "RoadGraphBuilder", FakeRoadGraphBuilder)
    monkeypatch.setattr(study_module, "make_split_masks", fake_make_split_masks)
    monkeypatch.setattr(study_module, "compute_class_weights", record_class_weights)
    monkeypatch.setattr(study_module, "train_graphsage", fake_train)

    # Execute the real experimental script using the artificial data.
    study_module.run_graphsage_depth_study()

    # Verify that data loading and dataset splitting are performed only once.
    assert len(load_calls) == 1
    assert split_calls == [{
        "seed": 42,
        "strategy": "random",
        "train_share": 0.6,
        "val_share": 0.2,
    }]

    # Standardization and class weights are calculated once per label availability level.
    assert len(standardize_calls) == len(weight_calls) == 2

    # Two availability levels, two representations and two model seeds produce eight training runs.
    assert len(train_calls) == 8

    # Verify the training subset used at each label availability level.
    for index, expected_count in enumerate([96, 32]):
        training = standardize_calls[index]

        assert int(training.sum()) == expected_count
        assert torch.equal(weight_calls[index], y[training])

        # Verify that both representations and both seeds use exactly the same training subset.
        for representation_index, separate_coverage in enumerate([False, True]):
            for seed in [0, 1]:
                call_index = index * 4 + representation_index * 2 + seed
                used_mask, used_seed, used_coverage, used_layers = train_calls[call_index]

                assert torch.equal(used_mask, training)
                assert used_seed == seed
                assert used_coverage == separate_coverage
                assert used_layers == 3

    # Verify that the experimental results were saved to the expected CSV file.
    results_file = tmp_path / "artifacts" / "graphsage_depth_study.csv"

    assert results_file.exists()

    with results_file.open("r", newline = "", encoding = "utf-8") as input_file:
        rows = list(csv.DictReader(input_file))

    # Each combination of label availability and feature representation produces one result row.
    assert len(rows) == 4

    for index, row in enumerate(rows):
        separate_coverage = index % 2 == 1
        label_share = 0.6 if index < 2 else 0.2
        expected_count = 96 if index < 2 else 32

        # Verify the recorded experimental configuration.
        expected_representation = (
            "alternative_19_features" if separate_coverage else "original_18_features"
        )

        assert row["representation"] == expected_representation
        assert row["separate_coverage"] == str(separate_coverage)
        assert int(row["input_features"]) == (19 if separate_coverage else 18)
        assert int(row["num_layers"]) == 3
        assert float(row["requested_label_share"]) == label_share
        assert float(row["actual_label_share"]) == pytest.approx(label_share)
        assert int(row["known_labels"]) == expected_count
        assert int(row["labelled_segments"]) == 160
        assert int(row["validation_segments"]) == 32
        assert int(row["test_segments"]) == 32
        assert row["model_seeds"] == "0 1"
        assert row["best_epochs"] == "1 2"

        # Verify that the correct evaluation results are recorded for each representation.
        for metric in ["macro_f1", "accuracy", "grouped_macro_f1"]:
            if separate_coverage:
                assert float(row[f"{metric}_mean"]) == pytest.approx(1.0)
                assert float(row[f"{metric}_std"]) == pytest.approx(0.0)
                assert row[f"{metric}_by_seed"] == "1.0000 1.0000"
            else:
                assert float(row[f"{metric}_mean"]) == pytest.approx(0.5)
                assert float(row[f"{metric}_std"]) == pytest.approx(1 / (2 ** 0.5))
                assert row[f"{metric}_by_seed"] == "1.0000 0.0000"
                