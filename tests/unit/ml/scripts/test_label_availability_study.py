"""Regression tests for the label availability study without database access or real model training."""

import csv
import pytest
import torch
from src.ml import config
from src.ml.scripts import label_availability_study as study_module
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.models.graphsage import graphsage_config as sage_config

# Check that training subsets are stratified, reproducible, nested and restricted to the original training set.
def test_create_training_subset(monkeypatch):
    monkeypatch.setattr(config, "TRAIN_SHARE", 0.6)

    # Create three training classes with 12, 6 and 1 segments respectively.
    # The last four segments belong outside the original training set, including one unusable label.
    y = torch.tensor([0] * 12 + [1] * 6 + [2] + [0, 1, 2, -1])
    original_train_mask = torch.tensor([True] * 19 + [False] * 4)
    original_mask = original_train_mask.clone()

    # Define the expected number of retained segments independently of create_training_subset().
    expected_counts = {
        0.6: [12, 6, 1],
        0.4: [8, 4, 1],
        0.2: [4, 2, 1],
        0.1: [2, 1, 1],
        0.05: [1, 1, 1],
    }

    # Store the preceding training mask to verify that each smaller subset is contained within the larger one.
    previous_mask = original_train_mask

    for label_share, counts in expected_counts.items():
        # Construct the training subset twice using the same label share and random seed.
        subset = study_module.create_training_subset(y, original_train_mask, label_share, 42)
        repeated_subset = study_module.create_training_subset(y, original_train_mask, label_share, 42)

        # Verify that the returned mask retains its shape and Boolean data type.
        assert subset.shape == original_train_mask.shape
        assert subset.dtype == torch.bool

        # The same seed must produce the same selection of segments.
        assert torch.equal(subset, repeated_subset)

        # No selected segment may belong outside the original training set or the preceding larger subset.
        assert not (subset & ~original_train_mask).any()
        assert not (subset & ~previous_mask).any()

        # Verify the retained count of each class, including the rare class with only one segment.
        assert torch.bincount(y[subset], minlength = 3).tolist() == counts
        previous_mask = subset

    # Ensure that the original mask was not modified and the full-share case returns a separate tensor.
    assert torch.equal(original_train_mask, original_mask)

    full_subset = study_module.create_training_subset(y, original_train_mask, 0.6, 42)
    assert torch.equal(full_subset, original_mask)

    # Modify the returned mask to verify that it does not share its values with the original mask.
    full_subset[0] = False
    assert torch.equal(original_train_mask, original_mask)


# Check that invalid proportions of known labels are rejected.
@pytest.mark.parametrize("label_share", [-0.1, 0, 0.61])
def test_create_training_subset_rejects_invalid_share(monkeypatch, label_share):
    monkeypatch.setattr(config, "TRAIN_SHARE", 0.6)

    # Create two artificial segments, where only the first segment belongs to the training set.
    y = torch.tensor([0, 1])
    train_mask = torch.tensor([True, False])

    # pytest.raises() verifies that the function rejects shares outside the permitted range.
    with pytest.raises(ValueError, match = "Label share must be greater than 0"):
        study_module.create_training_subset(y, train_mask, label_share, 42)


# Check that only available training labels determine the validation subsets.
def test_create_evaluation_masks():
    # Segment 0 has a known label, segment 1 has a withheld label, and segment 6 has no usable label.
    # Validation segments 2, 3 and 4 are connected to these segments respectively; segment 5 is isolated.
    graph = {
        "y": torch.tensor([0, 1, 2, 3, 4, 5, -1]),
        "edge_index": torch.tensor([
            [0, 2, 1, 3, 6, 4, 0, 1],
            [2, 0, 3, 1, 4, 6, 1, 0],
        ]),
    }

    # Only segment 0 has an available training label, while segments 2-5 belong to validation.
    train_mask = torch.tensor([True, False, False, False, False, False, False])
    val_mask = torch.tensor([False, False, True, True, True, True, False])

    # Construct the three evaluation masks using the real neighbouring label feature calculation.
    masks = study_module.create_evaluation_masks(graph, train_mask, val_mask)

    # Segment 2 has a known neighbour, while segments 3, 4 and 5 have no known neighbouring labels.
    # Segment 1 also has a known neighbour but must not be evaluated because it is outside validation.
    assert torch.equal(masks["all"], val_mask)
    assert torch.equal(
        masks["with_known_neighbours"],
        torch.tensor([False, False, True, False, False, False, False]),
    )
    assert torch.equal(
        masks["without_known_neighbours"],
        torch.tensor([False, False, False, True, True, True, False]),
    )

    # The two subsets must be disjoint and together contain exactly the original validation set.
    assert not (masks["with_known_neighbours"] & masks["without_known_neighbours"]).any()
    assert torch.equal(
        masks["with_known_neighbours"] | masks["without_known_neighbours"],
        val_mask,
    )


# Check the complete experimental workflow, including empty evaluation subsets and CSV output.
@pytest.mark.parametrize("known_validation_count", [0, 16, 32])
def test_label_availability_study(known_validation_count, monkeypatch, tmp_path):
    # Use temporary settings and a temporary directory to avoid overwriting real experimental results.
    # monkeypatch restores the original settings and working directory after the test finishes.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "TRAIN_SHARE", 0.6)
    monkeypatch.setattr(config, "VAL_SHARE", 0.2)
    monkeypatch.setattr(config, "STRATEGY", "random")
    monkeypatch.setattr(config, "SPLIT_SEED", 42)
    monkeypatch.setattr(config, "EPOCHS", 2)
    monkeypatch.setattr(config, "MODEL_SEEDS", [0, 1])
    monkeypatch.setattr(config, "CLASS_WEIGHT_POWER", 0.0)

    # Verify that the study retains its original architecture and neighbouring
    # feature representation regardless of the current GraphSAGE configuration.
    monkeypatch.setattr(sage_config, "NUM_LAYERS", 3)
    monkeypatch.setattr(sage_config, "SEPARATE_COVERAGE", True)

    # Create 160 labelled segments with all eight road types, plus one segment without a usable label.
    # Each class has 12 training, 4 validation and 4 test segments.
    y = torch.cat([torch.arange(8).repeat(20), torch.tensor([-1])])
    train_mask = torch.tensor([True] * 96 + [False] * 65)
    val_mask = torch.tensor([False] * 96 + [True] * 32 + [False] * 33)
    test_mask = torch.tensor([False] * 128 + [True] * 32 + [False])

    # Connect the selected validation segments to every training segment of the same road type.
    # This guarantees a known neighbour even when only one training segment per class is retained.
    connections = []

    for target in range(96, 96 + known_validation_count):
        for source in range(target % 8, 96, 8):
            # Add the connection in both directions to represent an undirected road-network graph.
            connections.extend([(source, target), (target, source)])

    # Create an artificial graph with ten initial features per segment.
    # reshape(-1, 2) and T arrange the connections into the expected two-row edge_index tensor.
    # This also handles the case without connections, producing a tensor of shape (2, 0).
    graph = {
        "x": torch.zeros((161, 10)),
        "y": y,
        "mask": y >= 0,
        "edge_index": torch.tensor(connections, dtype = torch.long).reshape(-1, 2).T,
    }

    # Use artificial segment identifiers instead of loading Segment objects from the database.
    segments = list(range(161))

    # Save copies of the original partitions and experimental settings to detect unintended modifications.
    original_train_mask = train_mask.clone()
    original_val_mask = val_mask.clone()
    original_test_mask = test_mask.clone()
    original_settings = study_module.saved_settings()

    # Define the expected experimental settings independently of the study's configuration.
    # The study uses the current hyperparameters but retains the original architecture and feature representation.
    expected_settings = {
        **original_settings,
        "num_layers": 2,
        "separate_coverage": False,
    }

    # Record calls to verify that loading and splitting happen once,
    # while standardization and class weights use each reduced training mask.
    load_calls, split_calls, standardize_calls, weight_calls, train_calls = [], [], [], [], []

    # Replace database loading with a function that returns our artificial segments.
    def fake_load_segments():
        load_calls.append(True)
        return segments

    # Replace graph construction with an artificial graph, while recording the mask passed to standardize_features().
    class FakeRoadGraphBuilder:
        def __init__(self, loaded_segments):
            assert loaded_segments is segments

        def get_static_components(self):
            return graph

        def standardize_features(self, loaded_segments, training):
            assert loaded_segments is segments
            standardize_calls.append(training.clone())

    # Return the predetermined partitions and record the settings used to create the original split.
    # **kwargs collects the keyword arguments passed to make_split_masks().
    def fake_make_split_masks(used_graph, **kwargs):
        assert used_graph is graph
        split_calls.append(kwargs)

        return {
            "train": train_mask,
            "validation": val_mask,
            "test": test_mask,
        }

    # Store the original class-weight function before replacing it.
    # This lets us verify its inputs while still calculating the actual class weights.
    real_compute_class_weights = study_module.compute_class_weights

    def record_class_weights(train_labels, num_classes, power):
        weight_calls.append(train_labels.clone())

        assert num_classes == 8
        assert power == 0.0

        return real_compute_class_weights(train_labels, num_classes, power)

    # Simulate training with predictable predictions instead of executing the neural network.
    # Seed 0 correctly predicts only validation segments with known neighbours.
    # Seed 1 predicts every segment incorrectly.
    def fake_train(feature_graph, training, validation, weights, labels, seed, **kwargs):
        # Verify that every training run uses the complete graph and its ten initial features.
        assert feature_graph is graph
        assert feature_graph["x"].shape == (161, 10)

        # Verify that validation remains fixed and that training uses only the original training segments.
        assert torch.equal(validation, original_val_mask)
        assert not (training & ~original_train_mask).any()

        # Verify that standardization was performed using the same training mask passed to GraphSAGE.
        assert torch.equal(training, standardize_calls[-1])

        # Verify the expected class weights, evaluation labels, neighbouring label
        # configuration and original two-layer architecture.
        assert torch.equal(weights, torch.ones(8))
        assert labels == list(range(8))
        assert kwargs == {
            "include_neighbour_labels": True,
            "separate_coverage": False,
            "num_layers": 2,
        }

        # Verify that the global GraphSAGE configuration remains unchanged across all training runs.
        assert study_module.saved_settings() == original_settings

        # Record the training mask and model seed for comparison after the experiment finishes.
        train_calls.append((training.clone(), seed))

        # Create incorrect predictions by adding 4 to each road-type index.
        # The remainder operator (%) keeps the predicted indices within 0-7.
        predictions = (y + 4) % 8

        # For seed 0, correct only the predictions of validation segments with known neighbouring labels.
        if seed == 0:
            predictions[96:96 + known_validation_count] = y[96:96 + known_validation_count]

        # Return the artificial predictions and predictable best epochs of 1 and 2.
        return predictions, seed + 1

    # Replace external data access and expensive model training.
    # The study still uses the real subset selection, neighbouring label calculation and evaluation functions.
    monkeypatch.setattr(study_module, "load_segments", fake_load_segments)
    monkeypatch.setattr(study_module, "RoadGraphBuilder", FakeRoadGraphBuilder)
    monkeypatch.setattr(study_module, "make_split_masks", fake_make_split_masks)
    monkeypatch.setattr(study_module, "compute_class_weights", record_class_weights)
    monkeypatch.setattr(study_module, "train_graphsage", fake_train)

    # Execute the real experimental script using the artificial data and model predictions.
    study_module.run_label_availability_study()

    # Verify that data loading and dataset splitting are performed only once.
    assert len(load_calls) == 1
    assert split_calls == [{
        "seed": 42,
        "strategy": "random",
        "train_share": 0.6,
        "val_share": 0.2,
    }]

    # Verify that preprocessing is performed once per availability level,
    # and that each of the five availability levels is evaluated using both seeds.
    assert len(standardize_calls) == len(weight_calls) == 5
    assert len(train_calls) == 10

    # Define the expected label availability levels and training counts independently of the experimental script.
    expected_shares = [0.6, 0.4, 0.2, 0.1, 0.05]
    expected_counts = [96, 64, 32, 16, 8]

    for index, count in enumerate(expected_counts):
        training = standardize_calls[index]

        # Verify that standardization and class weights use the correct reduced training subset.
        assert int(training.sum()) == count
        assert torch.equal(weight_calls[index], y[training])

        # Each availability level must use the same training mask for both model seeds.
        # index * 2 + seed identifies the corresponding recorded training call.
        for seed in [0, 1]:
            used_mask, used_seed = train_calls[index * 2 + seed]

            assert torch.equal(used_mask, training)
            assert used_seed == seed

    # Ensure that the original dataset partitions and global GraphSAGE configuration were not modified.
    assert torch.equal(train_mask, original_train_mask)
    assert torch.equal(val_mask, original_val_mask)
    assert torch.equal(test_mask, original_test_mask)
    assert study_module.saved_settings() == original_settings

    # Read the generated CSV file using csv.DictReader().
    # DictReader() converts each CSV row into a dictionary with column names as keys.
    results_file = tmp_path / "artifacts" / "graphsage_label_availability_study.csv"

    with results_file.open(newline = "", encoding = "utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    # Each of the five label availability levels must produce three evaluation rows.
    assert len(rows) == 15

    # Define the expected evaluation subsets, their support and the scores achieved by seed 0.
    expected_subsets = [
        "all",
        "without_known_neighbours",
        "with_known_neighbours",
    ]

    expected_support = [
        32,
        32 - known_validation_count,
        known_validation_count,
    ]

    expected_seed_zero_scores = [
        known_validation_count / 32,
        0.0,
        1.0,
    ]

    # Verify that every CSV row contains the correct experimental settings and evaluation results.
    for index, row in enumerate(rows):
        # Each availability level produces three consecutive rows.
        # Integer division (//) identifies the availability level, while % identifies the evaluation subset.
        level = index // 3
        subset = index % 3
        support = expected_support[subset]

        # Verify the recorded label availability and number of retained training segments.
        assert float(row["requested_label_share"]) == expected_shares[level]
        assert float(row["actual_label_share"]) == pytest.approx(expected_counts[level] / 160)
        assert int(row["known_labels"]) == expected_counts[level]
        assert int(row["labelled_segments"]) == 160

        # Verify the evaluation subset and its number of segments.
        assert row["evaluation_subset"] == expected_subsets[subset]
        assert int(row["support"]) == support

        # Verify that the original validation and test sizes remain unchanged.
        assert int(row["validation_segments"]) == 32
        assert int(row["test_segments"]) == 32

        # Verify the total number of input features, evaluated seeds and selected epochs.
        assert int(row["input_features"]) == 18
        assert row["model_seeds"] == "0 1"
        assert row["best_epochs"] == "1 2"

        # Verify the shared experimental settings required to reproduce the experiment.
        assert int(row["split_seed"]) == 42
        assert row["split_strategy"] == "random"
        assert float(row["original_train_share"]) == 0.6
        assert float(row["val_share"]) == 0.2

        # Verify that all GraphSAGE hyperparameters were recorded correctly.
        # Boolean settings are stored as strings, while numerical settings
        # can be converted into numbers using float().
        for name, value in expected_settings.items():
            if isinstance(value, bool):
                assert row[name] == str(value)
            else:
                assert float(row[name]) == value

        # Every nonempty subset contains the same number of segments from each road type.
        # Verify that the support of each road type is recorded correctly.
        for road_type in ROAD_CLASSES:
            assert int(row[f"support_{road_type}"]) == support // 8

        # Verify the mean, standard deviation and individual scores for each classification metric.
        for metric in ["macro_f1", "accuracy", "grouped_macro_f1"]:
            if support == 0:
                # Empty evaluation subsets must produce blank CSV values rather than zero scores.
                assert row[f"{metric}_mean"] == ""
                assert row[f"{metric}_std"] == ""
                assert row[f"{metric}_by_seed"] == ""
            else:
                # Seed 1 always scores zero, while seed 0 achieves the predefined score.
                # The mean of scores s and 0 is s/2, and their sample standard deviation is s/sqrt(2).
                score = expected_seed_zero_scores[subset]

                assert float(row[f"{metric}_mean"]) == pytest.approx(score / 2)
                assert float(row[f"{metric}_std"]) == pytest.approx(score / (2 ** 0.5))
                assert row[f"{metric}_by_seed"] == f"{score:.4f} 0.0000"
                