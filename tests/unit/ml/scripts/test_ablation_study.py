# tests/unit/ml/scripts/test_ablation_study.py

"""Regression tests for the feature ablation study without real data or model training."""

# Imports
import csv
import pytest
import torch
from src.ml import config
from src.ml.scripts import ablation_study as ablation_module
from src.ml.models.mlp import mlp_config
from src.ml.models.graphsage import graphsage_config

# Prepare artificial data and temporary experimental settings for both models.
@pytest.fixture(params = ["mlp", "graphsage"])
def ablation_case(request, monkeypatch, tmp_path):
    # pytest.fixture() with params runs each test using this fixture once for each model.
    # request.param provides the current model name, either "mlp" or "graphsage".
    model = request.param

    # Select the configuration and hyperparameters used by the current model.
    # MLP prepares all 18 features, while GraphSAGE prepares 10 and adds neighbour labels during training.
    if model == "mlp":
        model_config = mlp_config
        hyperparameters = ablation_module.MLP_HYPERPARAMETERS
        feature_count = 18
    else:
        model_config = graphsage_config
        hyperparameters = ablation_module.GRAPHSAGE_HYPERPARAMETERS
        feature_count = 10

    # tmp_path is a pytest fixture that creates a temporary directory for each test.
    # monkeypatch.chdir() temporarily changes the working directory so real CSV results cannot be overwritten.
    monkeypatch.chdir(tmp_path)

    # Use two epochs and two model seeds instead of the full experimental settings.
    # monkeypatch.setattr() temporarily replaces an attribute and restores it after the test.
    monkeypatch.setattr(config, "EPOCHS", 2)
    monkeypatch.setattr(config, "MODEL_SEEDS", [0, 1])

    # Set initial hyperparameters that differ from the selected ablation hyperparameters.
    # This lets us verify that run_ablation() restores the original settings after an experiment.
    monkeypatch.setattr(model_config, "WORKING_SPACE", 17)
    monkeypatch.setattr(model_config, "DROPOUT", 0.3)
    monkeypatch.setattr(model_config, "LEARNING_RATE", 0.003)
    monkeypatch.setattr(config, "CLASS_WEIGHT_POWER", 0.75)

    # Verify that the GraphSAGE ablation retains its original architecture and
    # neighbouring feature representation regardless of the current configuration.
    if model == "graphsage":
        monkeypatch.setattr(graphsage_config, "NUM_LAYERS", 3)
        monkeypatch.setattr(graphsage_config, "SEPARATE_COVERAGE", True)

    # Create 24 artificial road segments without loading the Beijing dataset.
    # torch.arange() creates sequential values, and reshape() arranges them into rows and feature columns.
    # Distinct values let us check exactly which columns are selected, not just how many.
    # repeat(3) repeats road-type indices 0-7 three times, and mask marks every label as usable.
    graph = {
        "x": torch.arange(24 * feature_count, dtype = torch.float32).reshape(24, feature_count),
        "y": torch.arange(8).repeat(3),
        "mask": torch.ones(24, dtype = torch.bool),
    }

    # Divide the segments into three fixed partitions, each containing all eight road types:
    # Training: segments 0-7, validation: segments 8-15, and testing: segments 16-23.
    # True indicates that a segment belongs to the corresponding partition.
    train_mask = torch.tensor([True] * 8 + [False] * 16)
    val_mask = torch.tensor([False] * 8 + [True] * 8 + [False] * 8)
    test_mask = torch.tensor([False] * 16 + [True] * 8)

    # torch.ones() creates a tensor of eight equal class weights for the artificial training data.
    # labels contains the indices of all road types included in evaluation.
    class_weights = torch.ones(8)
    labels = list(range(8))

    # Replace both real data preparation functions before allowing the one for the selected model.
    # pytest.fail() immediately fails the test if the wrong preparation function is called.
    def unexpected_prepare():
        pytest.fail("Prepared data for the wrong model")

    monkeypatch.setattr(ablation_module, "prepare_mlp_data", unexpected_prepare)
    monkeypatch.setattr(ablation_module, "prepare_graphsage_data", unexpected_prepare)

    # Record how often the selected model's data preparation function is called.
    prepare_calls = []

    # Return our artificial data instead of loading the Beijing dataset from the database.
    def fake_prepare_data():
        # Check that the selected hyperparameters are already applied when data preparation begins.
        # This is important because the real prepare_data() calculates class weights using the configured power.
        assert current_settings(model_config) == (
            hyperparameters["working_space"], hyperparameters["dropout"],
            hyperparameters["learning_rate"], hyperparameters["class_weight_power"],
        )
        prepare_calls.append(True)
        return graph, train_mask, val_mask, test_mask, class_weights, labels

    # Replace only the selected model's preparation function with fake_prepare_data().
    # The f-string selects either prepare_mlp_data or prepare_graphsage_data in ablation_study.py.
    monkeypatch.setattr(ablation_module, f"prepare_{model}_data", fake_prepare_data)

    # Return the artificial graph, settings, and recorded preparation calls for the tests below.
    return model, model_config, hyperparameters, graph, train_mask, val_mask, class_weights, labels, prepare_calls

# Return the settings temporarily changed by the ablation study.
def current_settings(model_config):
    # This helper reads the three model-specific hyperparameters and the shared class-weight power.
    # Returning them as a tuple makes it possible to compare the settings before and after an experiment.
    return (
        model_config.WORKING_SPACE,
        model_config.DROPOUT,
        model_config.LEARNING_RATE,
        config.CLASS_WEIGHT_POWER,
    )

# Check feature selection, fixed hyperparameters, validation evaluation and CSV output for both models.
def test_ablation_evaluates_all_feature_sets(ablation_case, monkeypatch, tmp_path):
    # Get the artificial graph, selected model settings, and recorded data preparation calls.
    model, model_config, hyperparameters, graph, train_mask, val_mask, class_weights, labels, prepare_calls = ablation_case

    # Save the original settings and features before running the ablation study.
    # clone() copies the feature tensor so we can detect unintended modifications to the original graph.
    original_settings = current_settings(model_config)
    original_features = graph["x"].clone()

    # Record each training call to verify which feature sets and seeds are evaluated.
    train_calls = []

    # Replace real model training with a function that checks its inputs and returns artificial predictions.
    # The ablation study still uses the real evaluate() and summarize_runs() functions.
    # **kwargs collects optional keyword arguments, including include_neighbour_labels,
    # separate_coverage and num_layers for GraphSAGE.
    def fake_train(feature_graph, training, validation, weights, used_labels, seed, **kwargs):
        # Each feature set must receive a separate graph dictionary with the same labels and partitions.
        # torch.equal() checks that two tensors contain the same values.
        assert feature_graph is not graph
        assert torch.equal(feature_graph["y"], graph["y"])
        assert torch.equal(training, train_mask)
        assert torch.equal(validation, val_mask)
        assert torch.equal(weights, class_weights)
        assert used_labels == labels

        # Verify that the selected hyperparameters remain fixed across every feature set and seed.
        assert current_settings(model_config) == (
            hyperparameters["working_space"], hyperparameters["dropout"],
            hyperparameters["learning_rate"], hyperparameters["class_weight_power"],
        )

        # Record a copy of the selected features, the model seed, and any optional training arguments.
        # These are compared with the expected feature sets after the ablation study finishes.
        train_calls.append((feature_graph["x"].clone(), seed, kwargs))

        # Create incorrect predictions for every segment by adding 4 to each road-type index.
        # The remainder operator (%) keeps the indices within 0-7 and maps them to a different road category.
        # This makes all three evaluation metrics zero when none of the predictions are corrected.
        predictions = (graph["y"] + 4) % 8

        # Make only the validation predictions correct for seed 0, while seed 1 keeps all predictions incorrect.
        # This lets us detect whether training or test segments are accidentally included in evaluation.
        if seed == 0:
            predictions[val_mask] = graph["y"][val_mask]

        # Return the artificial predictions and predictable best epochs (1 and 2 for seeds 0 and 1).
        return predictions, seed + 1

    # Replace the selected model's training function and execute our real run_ablation() function.
    monkeypatch.setattr(ablation_module, f"train_{model}", fake_train)
    ablation_module.run_ablation(model)

    # Define the expected feature columns independently of FEATURE_SETS in ablation_study.py.
    # Otherwise, an incorrect feature definition in the ablation study could also appear in the test expectations.
    if model == "mlp":
        # MLP receives all selected columns directly and does not require extra training arguments.
        expected_columns = [
            list(range(4)),
            list(range(10)),
            list(range(4)) + list(range(10, 18)),
            list(range(10, 18)),
            list(range(4, 10)),
            list(range(4, 18)),
            list(range(18)),
        ]
        expected_arguments = [{}, {}, {}, {}, {}, {}, {}]
    else:
        # GraphSAGE receives only the original and trajectory columns.
        # Feature sets containing neighbour label features enable their construction inside train_graphsage().
        # When only neighbour label features are used, the graph contains no initial feature columns.
        expected_columns = [
            list(range(4)),
            list(range(10)),
            list(range(4)),
            [],
            list(range(4, 10)),
            list(range(4, 10)),
            list(range(10)),
        ]

        # Every GraphSAGE feature set uses the original two-layer architecture
        # and neighbouring road-type representation.
        expected_arguments = [
            {
                "include_neighbour_labels": enabled,
                "separate_coverage": False,
                "num_layers": 2,
            }
            for enabled in [False, False, True, True, False, True, True]
        ]

    # Verify that data is prepared only once and each of the seven feature sets is evaluated with both seeds.
    assert len(prepare_calls) == 1
    assert len(train_calls) == 14

    # enumerate() provides the index and column list of each expected feature set.
    # Since each feature set has two training runs, index * 2 + seed locates its recorded training call.
    for index, columns in enumerate(expected_columns):
        for seed in [0, 1]:
            features, used_seed, arguments = train_calls[index * 2 + seed]

            # Compare the selected feature values, seed, and optional arguments with the expected ones.
            assert torch.equal(features, original_features[:, columns])
            assert used_seed == seed
            assert arguments == expected_arguments[index]

    # Verify that selecting feature columns did not modify the original feature tensor.
    # Also check that all original hyperparameters were restored after the experiment finished.
    assert torch.equal(graph["x"], original_features)
    assert current_settings(model_config) == original_settings

    # The explicit training arguments must not modify the GraphSAGE configuration.
    if model == "graphsage":
        assert graphsage_config.NUM_LAYERS == 3
        assert graphsage_config.SEPARATE_COVERAGE is True

    # Read the generated CSV file using csv.DictReader().
    # DictReader() converts each row into a dictionary where the keys are column names and the values are strings.
    results_file = tmp_path / "artifacts" / f"{model}_ablation_study.csv"
    with results_file.open(newline = "", encoding = "utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    # Verify that all seven feature sets were saved in the expected order, with the correct input feature counts.
    # For GraphSAGE, the counts must include neighbour label features when enabled.
    assert [row["feature_set"] for row in rows] == [
        "original",
        "original_trajectory",
        "original_neighbour_labels",
        "neighbour_labels_only",
        "trajectory_only",
        "trajectory_neighbour_labels",
        "complete",
    ]
    assert [int(row["input_features"]) for row in rows] == [4, 10, 12, 8, 6, 14, 18]

    # Check that each CSV row contains the correct hyperparameters, experimental settings, and evaluation results.
    for row in rows:
        # items() provides each hyperparameter name and value.
        # Boolean settings are stored as "True" or "False", while numerical settings
        # can be converted from strings into numbers using float().
        for name, value in hyperparameters.items():
            if isinstance(value, bool):
                assert row[name] == str(value)
            else:
                assert float(row[name]) == value

        # Verify the recorded seeds, selected epochs, and individual validation macro-F1 scores.
        assert row["model_seeds"] == "0 1"
        assert row["best_epochs"] == "1 2"
        assert row["macro_f1_by_seed"] == "1.0000 0.0000"

        # Verify the shared experimental settings needed to reproduce the experiment.
        assert int(row["epochs"]) == config.EPOCHS
        assert int(row["split_seed"]) == config.SPLIT_SEED
        assert row["split_strategy"] == config.STRATEGY
        assert float(row["train_share"]) == config.TRAIN_SHARE
        assert float(row["val_share"]) == config.VAL_SHARE

        # Seed 0 scores 1.0 and seed 1 scores 0.0 on validation for all three metrics.
        # The mean must therefore be 0.5 and the sample standard deviation approximately 0.7071.
        # pytest.approx() allows for small differences caused by floating-point arithmetic.
        for metric in ["macro_f1", "accuracy", "grouped_macro_f1"]:
            assert float(row[f"{metric}_mean"]) == pytest.approx(0.5)
            assert float(row[f"{metric}_std"]) == pytest.approx(0.7071067812)

        # GraphSAGE must also record its fixed architecture, neighbouring feature
        # representation, weight decay, number of groups, and validation frequency.
        if model == "graphsage":
            assert int(row["num_layers"]) == 2
            assert row["separate_coverage"] == "False"
            assert float(row["weight_decay"]) == graphsage_config.WEIGHT_DECAY
            assert int(row["groups"]) == graphsage_config.GROUPS
            assert int(row["validate_every"]) == graphsage_config.VALIDATE_EVERY

# Check that temporary hyperparameters are restored even if training fails.
def test_ablation_restores_configuration_when_training_fails(ablation_case, monkeypatch, tmp_path):
    # Get the selected model and its configuration. *_ collects the remaining fixture values without using them.
    # Save the original hyperparameters before running an experiment that will deliberately fail.
    model, model_config, *_ = ablation_case
    original_settings = current_settings(model_config)

    # Simulate a failure during training by raising RuntimeError.
    # *args and **kwargs accept any positional and keyword arguments without using them.
    def fail_training(*args, **kwargs):
        raise RuntimeError("Training failed")

    # Replace real training with fail_training() for the selected model.
    monkeypatch.setattr(ablation_module, f"train_{model}", fail_training)

    # pytest.raises() verifies that the expected exception occurs and contains the specified message.
    with pytest.raises(RuntimeError, match = "Training failed"):
        ablation_module.run_ablation(model)

    # Verify that the original hyperparameters were restored and no results file was created.
    # exists() returns True if the specified path exists.
    assert current_settings(model_config) == original_settings
    assert not (tmp_path / "artifacts" / f"{model}_ablation_study.csv").exists()

# Check that incorrect input feature counts are rejected before training.
def test_ablation_rejects_incorrect_feature_count(ablation_case, monkeypatch, tmp_path):
    # Get the selected model, its configuration, and the artificial graph. Ignore the remaining fixture values.
    model, model_config, _, graph, *_ = ablation_case
    original_settings = current_settings(model_config)

    # [:, :-1] keeps all rows but removes the final feature column.
    # This gives MLP 17 features or GraphSAGE 9, instead of the expected 18 or 10.
    graph["x"] = graph["x"][:, :-1]

    # Fail the test immediately if the ablation study attempts training with an incorrect feature count.
    def unexpected_training(*args, **kwargs):
        pytest.fail("Training must not start with an incorrect feature count")

    # Replace the selected training function so we can detect whether training starts.
    monkeypatch.setattr(ablation_module, f"train_{model}", unexpected_training)

    # Verify that run_ablation() rejects the invalid feature tensor before training begins.
    with pytest.raises(ValueError, match = "data preparation must provide"):
        ablation_module.run_ablation(model)

    # Verify that the original hyperparameters were restored and no results file was created.
    # exists() returns True if the specified path exists.
    assert current_settings(model_config) == original_settings
    assert not (tmp_path / "artifacts" / f"{model}_ablation_study.csv").exists()

# Check that an unsupported model name is rejected.
def test_ablation_rejects_unknown_model():
    # run_ablation() accepts "mlp" or "graphsage". An unsupported model name must raise ValueError.
    with pytest.raises(ValueError, match = "Unknown model"):
        ablation_module.run_ablation("unknown")
        