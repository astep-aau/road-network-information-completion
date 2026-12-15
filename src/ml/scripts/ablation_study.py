"""Investigate the contribution of different feature categories using validation results.

Every feature set is trained with the same fixed settings, so a change in the score comes from the features alone.
Run it from the repo root: python -m src.ml.scripts.ablation_study
"""

"""Imports"""
import csv
from pathlib import Path
from src.ml import config
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.evaluation import evaluate, summarize_runs
from src.ml.models.mlp import mlp_config
from src.ml.models.mlp.train_mlp import prepare_data as prepare_mlp_data, train_mlp
from src.ml.models.graphsage import graphsage_config
from src.ml.models.graphsage.train_graphsage import prepare_data as prepare_graphsage_data, train_graphsage

# Select which model to evaluate: "mlp", "graphsage", or "both".
MODEL = "both"

# Select the MLP hyperparameters to use for all feature sets.
# Read from the MLP config, so the ablation always uses the same settings as the other MLP runs.
MLP_HYPERPARAMETERS = {
    "working_space": mlp_config.WORKING_SPACE,
    "dropout": mlp_config.DROPOUT,
    "learning_rate": mlp_config.LEARNING_RATE,
    "class_weight_power": config.CLASS_WEIGHT_POWER,
}

# Select the GraphSAGE hyperparameters to use for all feature sets.
# Read the tuned hyperparameters from the GraphSAGE config, but retain
# the original architecture and neighbouring road-type representation
# used during the Sprint 4 ablation study.
GRAPHSAGE_HYPERPARAMETERS = {
    "working_space": graphsage_config.WORKING_SPACE,
    "dropout": graphsage_config.DROPOUT,
    "learning_rate": graphsage_config.LEARNING_RATE,
    "class_weight_power": config.CLASS_WEIGHT_POWER,
    "num_layers": 2,
    "separate_coverage": False,
}

# Feature columns: original features (0-3), trajectory features (4-9),
# and neighbouring road-type features (10-17).
FEATURE_SETS = {
    "original": list(range(4)),
    "original_trajectory": list(range(10)),
    "original_neighbour_labels": list(range(4)) + list(range(10, 18)),
    "neighbour_labels_only": list(range(10, 18)),
    "trajectory_only": list(range(4, 10)),
    "trajectory_neighbour_labels": list(range(4, 18)),
    "complete": list(range(18)),
}


def run_ablation(model):
    """Evaluate the selected model with different feature sets while keeping its hyperparameters fixed."""
    # Select the hyperparameters, configuration module and data preparation function.
    if model == "mlp":
        hyperparameters = MLP_HYPERPARAMETERS
        model_config = mlp_config
        prepare_data = prepare_mlp_data
        expected_features = 18
    elif model == "graphsage":
        hyperparameters = GRAPHSAGE_HYPERPARAMETERS
        model_config = graphsage_config
        prepare_data = prepare_graphsage_data
        expected_features = 10
    else:
        raise ValueError(f"Unknown model: {model}")

    # Keep each model's ablation results separate from the grid-search results.
    results_file = Path(f"artifacts/{model}_ablation_study.csv")

    # Record the shared experimental settings so the results can be reproduced.
    settings = {
        "epochs": config.EPOCHS,
        "model_seeds": " ".join(map(str, config.MODEL_SEEDS)),
        "split_seed": config.SPLIT_SEED,
        "split_strategy": config.STRATEGY,
        "train_share": config.TRAIN_SHARE,
        "val_share": config.VAL_SHARE,
    }

    # Record the GraphSAGE settings that remain fixed across feature sets.
    if model == "graphsage":
        settings["weight_decay"] = graphsage_config.WEIGHT_DECAY
        settings["groups"] = graphsage_config.GROUPS
        settings["validate_every"] = graphsage_config.VALIDATE_EVERY

    # Save the original settings so the temporary changes can be restored afterward.
    original_settings = (
        model_config.WORKING_SPACE,
        model_config.DROPOUT,
        model_config.LEARNING_RATE,
        config.CLASS_WEIGHT_POWER,
    )
    experiment_rows = []

    # Run the ablation experiments while ensuring that temporary hyperparameter
    # changes are restored afterward, even if an experiment fails.
    try:
        # Use the selected hyperparameters for every feature set.
        model_config.WORKING_SPACE = hyperparameters["working_space"]
        model_config.DROPOUT = hyperparameters["dropout"]
        model_config.LEARNING_RATE = hyperparameters["learning_rate"]
        config.CLASS_WEIGHT_POWER = hyperparameters["class_weight_power"]

        # Prepare the data once using the same split and preprocessing for every feature set.
        # MLP prepares 18 features; GraphSAGE prepares 10 and adds neighbour labels during training.
        # Class weights use the selected power; the test mask (_) is not used.
        graph, train_mask, val_mask, _, class_weights, labels = prepare_data()

        # shape[1] returns the number of feature columns in the tensor.
        # Ensure the expected features are available before selecting individual feature sets.
        if graph["x"].shape[1] != expected_features:
            raise ValueError(f"{model} data preparation must provide {expected_features} features.")

        # Display the hyperparameters and number of training runs before training.
        print(f"\n{model} ablation study")
        print(f"Hyperparameters: {hyperparameters}")
        print(f"Feature sets: {len(FEATURE_SETS)}")
        print(f"Model seeds: {config.MODEL_SEEDS}")
        print(f"Epochs per training run: {config.EPOCHS}")
        print(f"Total training runs: {len(FEATURE_SETS) * len(config.MODEL_SEEDS)}")

        # items() provides each feature set's name and corresponding column indices.
        # Evaluate each feature set separately while keeping the hyperparameters fixed.
        for feature_set, columns in FEATURE_SETS.items():
            print(f"\nFeature set: {feature_set} ({len(columns)} features)")

            # For GraphSAGE, select only the normal features (columns 0-9).
            # The training function adds the neighbour label features when requested.
            selected_columns = columns
            include_neighbour_labels = 10 in columns
            if model == "graphsage":
                selected_columns = [column for column in columns if column < 10]

            # copy() creates a new graph dictionary without copying its tensors.
            # Replace only x with the selected columns; keep labels and masks unchanged.
            feature_graph = graph.copy()
            feature_graph["x"] = graph["x"][:, selected_columns]

            validation_results = []
            best_epochs = []

            # Train a new model for every seed and evaluate only on the validation set.
            for seed in config.MODEL_SEEDS:
                if model == "mlp":
                    predictions, best_epoch = train_mlp(
                        feature_graph, train_mask, val_mask, class_weights, labels, seed
                    )
                else:
                    # GraphSAGE keeps its group-based training schedule for every feature set.
                    predictions, best_epoch = train_graphsage(
                        feature_graph, train_mask, val_mask, class_weights, labels, seed,
                        include_neighbour_labels = include_neighbour_labels,
                        separate_coverage = hyperparameters["separate_coverage"],
                        num_layers = hyperparameters["num_layers"],
                    )

                # Evaluate the model using only the validation segments.
                scores = evaluate(
                    graph["y"][val_mask],
                    predictions[val_mask],
                    labels,
                    class_names = ROAD_CLASSES,
                )

                # Collect this seed's validation metrics and selected epoch
                # so we can compare the results across all model seeds.
                validation_results.append(scores)
                best_epochs.append(best_epoch)

                # Display the validation macro-F1 and best epoch for the current seed.
                print(
                    f"  Seed {seed}: macro-F1 {scores['macro_f1']:.4f}, "
                    f"best epoch {best_epoch}"
                )

            # Calculate the mean and standard deviation across the model seeds.
            summary = summarize_runs(validation_results)
            print(f"Mean validation macro-F1: {summary['macro_f1']['mean']:.4f}")

            # Store the feature set, fixed hyperparameters and validation results.
            # The ** unpacks the hyperparameter and settings dictionaries into the CSV row.
            experiment_rows.append({
                "feature_set": feature_set,
                "input_features": len(columns),
                **hyperparameters,
                **settings,
                "macro_f1_mean": summary["macro_f1"]["mean"],
                "macro_f1_std": summary["macro_f1"]["std"],
                "macro_f1_by_seed": " ".join(
                    f"{result['macro_f1']:.4f}" for result in validation_results
                ),
                "accuracy_mean": summary["accuracy"]["mean"],
                "accuracy_std": summary["accuracy"]["std"],
                "grouped_macro_f1_mean": summary["grouped_macro_f1"]["mean"],
                "grouped_macro_f1_std": summary["grouped_macro_f1"]["std"],
                "best_epochs": " ".join(map(str, best_epochs)),
            })
    # The finally block always runs after the try block, even if training fails.
    # This prevents the ablation study from leaving temporary hyperparameters in memory.
    finally:
        # Restore the original hyperparameters.
        (model_config.WORKING_SPACE, model_config.DROPOUT,
         model_config.LEARNING_RATE, config.CLASS_WEIGHT_POWER) = original_settings

    # Create the results directory if it does not exist.
    results_file.parent.mkdir(parents = True, exist_ok = True)

    # Open the CSV file in write mode and use the dictionary keys as column names.
    # writeheader() writes the column names; writerows() writes the results of each feature set.
    with results_file.open("w", newline = "", encoding = "utf-8") as output:
        writer = csv.DictWriter(output, fieldnames = experiment_rows[0].keys())
        writer.writeheader()
        writer.writerows(experiment_rows)

    print(f"\nSaved results to {results_file}")


# Run the ablation study when executed as a script, but not when imported.
if __name__ == "__main__":
    if MODEL == "both":
        run_ablation("mlp")
        run_ablation("graphsage")
    else:
        run_ablation(MODEL)
