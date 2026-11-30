# src/ml/ablation_study.py

"""Investigate the contribution of different feature categories using validation results."""

"""Imports"""
import csv
from pathlib import Path
from src.ml import config
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.evaluation import evaluate, summarize_runs
from src.ml.models.mlp import mlp_config
from src.ml.models.mlp.train_mlp import prepare_data, train_mlp

# Select the MLP hyperparameters to use for all feature sets.
MLP_HYPERPARAMETERS = {
    "working_space": 256,
    "dropout": 0.5,
    "learning_rate": 0.01,
    "class_weight_power": 0.5,
}

# Feature columns: original features (0-3), trajectory features (4-9),
# and neighbouring road-type features (10-17).
FEATURE_SETS = {
    "original": list(range(4)),
    "original_trajectory": list(range(10)),
    "original_neighbour_labels": list(range(4)) + list(range(10, 18)),
    "complete": list(range(18)),
}

# Keep the ablation results separate from the hyperparameter sweep results.
RESULTS_FILE = Path("artifacts/mlp_ablation_study.csv")

"""Evaluate MLP with different feature sets while keeping its hyperparameters fixed."""
def run_mlp_ablation():
    # Record the shared experimental settings so the results can be reproduced.
    settings = {
        "epochs": config.EPOCHS,
        "model_seeds": " ".join(map(str, config.MODEL_SEEDS)),
        "split_seed": config.SPLIT_SEED,
        "split_strategy": config.STRATEGY,
        "train_share": config.TRAIN_SHARE,
        "val_share": config.VAL_SHARE,
    }

    # Save the original settings so the temporary changes can be restored afterward.
    original_settings = (
        mlp_config.WORKING_SPACE,
        mlp_config.DROPOUT,
        mlp_config.LEARNING_RATE,
        config.CLASS_WEIGHT_POWER,
    )
    experiment_rows = []

    # Run the ablation experiments while ensuring that temporary hyperparameter
    # changes are restored afterward, even if an experiment fails.
    try:
        # Use the selected hyperparameters for every feature set.
        mlp_config.WORKING_SPACE = MLP_HYPERPARAMETERS["working_space"]
        mlp_config.DROPOUT = MLP_HYPERPARAMETERS["dropout"]
        mlp_config.LEARNING_RATE = MLP_HYPERPARAMETERS["learning_rate"]
        config.CLASS_WEIGHT_POWER = MLP_HYPERPARAMETERS["class_weight_power"]

        # Prepare all 18 features once using the same split and preprocessing.
        # Class weights use the selected power; the test mask (_) is not used.
        graph, train_mask, val_mask, _, class_weights, labels = prepare_data()

        # shape[1] returns the number of feature columns in the tensor.
        # Ensure all 18 features are available before selecting individual feature sets.
        if graph["x"].shape[1] != 18:
            raise ValueError("The MLP ablation study expects 18 input features.")

        # Display the hyperparameters and number of training runs before training.
        print("\nMLP ablation study")
        print(f"Hyperparameters: {MLP_HYPERPARAMETERS}")
        print(f"Feature sets: {len(FEATURE_SETS)}")
        print(f"Model seeds: {config.MODEL_SEEDS}")
        print(f"Epochs per training run: {config.EPOCHS}")
        print(f"Total training runs: {len(FEATURE_SETS) * len(config.MODEL_SEEDS)}")

        # items() provides each feature set's name and corresponding column indices.
        # Evaluate each feature set separately while keeping the hyperparameters fixed.
        for feature_set, columns in FEATURE_SETS.items():
            print(f"\nFeature set: {feature_set} ({len(columns)} features)")

            # copy() creates a new graph dictionary without copying its tensors.
            # Replace only x with the selected columns; keep labels and masks unchanged.
            feature_graph = graph.copy()
            feature_graph["x"] = graph["x"][:, columns]

            validation_results = []
            best_epochs = []

            # Train a new MLP for every seed and evaluate only on the validation set.
            for seed in config.MODEL_SEEDS:
                predictions, best_epoch = train_mlp(
                    feature_graph, train_mask, val_mask, class_weights, labels, seed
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
                **MLP_HYPERPARAMETERS,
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
        (mlp_config.WORKING_SPACE, mlp_config.DROPOUT,
         mlp_config.LEARNING_RATE, config.CLASS_WEIGHT_POWER) = original_settings

    # Create the results directory if it does not exist.
    RESULTS_FILE.parent.mkdir(parents = True, exist_ok = True)

    # Open the CSV file in write mode and use the dictionary keys as column names.
    # DictWriter() writes the column names followed by the results of each feature set.
    with RESULTS_FILE.open("w", newline = "", encoding = "utf-8") as output:
        writer = csv.DictWriter(output, fieldnames = experiment_rows[0].keys())
        writer.writeheader()
        writer.writerows(experiment_rows)

    print(f"\nSaved results to {RESULTS_FILE}")

# Run the ablation study when executed as a script, but not when imported.
if __name__ == "__main__":
    run_mlp_ablation()
