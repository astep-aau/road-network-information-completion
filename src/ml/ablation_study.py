# src/ml/ablation_study.py

"""Investigate the contribution of different feature categories using validation results."""

"""Imports"""
import csv
import itertools
from pathlib import Path
from src.ml import config
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.evaluation import evaluate, summarize_runs
from src.ml.models.mlp import mlp_config, sweep_mlp
from src.ml.models.mlp.train_mlp import prepare_data, train_mlp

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

"""Evaluate MLP with different feature sets using its best grid-search configuration."""
def run_mlp_ablation():
    # Use the same experimental settings as the grid search.
    settings = {
        "epochs": config.EPOCHS,
        "model_seeds": " ".join(map(str, config.MODEL_SEEDS)),
        "split_seed": config.SPLIT_SEED,
        "split_strategy": config.STRATEGY,
        "train_share": config.TRAIN_SHARE,
        "val_share": config.VAL_SHARE,
    }

    # Reuse the sweep's CSV loader to check saved configurations and settings.
    # itertools.product() generates every combination of the sweep values.
    configurations = list(itertools.product(*sweep_mlp.SWEEP.values()))
    sweep_results = sweep_mlp.load_results(settings, configurations)

    # Do not select hyperparameters until the entire grid search has finished.
    if len(sweep_results) != len(configurations):
        raise ValueError("Complete the MLP grid search before running the ablation study.")

    # max() selects the configuration with the highest mean validation macro-F1.
    best_row = max(sweep_results, key = lambda row: row["macro_f1_mean"])
    working_space, dropout, learning_rate, class_weight_power = sweep_mlp.configuration_key(best_row)

    # Save the original settings so the temporary changes can be restored afterward.
    original_settings = (
        mlp_config.WORKING_SPACE,
        mlp_config.DROPOUT,
        mlp_config.LEARNING_RATE,
        config.CLASS_WEIGHT_POWER,
    )
    experiment_rows = []

    try:
        # Use the winning hyperparameters for every feature set.
        mlp_config.WORKING_SPACE = working_space
        mlp_config.DROPOUT = dropout
        mlp_config.LEARNING_RATE = learning_rate
        config.CLASS_WEIGHT_POWER = class_weight_power

        # Prepare all 18 features once using the same split and preprocessing.
        # Class weights use the selected power; the test mask (_) is not used.
        graph, train_mask, val_mask, _, class_weights, labels = prepare_data()

        if graph["x"].shape[1] != 18:
            raise ValueError("The MLP ablation study expects 18 input features.")

        for feature_set, columns in FEATURE_SETS.items():
            print(f"\nFeature set: {feature_set} ({len(columns)} features)")

            # The complete feature set was already evaluated in the grid search.
            # Reuse its winning result instead of repeating the same training runs.
            if feature_set == "complete":
                experiment_rows.append({
                    "feature_set": feature_set,
                    "input_features": len(columns),
                    "source": "grid_search",
                    **best_row,
                })
                continue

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

                scores = evaluate(
                    graph["y"][val_mask],
                    predictions[val_mask],
                    labels,
                    class_names=ROAD_CLASSES,
                )

                validation_results.append(scores)
                best_epochs.append(best_epoch)

            # Calculate the mean and standard deviation across the model seeds.
            summary = summarize_runs(validation_results)
            print(f"Mean validation macro-F1: {sweep_mlp.format_score(summary['macro_f1'])}")

            # Store the feature set, fixed hyperparameters and validation results.
            experiment_rows.append({
                "feature_set": feature_set,
                "input_features": len(columns),
                "source": "ablation",
                "working_space": working_space,
                "dropout": dropout,
                "learning_rate": learning_rate,
                "class_weight_power": class_weight_power,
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
    # TODO: MISSING COMMENT!
    finally:
        # Restore the original hyperparameters even if training fails.
        (mlp_config.WORKING_SPACE, mlp_config.DROPOUT,
         mlp_config.LEARNING_RATE, config.CLASS_WEIGHT_POWER) = original_settings

    # Save one CSV row per feature set after the ablation study has completed.
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=experiment_rows[0].keys())
        writer.writeheader()
        writer.writerows(experiment_rows)

    print(f"\nSaved results to {RESULTS_FILE}")

# Run the ablation study when executed as a script, but not when imported.
if __name__ == "__main__":
    run_mlp_ablation()
