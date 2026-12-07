# src/ml/models/mlp/scripts/sweep_mlp.py

"""Compare MLP hyperparameters using validation results across multiple model seeds."""

"""Imports"""
import csv
import itertools
from pathlib import Path
from src.ml import config
from src.ml.class_weights import compute_class_weights
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.evaluation import evaluate, summarize_runs
from src.ml.models.mlp import mlp_config
from src.ml.models.mlp.train_mlp import prepare_data, train_mlp

# Test every combination of the selected hyperparameter values.
SWEEP = {
    "WORKING_SPACE": [128, 256, 512],
    "DROPOUT": [0.0, 0.2, 0.5],
    "LEARNING_RATE": [0.005, 0.01, 0.02],
    "CLASS_WEIGHT_POWER": [0.0, 0.5, 1.0],
}

# Save the full grid search separately from previous experiments.
RESULTS_FILE = Path("artifacts/mlp_grid_search.csv")

# The CSV columns are used when reading and saving results.
RESULT_COLUMNS = (
    "working_space", "dropout", "learning_rate", "class_weight_power",
    "epochs", "model_seeds", "split_seed", "split_strategy", "train_share", "val_share",
    "macro_f1_mean", "macro_f1_std", "macro_f1_by_seed",
    "accuracy_mean", "accuracy_std", "grouped_macro_f1_mean", "grouped_macro_f1_std",
    "best_epochs",
)

"""Identify a configuration by its four hyperparameter values."""
def configuration_key(row):
    # CSV values are strings, so convert them to the same types as the sweep values.
    return (
        int(row["working_space"]),
        float(row["dropout"]),
        float(row["learning_rate"]),
        float(row["class_weight_power"]),
    )

"""Load completed configurations from a previous execution of the sweep."""
def load_results(settings, configurations):
    # If the CSV does not exist, start with an empty list of results.
    if not RESULTS_FILE.exists():
        return []

    rows = []
    completed_configurations = set()

    # DictReader reads each CSV row as a dictionary using the column names.
    with RESULTS_FILE.open(newline = "", encoding = "utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(RESULT_COLUMNS):
            raise ValueError(f"Cannot resume {RESULTS_FILE}: unexpected CSV columns.")

        for row in reader:
            # Missing or extra fields indicate an incomplete or invalid CSV row.
            if None in row or None in row.values():
                raise ValueError(f"Cannot resume {RESULTS_FILE}: invalid CSV row.")

            # Compare the saved experimental settings with the current settings.
            # DictReader returns strings, so str() converts the current values to strings too.
            for name, value in settings.items():
                if row[name] != str(value):
                    raise ValueError(f"Cannot resume {RESULTS_FILE}: {name} has changed.")

            # Ensure each saved configuration belongs to the current sweep and appears only once.
            key = configuration_key(row)
            if key not in configurations or key in completed_configurations:
                raise ValueError(f"Cannot resume {RESULTS_FILE}: unexpected or duplicate configuration.")

            # A configuration is complete only when results from every model seed are saved.
            # split() separates the space-separated scores and epochs into lists.
            if (len(row["macro_f1_by_seed"].split()) != len(config.MODEL_SEEDS)
                    or len(row["best_epochs"].split()) != len(config.MODEL_SEEDS)):
                raise ValueError(f"Cannot resume {RESULTS_FILE}: incomplete seed results.")

            # Convert the saved mean and standard deviation scores back to numbers.
            # An empty standard deviation represents None when only one seed was used.
            for metric in ("macro_f1", "accuracy", "grouped_macro_f1"):
                mean_column = f"{metric}_mean"
                std_column = f"{metric}_std"
                row[mean_column] = float(row[mean_column])
                row[std_column] = float(row[std_column]) if row[std_column] else None
                if len(config.MODEL_SEEDS) > 1 and row[std_column] is None:
                    raise ValueError(f"Cannot resume {RESULTS_FILE}: missing standard deviation.")

            # Keep the completed row and remember its configuration to detect duplicates.
            rows.append(row)
            completed_configurations.add(key)
    # Return the rows of previously completed configurations.
    return rows

"""Format a metric as mean ± standard deviation across model seeds."""
def format_score(score):
    if score["std"] is None:
        return f"{score['mean']:.4f}"
    return f"{score['mean']:.4f} ± {score['std']:.4f}"

"""Save completed configurations, ordered by mean validation macro-F1."""
def save_results(experiment_rows):
    # Sort the completed configurations so the best result appears first.
    sorted_rows = sorted(
        experiment_rows,
        key = lambda row: row["macro_f1_mean"],
        reverse = True,
    )

    # Create the results directory if it does not exist.
    RESULTS_FILE.parent.mkdir(parents = True, exist_ok = True)

    # Write to a temporary file before replacing the previous results.
    # If writing is interrupted, the previous completed CSV is still available.
    temporary_file = RESULTS_FILE.with_suffix(".tmp")
    with temporary_file.open("w", newline = "", encoding = "utf-8") as output:
        writer = csv.DictWriter(output, fieldnames = RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(sorted_rows)

    # Path.replace() replaces the previous CSV only after the new results have been written.
    temporary_file.replace(RESULTS_FILE)

"""Train each configuration, compare validation performance, and save the results."""
def main():
    # MLP-specific settings belong to mlp_config; class-weight power is shared
    # with GraphSAGE and the other models, so it belongs to the shared config.
    setting_modules = {
        "WORKING_SPACE": mlp_config,
        "DROPOUT": mlp_config,
        "LEARNING_RATE": mlp_config,
        "CLASS_WEIGHT_POWER": config,
    }

    # Check the names and ensure every setting has at least one value to test.
    for name, values in SWEEP.items():
        if name not in setting_modules:
            raise ValueError(f"Unknown setting: {name}")
        if not values:
            raise ValueError(f"No values provided for {name}")

    # itertools.product() creates every combination of the value lists.
    # The * passes each list as a separate argument.
    # With three values for each of the four hyperparameters, this creates 81 configurations.
    # If a smaller sweep omits a setting, use its current value from the configuration module.
    parameter_names = list(setting_modules)
    parameter_values = [
        SWEEP.get(name, [getattr(setting_modules[name], name)])
        for name in parameter_names
    ]
    configurations = list(itertools.product(*parameter_values))

    # Reject duplicate configurations or seeds so each run is counted only once.
    if len(set(configurations)) != len(configurations):
        raise ValueError("Sweep contains duplicate configurations")

    if not config.MODEL_SEEDS or len(set(config.MODEL_SEEDS)) != len(config.MODEL_SEEDS):
        raise ValueError("Model seeds must be non-empty and unique")

    # getattr() reads settings by their string names, e.g. "WORKING_SPACE".
    # Each setting is read from its corresponding module using setting_modules.
    # Save the original values before temporarily changing the imported modules.
    original_settings = {
        name: getattr(setting_modules[name], name) for name in parameter_names
    }
    # Record the settings shared by every configuration in this experiment.
    settings = {
        "epochs": config.EPOCHS,
        "model_seeds": " ".join(map(str, config.MODEL_SEEDS)),
        "split_seed": config.SPLIT_SEED,
        "split_strategy": config.STRATEGY,
        "train_share": config.TRAIN_SHARE,
        "val_share": config.VAL_SHARE,
    }

    # Load previously completed configurations using the same experimental settings.
    # When resuming, keep the dataset, code and training environment unchanged.
    experiment_rows = load_results(settings, configurations)

    # A set stores the completed configurations so they can be checked before training.
    completed_configurations = {configuration_key(row) for row in experiment_rows}

    # Prepare data once so all configurations use the same split and preprocessing.
    # The unused fourth return value (_) is the test mask; tuning never uses it.
    # The initial class weights are also unused, since we calculate them for each configuration.
    print("Preparing data for the MLP sweep...")
    graph, train_mask, val_mask, _, _, labels = prepare_data()

    print("\nData preparation completed.")
    print(f"Configurations: {len(configurations)}")
    print(f"Model seeds: {config.MODEL_SEEDS}")
    print(f"Epochs per training run: {config.EPOCHS}")
    print(f"Total training runs: {len(configurations) * len(config.MODEL_SEEDS)}")

    print(f"Completed configurations: {len(completed_configurations)}/{len(configurations)}")
    print(f"Remaining training runs: {(len(configurations) - len(completed_configurations)) * len(config.MODEL_SEEDS)}")

    # Run the experiments while ensuring that temporary configuration changes
    # are restored afterward, even if an experiment fails.
    try:
        # enumerate() provides both the configuration and its position in the list.
        # start = 1 makes the numbering begin at 1 instead of 0.
        # Example: (1, (128, 0.0, 0.005, 0.0)), (2, (128, 0.0, 0.005, 0.5)), and so on.
        for number, values in enumerate(configurations, start = 1):

            # Create a readable description of the current configuration.
            # Example: [2/81] WORKING_SPACE=128, DROPOUT=0.0, LEARNING_RATE=0.005, CLASS_WEIGHT_POWER=0.5
            description = ", ".join(
                f"{name}={value}" for name, value in zip(parameter_names, values)
            )
            print(f"\n[{number}/{len(configurations)}] {description}")

            # Skip configurations whose results for all seeds were already saved.
            if values in completed_configurations:
                print("  Already completed. Skipping configuration.")
                continue

            # zip() pairs each parameter name with its corresponding value.
            # Example: ["WORKING_SPACE", "CLASS_WEIGHT_POWER"] and (256, 0.5)
            # become ("WORKING_SPACE", 256) and ("CLASS_WEIGHT_POWER", 0.5).
            # setattr() then changes these settings in memory without editing the configuration files.
            for name, value in zip(parameter_names, values):
                setattr(setting_modules[name], name, value)

            # Calculate the class weights using the current weighting power.
            # Power 1.0 uses the original inverse-frequency weights, 0.5 uses their
            # square roots, and 0.0 gives all present road types equal weight.
            # Only training labels are used, keeping validation and test labels untouched.
            class_weights = compute_class_weights(
                graph["y"][train_mask],
                len(ROAD_CLASSES),
                config.CLASS_WEIGHT_POWER,
            )

            # Store one validation result and selected epoch per model seed.
            validation_results = []
            best_epochs = []

            # Train the current configuration with each predefined seed
            # to measure how much its performance varies between runs.
            for seed in config.MODEL_SEEDS:
                # train_mlp() creates and trains a new model for the current seed.
                predictions, best_epoch = train_mlp(
                    graph, train_mask, val_mask, class_weights, labels, seed
                )

                # Evaluate on the validation set only, never on test labels.
                scores = evaluate(
                    graph["y"][val_mask],
                    predictions[val_mask],
                    labels,
                    class_names = ROAD_CLASSES,
                )

                # Collect this seed's evaluation metrics and selected epoch
                # so we can compare the results across all model seeds.
                validation_results.append(scores)
                best_epochs.append(best_epoch)

                # Display the validation macro-F1 and best epoch for the current seed.
                # Example: Seed 0: macro-F1 0.2689, best epoch 31
                print(
                    f"  Seed {seed}: macro-F1 {scores['macro_f1']:.4f}, "
                    f"best epoch {best_epoch}"
                )

            # Summarize performance across all model seeds for this configuration.
            summary = summarize_runs(validation_results)
            print(f"  Mean validation macro-F1: {format_score(summary['macro_f1'])}")

            # Each dictionary becomes one CSV row containing settings and metrics.
            # **settings adds the shared experimental settings to the row.
            experiment_rows.append({
                "working_space": mlp_config.WORKING_SPACE,
                "dropout": mlp_config.DROPOUT,
                "learning_rate": mlp_config.LEARNING_RATE,
                "class_weight_power": config.CLASS_WEIGHT_POWER,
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

            # Save the results after every completed configuration.
            save_results(experiment_rows)
            completed_configurations.add(values)
            print(f"Results saved to {RESULTS_FILE}")

    # The finally block always runs after the try block, even if training fails.
    # This prevents the sweep from leaving temporary hyperparameter values in memory.
    finally:
        # Restore the original settings in their corresponding modules,
        # including the shared class-weighting power.
        for name, value in original_settings.items():
            setattr(setting_modules[name], name, value)

    # lambda tells sort() to use each row's macro-F1 mean; reverse=True puts the best first.
    experiment_rows.sort(key=lambda row: row["macro_f1_mean"], reverse=True)

    print("\nValidation results (highest mean macro-F1 first):")

    # Go through the configurations in their newly sorted order,
    # starting with the one that achieved the highest mean validation macro-F1.
    for row in experiment_rows:
        # Format the mean macro-F1 and standard deviation into a readable string.
        # Example: 0.2692 ± 0.0040
        macro_f1 = format_score({
            "mean": row["macro_f1_mean"],
            "std": row["macro_f1_std"],
        })

        # Display the current configuration together with its validation
        # performance and the best epochs selected across the model seeds.
        print(
            f"  hidden={row['working_space']}, dropout={row['dropout']}, "
            f"lr={row['learning_rate']}, power={row['class_weight_power']}: "
            f"macro-F1 {macro_f1}; best epochs {row['best_epochs']}"
        )

    # Confirm where the results were saved so they can be found later.
    print(f"\nSaved results to {RESULTS_FILE}")

# Run the sweep when executed as a script, but not when imported by another file.
if __name__ == "__main__":
    main()
