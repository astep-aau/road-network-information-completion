"""
Investigate whether increasing the number of GraphSAGE convolutional layers
improves road-type classification performance using both neighbouring feature representations.

The results are compared with the original two-layer architecture evaluated
in graphsage_improvement_study.py.

Run it from the repo root: python -m src.ml.scripts.graphsage_depth_study
"""

"""Imports"""
import contextlib
import csv
import io
from pathlib import Path
from src.ml import config
from src.ml.class_weights import compute_class_weights
from src.ml.data.database_loader import load_segments
from src.ml.data.road_graph_builder import RoadGraphBuilder, ROAD_CLASSES
from src.ml.data.split_graph import make_split_masks
from src.ml.evaluation import evaluate, labels_in_data, summarize_runs
from src.ml.models.graphsage.train_graphsage import saved_settings, train_graphsage
from src.ml.scripts.label_availability_study import create_training_subset

# Use the same label availability levels as the feature representation study.
LABEL_AVAILABILITY_LEVELS = [0.6, 0.2]

# Map each feature representation to its corresponding separate_coverage value.
FEATURE_REPRESENTATIONS = {
    "original_18_features": False,
    "alternative_19_features": True,
}

# Investigate the three-layer architecture.
# The results for the two-layer architecture are obtained from Experiment 1.
NUM_LAYERS = 3

def run_graphsage_depth_study():
    """Evaluate the deeper GraphSAGE architecture using both feature representations
    at different label availability levels.
    """

    # Define where the experimental results will be saved.
    results_file = Path("artifacts/graphsage_depth_study.csv")

    # Load the road network and construct the graph once for all experiments.
    segments = load_segments()
    builder = RoadGraphBuilder(segments)
    graph = builder.get_static_components()

    # Create the original training, validation and test partitions.
    masks = make_split_masks(
        graph, seed = config.SPLIT_SEED, strategy = config.STRATEGY,
        train_share = config.TRAIN_SHARE, val_share = config.VAL_SHARE,
    )

    original_train_mask = masks["train"]
    val_mask = masks["validation"]
    test_mask = masks["test"]

    # Identify the road types represented in the labelled road network.
    labels = labels_in_data(graph["y"], graph["mask"])
    labelled_count = int(graph["mask"].sum().item())

    if not original_train_mask.any() or not val_mask.any():
        raise ValueError("The study requires nonempty training and validation sets.")

    # Record the shared experimental settings for reproducibility.
    settings = {
        **saved_settings(num_layers = NUM_LAYERS),
        "model_seeds": " ".join(map(str, config.MODEL_SEEDS)),
        "split_seed": config.SPLIT_SEED,
        "split_strategy": config.STRATEGY,
        "original_train_share": config.TRAIN_SHARE,
        "val_share": config.VAL_SHARE,
        "validation_segments": int(val_mask.sum().item()),
        "test_segments": int(test_mask.sum().item()),
    }
    
    # Separate coverage varies between the investigated representations
    # and is therefore recorded individually for each experimental configuration.
    settings.pop("separate_coverage")

    experiment_rows = []

    print("\nGraphSAGE depth study")
    print(f"Settings: {settings}")
    print(f"Label availability levels: {LABEL_AVAILABILITY_LEVELS}")
    print(f"Feature representations: {list(FEATURE_REPRESENTATIONS)}")
    print(f"Total training runs: {len(LABEL_AVAILABILITY_LEVELS) * len(FEATURE_REPRESENTATIONS) * len(config.MODEL_SEEDS)}")

    # Investigate the deeper architecture at each label availability level.
    for label_share in LABEL_AVAILABILITY_LEVELS:

        # Reuse the stratified subset selection from the label availability study.
        train_mask = create_training_subset(
            graph["y"], original_train_mask, label_share, config.SPLIT_SEED
        )

        known_count = int(train_mask.sum().item())
        actual_share = known_count / labelled_count

        # Standardize features using only the retained training segments.
        builder.standardize_features(segments, train_mask)

        # Calculate class weights using only the retained training labels.
        class_weights = compute_class_weights(
            graph["y"][train_mask], len(ROAD_CLASSES), config.CLASS_WEIGHT_POWER
        )

        print(f"\nKnown label share: {label_share:.0%} ({known_count} segments)")

        # Both representations use the same training subset, standardized features and class weights.
        for representation, separate_coverage in FEATURE_REPRESENTATIONS.items():

            input_features = graph["x"].shape[1] + len(ROAD_CLASSES)

            if separate_coverage:
                input_features += 1

            validation_results = []
            best_epochs = []

            print(f"\nRepresentation: {representation} ({input_features} features)")
            print(f"Number of GraphSAGE layers: {NUM_LAYERS}")

            # Train and evaluate each representation using the same model seeds as Experiment 1.
            for seed in config.MODEL_SEEDS:
                print(f"  Training seed {seed}...", flush = True)

                # Suppress the individual epoch messages printed by train_graphsage().
                with contextlib.redirect_stdout(io.StringIO()):
                    predictions, best_epoch = train_graphsage(
                        graph, train_mask, val_mask, class_weights, labels, seed,
                        include_neighbour_labels = True,
                        separate_coverage = separate_coverage,
                        num_layers = NUM_LAYERS,
                    )

                # Evaluate only the fixed validation set.
                scores = evaluate(
                    graph["y"][val_mask], predictions[val_mask], labels,
                    class_names = ROAD_CLASSES,
                )

                validation_results.append(scores)
                best_epochs.append(best_epoch)

                print(f"  Seed {seed}: macro-F1 {scores['macro_f1']:.4f}, "
                      f"accuracy {scores['accuracy']:.4f}, best epoch {best_epoch}")

            # Calculate the mean and standard deviation across model seeds.
            summary = summarize_runs(validation_results)

            # Record the experimental configuration and its results.
            row = {
                "representation": representation,
                "separate_coverage": separate_coverage,
                "input_features": input_features,
                "requested_label_share": label_share,
                "actual_label_share": actual_share,
                "known_labels": known_count,
                "labelled_segments": labelled_count,
                **settings,
                "best_epochs": " ".join(map(str, best_epochs)),
            }

            # Store summarized metrics and individual results for each model seed.
            for metric in ["macro_f1", "accuracy", "grouped_macro_f1"]:
                row[f"{metric}_mean"] = summary[metric]["mean"]
                row[f"{metric}_std"] = summary[metric]["std"]
                row[f"{metric}_by_seed"] = " ".join(
                    f"{result[metric]:.4f}" for result in validation_results
                )

            experiment_rows.append(row)

            print(f"  Mean validation macro-F1: {summary['macro_f1']['mean']:.4f}")

            # Save the completed results after each experimental configuration.
            # This preserves completed configurations if a later training run is interrupted.
            results_file.parent.mkdir(parents = True, exist_ok = True)

            with results_file.open("w", newline = "", encoding = "utf-8") as output:
                writer = csv.DictWriter(output, fieldnames = experiment_rows[0].keys())
                writer.writeheader()
                writer.writerows(experiment_rows)

            print(f"  Saved results to {results_file}")

    print("\nGraphSAGE depth study completed.")

# Only execute the study when the file is run directly as a script.
if __name__ == "__main__":
    run_graphsage_depth_study()