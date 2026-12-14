"""Investigate how known road-type label availability affects GraphSAGE classification performance.

Run it from the repo root: python -m src.ml.scripts.label_availability_study
"""

"""Imports"""
import contextlib
import csv
import io
import torch
from pathlib import Path
from src.ml import config
from src.ml.class_weights import compute_class_weights
from src.ml.data.database_loader import load_segments
from src.ml.data.road_graph_builder import RoadGraphBuilder, ROAD_CLASSES, neighbour_label_shares
from src.ml.data.split_graph import make_split_masks
from src.ml.evaluation import evaluate, labels_in_data, summarize_runs
from src.ml.models.graphsage.train_graphsage import saved_settings, train_graphsage

# Proportions of the labelled road network available for training.
# The validation and test sets remain fixed across all experiments.
LABEL_AVAILABILITY_LEVELS = [0.6, 0.4, 0.2, 0.1, 0.05]

# Retain the original GraphSAGE architecture and neighbouring road-type
# representation used in the label availability study.
NUM_LAYERS = 2
SEPARATE_COVERAGE = False

def create_training_subset(y, original_train_mask, label_share, seed):
    """Construct a stratified subset of the original training mask.

    label_share is a share of ALL labelled segments (like config.TRAIN_SHARE), so it must be above 0 and at most
    config.TRAIN_SHARE. Every road type keeps about the same share of its training segments, and at least one.
    """
    if not 0 < label_share <= config.TRAIN_SHARE:
        raise ValueError(f"Label share must be greater than 0 and at most {config.TRAIN_SHARE}.")
    
    if label_share == config.TRAIN_SHARE:
        return original_train_mask.clone()

    # Convert the requested label share into a proportion of the original training set.
    retained_share = label_share / config.TRAIN_SHARE
    
    # Create a new training mask with the same shape as the original, initially marking all segments as False.
    subset_mask = torch.zeros_like(original_train_mask)

    # Use the same random seed for every label availability level.
    # This ensures that smaller training subsets are contained within larger ones: every level shuffles each road
    # type in the same order and keeps the first part of it, so a smaller level keeps a shorter first part.
    generator = torch.Generator().manual_seed(seed)

    # Identify the unique road-type labels represented in the original training set and sort them in ascending order.
    road_types = y[original_train_mask].unique(sorted = True)

    # Select the same approximate proportion of training segments from each road type.
    for road_type in road_types:
        # Find the indices of segments belonging to the current road type within the original training set.
        indices = (original_train_mask & (y == road_type)).nonzero().flatten()
        
        # Randomly shuffle the segment indices using the seeded generator to ensure reproducible selection.
        shuffled_indices = indices[torch.randperm(len(indices), generator = generator)]

        # Calculate how many segments to retain for the current road type, ensuring at least one is retained.
        retained_count = max(1, round(len(indices) * retained_share))

        # Mark the selected segments as True in the subset mask, making their road-type labels available for training.
        subset_mask[shuffled_indices[:retained_count]] = True

    # Return the stratified training subset with the requested proportion of known road-type labels.
    return subset_mask

def create_evaluation_masks(graph, train_mask, val_mask):
    """Divide validation segments according to whether they have known neighbouring road types.

    NOTE: only the direct neighbours are checked. GraphSAGE has two layers, so it also sees its neighbours'
    neighbours, and through their neighbour label columns a segment can still get label information from two steps
    away. So "without_known_neighbours" means "no known DIRECT neighbours", not "no label information at all".
    Keep that in mind when describing the results.
    """
    # Calculate the neighbouring road-type features (one per road type, eight now) for every segment using only the labels available in the training mask.
    # This uses the same neighbouring label information that GraphSAGE receives during validation.
    shares = neighbour_label_shares(
        graph["edge_index"], graph["y"], train_mask, len(ROAD_CLASSES)
    )

    # Sum the neighbouring road-type features for each segment using sum(dim = 1).
    # A positive sum indicates that at least one immediate neighbour has a known road-type label.
    has_known_neighbours = shares.sum(dim = 1) > 0

    # Create three evaluation masks covering all validation segments, those without known neighbouring labels,
    # and those with at least one known neighbouring label.
    # The & operator ensures that only validation segments are included, while ~ negates the Boolean mask.
    return {
        "all": val_mask,
        "without_known_neighbours": val_mask & ~has_known_neighbours,
        "with_known_neighbours": val_mask & has_known_neighbours,
    }

def run_label_availability_study():
    """Train and evaluate GraphSAGE using different proportions of known road-type labels."""
    # Define the path where the experimental results will be saved as a CSV file.
    results_file = Path("artifacts/graphsage_label_availability_study.csv")

    # Load the road segments, road-type labels, and available trajectory information from the database.
    segments = load_segments()

    # Initialize the graph builder and retrieve the static components of the road-network graph.
    # The graph is constructed only once and reused across all label availability levels.
    builder = RoadGraphBuilder(segments)
    graph = builder.get_static_components()

    # Create the original training, validation, and test masks using the shared experimental settings.
    # This ensures that the validation and test sets remain unchanged across all label availability levels.
    masks = make_split_masks(
        graph, seed = config.SPLIT_SEED, strategy = config.STRATEGY,
        train_share = config.TRAIN_SHARE, val_share = config.VAL_SHARE,
    )

    # Extract the three partition masks from the dictionary returned by make_split_masks().
    original_train_mask = masks["train"]
    val_mask = masks["validation"]
    test_mask = masks["test"]

    # Identify the road-type labels represented among all segments with usable labels.
    # The same list of labels is used when evaluating every label availability level.
    labels = labels_in_data(graph["y"], graph["mask"])

    # Count the total number of segments with usable road-type labels.
    # Summing the Boolean mask counts its True values, while item() extracts the value from the tensor.
    labelled_count = int(graph["mask"].sum().item())

    # Ensure that both the original training set and the validation set contain at least one segment.
    # The any() method returns True if at least one value in a Boolean tensor is True.
    if not original_train_mask.any() or not val_mask.any():
        raise ValueError("The study requires nonempty training and validation sets.")

    # Retrieve the current GraphSAGE settings using saved_settings() and combine them with the shared experimental settings.
    # The ** operator unpacks the dictionary returned by saved_settings() into the new dictionary.
    settings = {
        **saved_settings(
            separate_coverage = SEPARATE_COVERAGE,
            num_layers = NUM_LAYERS,
        ),
        "input_features": graph["x"].shape[1] + len(ROAD_CLASSES),
        "model_seeds": " ".join(map(str, config.MODEL_SEEDS)),
        "split_seed": config.SPLIT_SEED,
        "split_strategy": config.STRATEGY,
        "original_train_share": config.TRAIN_SHARE,
        "val_share": config.VAL_SHARE,
        "validation_segments": int(val_mask.sum().item()),
        "test_segments": int(test_mask.sum().item()),
    }

    # Store the summarized results of every label availability level and evaluation subset.
    # Each dictionary added to this list will become a row in the resulting CSV file.
    experiment_rows = []

    # Display the experimental settings and the total number of training runs before beginning the study.
    print("\nGraphSAGE label availability study")
    print(f"Settings: {settings}")
    print(f"Label availability levels: {LABEL_AVAILABILITY_LEVELS}")
    print(f"Total training runs: {len(LABEL_AVAILABILITY_LEVELS) * len(config.MODEL_SEEDS)}")

    # Investigate each requested proportion of known road-type labels independently.
    for label_share in LABEL_AVAILABILITY_LEVELS:
        # Construct a stratified training subset containing the requested proportion of known road-type labels.
        # Only segments belonging to the original training set can be selected.
        train_mask = create_training_subset(
            graph["y"], original_train_mask, label_share, config.SPLIT_SEED
        )

        # Count the number of retained training segments and calculate their actual proportion of all labelled segments.
        # The actual proportion may differ slightly from the requested proportion due to rounding during stratified sampling.
        known_count = int(train_mask.sum().item())
        actual_share = known_count / labelled_count

        # Recalculate the feature standardization statistics using only the retained training segments.
        # The builder updates graph["x"] using the original Segment objects rather than previously standardized features.
        builder.standardize_features(segments, train_mask)

        # Calculate the class weights using only the road-type labels available in the current training subset.
        # This ensures that withheld labels do not influence the calculation of class weights.
        class_weights = compute_class_weights(
            graph["y"][train_mask], len(ROAD_CLASSES), config.CLASS_WEIGHT_POWER
        )

        # Divide the fixed validation set according to the availability of known neighbouring road-type labels.
        evaluation_masks = create_evaluation_masks(graph, train_mask, val_mask)

        # Create an empty list for each evaluation subset using a dictionary comprehension.
        # Each list will store the evaluation results obtained across the different model seeds.
        validation_results = {name: [] for name in evaluation_masks}

        # Store the epoch at which each training run achieved its best validation macro-F1 score.
        best_epochs = []

        # Display the requested label availability level and the number of retained training segments.
        # The .0% format converts the proportion into a percentage without decimal places.
        print(f"\nKnown label share: {label_share:.0%} ({known_count} segments)")

        # Display the number of validation segments belonging to each evaluation subset.
        # items() provides the name and corresponding Boolean mask of each subset.
        for name, mask in evaluation_masks.items():
            print(f"  {name}: {mask.sum().item()} validation segments")

        # Train GraphSAGE independently using each configured model seed.
        # The training subset, validation set, and hyperparameters remain fixed across all seeds for the current label availability level.
        for seed in config.MODEL_SEEDS:
            # Train GraphSAGE using the reduced training mask and the complete feature set.
            # The training function uses the reduced mask for both the training loss and the construction of neighbouring road-type features.
            # It returns the predictions for the graph and the epoch with the best validation macro-F1 score.
            # The two lines per epoch that train_graphsage prints are hidden (like in sweep_graphsage.py), otherwise
            # the study prints about 15,000 lines.
            with contextlib.redirect_stdout(io.StringIO()):
                predictions, best_epoch = train_graphsage(
                    graph, train_mask, val_mask, class_weights, labels, seed,
                    include_neighbour_labels = True,
                    separate_coverage = SEPARATE_COVERAGE,
                    num_layers = NUM_LAYERS,
                )

            # Record the best epoch of the current training run.
            best_epochs.append(best_epoch)

            # Reuse the predictions from the current training run to evaluate all three validation subsets.
            # This avoids training separate models for segments with and without known neighbouring road types.
            # NOTE: the validation set also chooses the best epoch, so these scores are slightly optimistic. That is
            # the same for every level, so the levels can still be compared, but mention it when reporting them.
            for name, mask in evaluation_masks.items():
                # Skip evaluation if the subset contains no segments, since classification metrics would be undefined.
                if not mask.any():
                    continue

                # Select the true labels and corresponding predictions belonging to the current evaluation subset.
                # The evaluate() function calculates macro-F1, accuracy, grouped macro-F1, and other classification metrics.
                scores = evaluate(
                    graph["y"][mask], predictions[mask], labels,
                    class_names = ROAD_CLASSES,
                )

                # Store the evaluation results of the current model seed in the corresponding subset's list.
                validation_results[name].append(scores)

                # Display the evaluation results and best epoch of the current model seed.
                # The .4f format displays the classification metrics with four decimal places.
                print(f"  Seed {seed}, {name}: macro-F1 {scores['macro_f1']:.4f}, "
                      f"accuracy {scores['accuracy']:.4f}, best epoch {best_epoch}")

        # Summarize the results of each evaluation subset after all model seeds have been evaluated.
        for name, mask in evaluation_masks.items():
            # Retrieve the evaluation results collected across all model seeds for the current subset.
            results = validation_results[name]

            # Calculate the mean and standard deviation of the classification metrics using summarize_runs().
            # If the subset was empty, no results are available and the summary is set to None.
            summary = summarize_runs(results) if results else None

            # Count how many segments of each road type are represented in the current evaluation subset.
            # torch.bincount() counts occurrences of each road-type index, while minlength ensures that all road types in ROAD_CLASSES are included.
            # Road types that are not represented in the subset receive a count of zero.
            class_counts = torch.bincount(graph["y"][mask], minlength = len(ROAD_CLASSES))

            # Construct a dictionary representing one row of the resulting CSV file.
            # Include the requested and actual label shares, subset support, experimental settings, and selected epochs.
            # map(str, best_epochs) converts the epoch numbers into strings, and join() combines them into a space-separated string.
            row = {
                "requested_label_share": label_share,
                "actual_label_share": actual_share,
                "known_labels": known_count,
                "labelled_segments": labelled_count,
                "evaluation_subset": name,
                "support": int(mask.sum().item()),
                **settings,
                "best_epochs": " ".join(map(str, best_epochs)),
            }

            # Record the mean, standard deviation, and individual scores across model seeds for each classification metric.
            for metric in ["macro_f1", "accuracy", "grouped_macro_f1"]:
                # Store the summarized metrics when results are available.
                # Otherwise, use None so that empty evaluation subsets are represented by blank CSV values rather than zero scores.
                row[f"{metric}_mean"] = summary[metric]["mean"] if summary else None
                row[f"{metric}_std"] = summary[metric]["std"] if summary else None

                # Format the individual scores with four decimal places and combine them into a space-separated string.
                row[f"{metric}_by_seed"] = " ".join(f"{result[metric]:.4f}" for result in results)

            # Record the number of evaluated segments belonging to each road type in separate CSV columns.
            # enumerate() provides both the road-type index and its corresponding name.
            # These counts help explain differences in macro-F1 when certain road types are underrepresented or absent.
            for index, road_type in enumerate(ROAD_CLASSES):
                row[f"support_{road_type}"] = int(class_counts[index].item())

            # Add the completed row to the list of experimental results.
            experiment_rows.append(row)

    # Create the directory in which the CSV file will be saved if it does not already exist.
    # parent retrieves the containing directory, parents = True creates missing parent directories,
    # and exist_ok = True prevents an error if the directory already exists.
    results_file.parent.mkdir(parents = True, exist_ok = True)

    # Open the CSV file in write mode using UTF-8 encoding.
    # Write mode replaces any existing file at the same path, while newline = "" prevents unwanted blank lines.
    with results_file.open("w", newline = "", encoding = "utf-8") as output:
        # Create a CSV writer that uses the dictionary keys from the first result row as column names.
        # DictWriter() writes dictionaries by matching their keys to the corresponding CSV columns.
        writer = csv.DictWriter(output, fieldnames = experiment_rows[0].keys())

        # Write the column names as the first row of the CSV file.
        writer.writeheader()

        # Write all collected experimental result dictionaries as individual CSV rows.
        writer.writerows(experiment_rows)

    # Display the path where the completed experimental results have been saved.
    print(f"\nSaved results to {results_file}")

# Execute the label availability study only when this file is run directly as a script.
# This prevents the experiments from starting automatically when the functions are imported by other modules or regression tests.
if __name__ == "__main__":
    run_label_availability_study()
