# Trains a model once per seed, scores it on the validation or the test set and saves every run in the database.
# Shared by the dev_run_* and final_testrun_* scripts of every model, so they all train, score, save and print in
# exactly the same way, and a fix here reaches all of them.
#
# evaluation and save_run are used as modules (evaluation.evaluate instead of importing evaluate), so the tests can
# replace their functions with stand-ins.

from src.ml import config, evaluation, save_run
from src.ml.data.road_graph_builder import ROAD_CLASSES

# For each set that can be scored: the name printed in the summary, and the partition name it is saved under
SCORED_SETS = {"validation": ("Validation", "val"), "test": ("Test", "test")}


def run_seeds(architecture, prepare_data, train, settings, scored_set):
    """
    Prepares the data once, then trains and scores the model once per seed in config.MODEL_SEEDS, and prints the mean
    and standard deviation over the seeds.

    architecture: The model name saved with every run, e.g. "GraphSAGE".
    prepare_data: The model's prepare_data function (from its train_*.py).
    train:        The model's training function, e.g. train_graphsage.
    settings:     The model's saved_settings(), saved with every run so it can be trained again.
    scored_set:   "validation" while developing (dev_run_*), "test" only once at the very end (final_testrun_*).
    """
    set_name, partition = SCORED_SETS[scored_set]

    # The data is the same for every seed, so it is prepared once
    graph, train_mask, val_mask, test_mask, class_weights, labels = prepare_data()
    scored_mask = val_mask if scored_set == "validation" else test_mask

    # Save the split in the database (or find the same one saved before), so every run points to the segments it was
    # trained and scored on. This is the only place the test mask is used besides scoring the final run.
    split_id = save_run.save_split(graph, {"train": train_mask, "validation": val_mask, "test": test_mask})

    # One evaluate() result per seed. Every seed gives different random starting weights and a different dropout
    # pattern, so the scores differ a little from run to run.
    results = []

    for seed in config.MODEL_SEEDS:
        # Saved with status "running" first, so a run that crashes or is stopped can be seen in the database
        run_id = save_run.start_run(architecture, seed, split_id, settings)
        try:
            # The training curve, filled in by the training function: one row per epoch
            history = []
            # Training and the choice of epoch only get the training and validation sets, also in the final run, so
            # the test set can never influence the model
            predictions, best_epoch = train(graph, train_mask, val_mask, class_weights, labels, seed, history=history)

            # Score this seed's predictions on the chosen set with the shared evaluation function
            result = evaluation.evaluate(graph["y"][scored_mask], predictions[scored_mask], labels,
                                         class_names=ROAD_CLASSES)
            results.append(result)

            # Save the settings, the training curve, the scores and the predictions of every segment
            save_run.finish_run(run_id, graph, predictions, {partition: result}, history, best_epoch)
        except (Exception, KeyboardInterrupt):
            # KeyboardInterrupt is Ctrl+C, which is not an Exception
            save_run.fail_run(run_id)
            raise

        print(f"Seed {seed}: best epoch {best_epoch}, {set_name.lower()} macro-F1 {result['macro_f1']:.4f}, "
              f"grouped macro-F1 {result['grouped_macro_f1']:.4f}, accuracy {result['accuracy']:.4f}")

    # Mean and standard deviation over the seeds. The standard deviation shows how much the result depends on the seed:
    # a difference between two settings only counts if it is clearly bigger than this.
    # Macro-F1 is the main metric. Grouped macro-F1 scores only the coarse categories (highways, main roads,
    # minor roads), and accuracy is shown for comparison with the majority-class baseline. Per-class scores and the
    # confusion matrices show which road types the model mixes up.
    print(evaluation.format_summary(evaluation.summarize_runs(results), set_name))
