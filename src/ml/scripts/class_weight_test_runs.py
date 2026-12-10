# src/ml/scripts/class_weight_test_runs.py

"""
Trains GraphSAGE with other class weight powers than the final one, to see how the class weights change the
confusion matrix (report: Causes of Road Type Classification Errors).

Everything else is the same as in final_testrun_graphsage.py. The runs are saved in the database like the final runs,
so make_confusion_matrices.py can make a confusion matrix for each of them.

This is an analysis of the final model after it was chosen, not model selection: the test scores are not used to
change any setting.

Run with: python -m src.ml.scripts.class_weight_test_runs
"""

from src.ml import config, save_run
from src.ml.class_weights import compute_class_weights
from src.ml.data.road_graph_builder import ROAD_CLASSES
from src.ml.evaluation import evaluate
from src.ml.models.graphsage.train_graphsage import prepare_data, saved_settings, train_graphsage

# The final model uses 0.0, which is trained by final_testrun_graphsage.py, so only the other two are trained here
POWERS = [0.5, 1.0]

# Only one seed per power, because training is slow on a laptop. The seeds give almost the same scores (std about 0.0003)
SEEDS = [0]


if __name__ == "__main__":
    # The graph and split are the same for every power, so they are prepared once
    graph, train_mask, val_mask, test_mask, class_weights, labels = prepare_data()
    split_id = save_run.save_split(graph, {"train": train_mask, "validation": val_mask, "test": test_mask})

    for power in POWERS:
        # Changed in the config too, so the saved settings of the run show the power that was used
        config.CLASS_WEIGHT_POWER = power
        class_weights = compute_class_weights(graph["y"][train_mask], len(ROAD_CLASSES), power)

        for seed in SEEDS:
            run_id = save_run.start_run("GraphSAGE", seed, split_id, saved_settings())
            try:
                history = []
                predictions, best_epoch = train_graphsage(graph, train_mask, val_mask, class_weights, labels, seed,
                                                          history=history)
                result = evaluate(graph["y"][test_mask], predictions[test_mask], labels, class_names=ROAD_CLASSES)
                save_run.finish_run(run_id, graph, predictions, {"test": result}, history, best_epoch)
            except (Exception, KeyboardInterrupt):
                save_run.fail_run(run_id)
                raise

            print(f"Power {power}, seed {seed}: run {run_id}, best epoch {best_epoch}, "
                  f"test macro-F1 {result['macro_f1']:.4f}, accuracy {result['accuracy']:.4f}")
