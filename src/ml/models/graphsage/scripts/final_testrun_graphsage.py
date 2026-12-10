# Final test run: trains GraphSAGE and scores it on the TEST set. Run this only ONCE, at the very end, after all
# settings are chosen on the validation set with dev_run_graphsage.py. If the test score is used to change anything,
# it no longer shows how well the model does on unseen data (report: Evaluation Protocol).
#
# The model is trained again instead of loaded from a file. The seeds are fixed, so these are the same models as in
# the development run. Like the development run, it uses every seed and reports the mean and standard deviation.
#
# Run it from the repo root: python -m src.ml.models.graphsage.scripts.final_testrun_graphsage

from src.ml.models.graphsage.train_graphsage import prepare_data, saved_settings, train_graphsage
from src.ml.run_seeds import run_seeds


if __name__ == "__main__":
    # Training, scoring and saving are shared by every model, see src/ml/run_seeds.py
    run_seeds("GraphSAGE", prepare_data, train_graphsage, saved_settings(), "test")
