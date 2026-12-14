# Development run: trains GraphSAGE and scores it on the VALIDATION set. Use this while developing and tuning.
# The test set is never used here; see final_testrun_graphsage.py.
#
# Run it from the repo root: python -m src.ml.models.graphsage.scripts.dev_run_graphsage

"""Imports"""
from src.ml.models.graphsage.train_graphsage import prepare_data, saved_settings, train_graphsage
from src.ml.run_seeds import run_seeds

if __name__ == "__main__":
    # Training, scoring and saving are shared by every model, see src/ml/run_seeds.py
    run_seeds("GraphSAGE", prepare_data, train_graphsage, saved_settings(), "validation")
