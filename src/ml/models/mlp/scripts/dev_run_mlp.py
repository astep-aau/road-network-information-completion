# Development run: trains the MLP and scores it on the VALIDATION set. Use this while developing and tuning.
# The test set is never used here; see final_testrun_mlp.py.
#
# Run it from the repo root: python -m src.ml.models.mlp.scripts.dev_run_mlp

from src.ml.models.mlp.train_mlp import prepare_data, saved_settings, train_mlp
from src.ml.run_seeds import run_seeds


if __name__ == "__main__":
    # Training, scoring and saving are shared by every model, see src/ml/run_seeds.py
    run_seeds("MLP", prepare_data, train_mlp, saved_settings(), "validation")
