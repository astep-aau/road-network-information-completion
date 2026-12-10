# Settings shared by all models. Every model must use the same values, so their results can be compared fairly.
# Settings that belong to one model (and are tuned on the validation set) are in that model's own config file,
# e.g. src/ml/models/graphsage/graphsage_config.py.

# Shares of the labelled segments used for training and validation. The test share is the rest
# (1 - TRAIN_SHARE - VAL_SHARE).
TRAIN_SHARE = 0.6
VAL_SHARE = 0.2

# How the segments are split into train, validation and test: "random" or "spatial" (see src/ml/data/split_graph.py)
STRATEGY = "random"

# The same seed always gives the same split
SPLIT_SEED = 42

# Every model is trained once per seed, and the results are printed as mean and standard deviation over the runs,
# so one lucky or unlucky start does not decide the score. A seed fixes the starting weights, so a run can be repeated.
# Kept separate from SPLIT_SEED, so every seed trains on the same split.
AMOUNT_OF_SEEDS = 3
# The seeds 0, 1, ..., AMOUNT_OF_SEEDS - 1. With 3 seeds, list(range(3)) gives [0, 1, 2].
MODEL_SEEDS = list(range(AMOUNT_OF_SEEDS))

# Number of training epochs. Each epoch runs the model on the whole graph once and changes the weights once.
EPOCHS = 500

# Controls how strongly the class weights in the loss favour rare road types.
# 1 gives the full inverse-frequency weights, 0.5 their square root, and 0 no weighting.
# The Sprint 4 grid searches showed that disabling class weighting improved
# validation macro-F1 for both selected model configurations.
CLASS_WEIGHT_POWER = 0.0

# Save every run of the GraphSAGE and MLP run scripts (dev_run_* and final_testrun_*) in the database: the settings,
# the training curve, the scores and the predictions (see src/ml/save_run.py). Set it to False to train without a
# database.
SAVE_RUNS = True
