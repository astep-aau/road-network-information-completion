# src/ml/models/mlp/mlp_config.py

# MLP settings selected through the Sprint 4 grid search using all 18 input features.
# Settings that must be the same for every model are in src/ml/config.py.

# Hidden size: after the first layer, each road segment is described by this many learned numbers,
# which the second layer uses to score the road types.
WORKING_SPACE = 512

# Dropout is only active during training. It sets this share of values to zero,
# so the model learns patterns instead of memorising the training roads.
DROPOUT = 0.0

# How big each weight change is: too big and training jumps around, too small and it learns very slowly.
LEARNING_RATE = 0.02