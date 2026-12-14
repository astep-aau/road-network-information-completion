# GraphSAGE settings. These are tuned on the validation set, so they may differ from the values other models use.
# Settings that must be the same for every model are in src/ml/config.py.
# The values below were selected through a full grid search using sweep_graphsage.py (30 Nov 2026).
# The grid search evaluated 16 hyperparameter configurations, each trained for 500 epochs with seeds 0, 1 and 2,
# resulting in 48 training runs. All configurations used the complete feature set and group hiding.
# The scores in the "Sweep:" notes are validation macro-F1.
# The highest-performing configuration achieved 0.8823 ± 0.0010 with hidden size 768.
# The selected configuration achieved 0.8821 ± 0.0003 with hidden size 512 and an accuracy of 0.8934.
# Hidden size 512 was selected because it achieved nearly identical performance at a lower computational cost.

# Hidden size: the number of learned values representing each road segment
# after each hidden GraphSAGE layer. Bigger can capture more patterns but
# is slower and may overfit more easily.
# Sweep: 512 (0.8760) and 768 (0.8759) achieved nearly identical mean scores across their respective configurations.
# Training with 512 hidden units took approximately 7.5 minutes per run compared to 12 minutes with 768.
WORKING_SPACE = 512

# Dropout is only active during training. It sets this share of values to zero, helping prevent overfitting.
# Sweep: 0.2 (0.8796) outperformed 0.0 (0.8724) in all 8 comparisons where the remaining hyperparameters were fixed.
DROPOUT = 0.2

# How big each weight change is: too big and training jumps around, too small and it learns very slowly.
# Sweep: 0.01 (0.8772) outperformed 0.02 (0.8747) in all 8 comparisons where the remaining hyperparameters were fixed.
LEARNING_RATE = 0.01

# Weight decay pulls the weights towards zero during optimization, encouraging smaller weights and reducing overfitting.
# 0 means no weight decay. Previous fine-tuning experiments showed that introducing weight decay reduced performance,
# so it was kept fixed at 0 throughout the full grid search.
WEIGHT_DECAY = 0

# How often the validation set is checked during training: every this many epochs (and after the last epoch). The
# best epoch is chosen from the checked epochs only. Checking requires an additional forward pass over the whole graph,
# so checking less often makes training faster. 1 checks after every epoch.
VALIDATE_EVERY = 1

# Group hiding (the "label trick", Wang et al. 2021, https://arxiv.org/abs/2103.13355).
# Every training segment is predicted once per epoch without access to its own label through neighbour label features.
#
# More groups: fewer labels hidden at a time (closer to the real situation), but slower, because each group requires
#              a separate forward pass, backward pass and weight update.
# Fewer groups: faster, but more labels are hidden, so the shares in training look less like when predicting.
# Must be at least 2: with 1 group every training label would be hidden, and the shares would always be 0.
#
# The same group-based training schedule is retained when neighbour label features are disabled during the ablation
# study, ensuring that the number of weight updates per epoch remains unchanged across feature sets.
GROUPS = 5

# Number of GraphSAGE layers, including the output layer.
# 2 layers: one hidden layer and one output layer.
# 3 layers: two hidden layers and one output layer.
# The Sprint 5 depth study showed that three layers improved classification
# performance at both investigated label availability levels.
NUM_LAYERS = 3

# Controls how neighbouring road-type information is represented.
# False: 8 neighbouring road-type features (18 total input features).
# True: 8 neighbouring road-type proportions and a separate known-label
#       coverage feature (19 total input features).
# The Sprint 5 feature representation study favoured the original representation.
SEPARATE_COVERAGE = False
