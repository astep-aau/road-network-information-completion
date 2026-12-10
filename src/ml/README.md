# Machine Learning

Model training for road type prediction.

## Structure

Code you run with `python -m` lives in a `scripts/` folder. Everything else is code the scripts import.

```
src/ml/
├── data/
│   ├── database_loader.py      # Loads the road network and the labels from the database into road segments
│   ├── road_graph_builder.py   # Builds the line graph (road segments as nodes) and node features
│   └── split_graph.py          # Splits the labelled segments into train, validation and test, random or spatial (shared by all models)
├── models/
│   ├── majority/
│   │   └── scripts/
│   │       └── run_majority.py # Majority-class baseline: always predicts the most frequent training road type
│   ├── mlp/
│   │   ├── mlp_config.py       # MLP settings (hidden size, dropout, learning rate)
│   │   ├── mlp_model.py        # The MLP model: same shape as GraphSAGE, but only uses each segment's own features
│   │   ├── train_mlp.py        # Prepares the data and trains the MLP (used by the two run scripts)
│   │   └── scripts/
│   │       ├── dev_run_mlp.py       # Development run: trains the MLP and scores it on the validation set
│   │       ├── final_testrun_mlp.py # Final run: scores the MLP on the test set, only once at the very end
│   │       └── sweep_mlp.py         # Hyperparameter sweep for the MLP
│   └── graphsage/
│       ├── graphsage_config.py # GraphSAGE settings (hidden size, dropout, learning rate)
│       ├── graphsage_model.py  # The GraphSAGE model
│       ├── train_graphsage.py  # Prepares the data and trains GraphSAGE (used by the two run scripts)
│       └── scripts/
│           ├── dev_run_graphsage.py       # Development run: trains GraphSAGE and scores it on the validation set
│           ├── final_testrun_graphsage.py # Final run: scores GraphSAGE on the test set, only once at the very end
│           └── sweep_graphsage.py         # Hyperparameter sweep for GraphSAGE
├── scripts/
│   ├── ablation_study.py       # Feature ablation study for the MLP and GraphSAGE
│   └── label_availability_study.py  # GraphSAGE with fewer and fewer known labels
├── class_weights.py            # Shared class weights for the loss, so rare road types count more
├── config.py                   # Settings shared by all models (split, seeds, epochs)
├── device.py                   # Picks the GPU or the CPU to train on
├── evaluation.py               # Shared evaluation: macro-F1, accuracy, per-class and grouped scores
├── run_seeds.py                # Trains, scores and saves a model once per seed (used by every dev and final run script)
└── save_run.py                 # Saves the runs (settings, training curve, scores, predictions) in the database
```

## Data

The road network and the labels are read from the database (`public.osm_edges` and
`attribute_prediction.segment_label`), and the traffic features from the `traversal` table, using `DATABASE_URL`
from `.env`. So before training, the database needs the map, the labels and the trips: follow the
[Getting started steps in the root README](../../README.md#getting-started).

## Features

Every segment gets 18 input features (columns of `x` in the graph builder):

| Column | Feature | From |
|---|---|---|
| 0 | log of the length | the map |
| 1 | curvature (0 = straight) | the map |
| 2 | one-way (0 or 1, not standardised) | the map |
| 3 | degree (number of connected segments) | the map |
| 4 | log(1 + number of traversals) | the taxi trips |
| 5 | has traffic (0 or 1, not standardised) | the taxi trips |
| 6 | average speed (m/s) | the taxi trips |
| 7 | average acceleration when entering the segment (m/s²) | the taxi trips |
| 8 | standard deviation of the speed (m/s) | the taxi trips |
| 9 | share of traversals slower than 2 m/s (stopped or crawling) | the taxi trips |
| 10–17 | share of the neighbours that are training segments of each road type (one column per type in `ROAD_CLASSES`, not standardised) | the training labels |

The traffic of both directions of a two-way road is added together. Only about 44 % of the segments have
traffic. For the others, speed and acceleration are unknown and get 0 after standardising (the training
mean), and column 5 tells the model they are missing. Accelerations above 10 m/s² are skipped as GPS noise.

The neighbour labels (columns 10–17) are added after the split by `add_neighbour_label_features`, and only use
the labels of the training segments, so the validation and test labels are never seen. A segment's own label is
not used either.

GraphSAGE makes the neighbour label columns itself while training, with group hiding (the "label trick" from
[Wang et al. 2021](https://arxiv.org/abs/2103.13355)). Every epoch the training segments are split into `GROUPS`
random groups (set in `graphsage_config.py`, default 10). For each group, the columns are built with that group's
labels hidden, and the loss is only computed on that group. So a training segment never sees its own label through
its neighbours, just like a segment whose label is really missing. For validation and the predictions, all the
training labels are used. The MLP only sees each segment's own row, so it uses the columns
from `add_neighbour_label_features` directly.

Loading the traffic takes about a minute, because it goes through all 34 million traversals. Training outputs go in
`artifacts/`, which is git-ignored.

## Running GraphSAGE

From the repository root:

```bash
python -m src.ml.models.graphsage.scripts.dev_run_graphsage
```

Only once, at the very end, after all settings are chosen on the validation set:

```bash
python -m src.ml.models.graphsage.scripts.final_testrun_graphsage
```

## Running the MLP

The MLP is the non-graph counterpart of GraphSAGE: same layers, training loop, class weights and seeds, but it never looks at connected segments. Comparing the two shows how much the graph structure helps.

```bash
python -m src.ml.models.mlp.scripts.dev_run_mlp
```

Only once, at the very end:

```bash
python -m src.ml.models.mlp.scripts.final_testrun_mlp
```

## Running the majority-class baseline

```bash
python -m src.ml.models.majority.scripts.run_majority
```

It has no randomness and nothing to tune, so it runs once and is scored on both the validation and the test set. Every model should clearly beat its macro-F1.

## Hyperparameter sweeps

A sweep trains a model with every combination of the values in `SWEEP` at the top of the script (a grid search),
with several seeds each, and scores them on the validation set only. Use the best combination in the model's
config file.

```bash
python -m src.ml.models.graphsage.scripts.sweep_graphsage   # saves the table to RESULTS_FILE in artifacts/
python -m src.ml.models.mlp.scripts.sweep_mlp               # can be stopped and started again, it skips finished combinations
```

The sweeps do not save their runs in the database.

## Ablation study

Trains the MLP and GraphSAGE with only some of the feature columns (`FEATURE_SETS` in the script), with the same
hyperparameters each time, to see how much each kind of feature helps. Scored on the validation set.

```bash
python -m src.ml.scripts.ablation_study   # saves artifacts/mlp_ablation_study.csv and artifacts/graphsage_ablation_study.csv
```

Set `MODEL` in the script to `"mlp"` or `"graphsage"` to run only one of them.

## Label availability study

Trains GraphSAGE with fewer and fewer known labels (60 %, 40 %, 20 %, 10 % and 5 % of the labelled segments,
`LABEL_AVAILABILITY_LEVELS` in the script), with the same validation and test sets each time. The validation set is
also split into segments with and without a known direct neighbour, to see how much the neighbour labels help.

```bash
python -m src.ml.scripts.label_availability_study   # saves artifacts/graphsage_label_availability_study.csv
```

## Training on the GPU

GraphSAGE and the MLP train on an NVIDIA GPU when PyTorch can see one, and fall back to the CPU otherwise (`src/ml/device.py`). Each run prints the device it uses, e.g. `Training GraphSAGE with seed 0 on cuda (NVIDIA GeForce RTX 4060)`.

`pip install torch` gives a CPU-only build on Windows, so to use the GPU, replace it with a CUDA build (pick the CUDA version for your driver at https://pytorch.org/get-started/locally/):

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

Set the environment variable `ML_DEVICE` to choose the device yourself, e.g. `ML_DEVICE=cpu python -m ...` or
`ML_DEVICE=cuda`. The tests always run on the CPU.

GPU results can differ slightly between runs with the same seed, because some GPU operations (adding up neighbour features) do not always add in the same order. Use the CPU when you need results that match exactly.

## Configuration

- `src/ml/config.py` holds the settings that must be the same for every model (train/validation share, split strategy and seed, model seeds, number of epochs, class weights), so results can be compared fairly.
- `SAVE_RUNS` in `src/ml/config.py` turns saving the runs in the database on or off (see `save_run.py`).
- Each model has its own config file in its folder for the settings that are tuned on the validation set (e.g. `src/ml/models/graphsage/graphsage_config.py`).

## Adding a model

Give each model its own folder in `models/` with a model file, its run scripts in a `scripts/` folder and its own config file (e.g. `graphsage_config.py`), like `models/graphsage/`. Use the shared settings from `src/ml/config.py` and score the predictions with `evaluate()` from `src/ml/evaluation.py`, always with the same list of road types, so the results are comparable.