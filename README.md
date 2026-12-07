# Road Network Information Completion

Road type prediction for road network segments, combining graph machine learning with a production-ready API microservice.

This README is enough to set up and run the whole project. The READMEs in each folder go into more detail.

## Requirements

- Python 3.13 (the same version as CI and the Docker image)
- Docker with the compose plugin, for the database
- At least 6 GB of free disk space for the dataset

## Getting started

### 1. Get the code

The database runs from the [astep-aau/Database](https://github.com/astep-aau/Database) repo. Clone it next to this
repo, in a folder called `data`:

```bash
git clone https://github.com/astep-aau/road-network-information-completion.git
git clone https://github.com/astep-aau/Database.git data
cd road-network-information-completion
```

### 2. Install the Python packages

A virtual environment (`.venv`) keeps this project's packages apart from your other projects, so the exact versions
in the requirements files never clash with anything else on your machine.

```bash
python3.13 -m venv .venv               # on Windows: py -3.13 -m venv .venv
source .venv/bin/activate              # on Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -r requirements-ml.txt
```

| File | What it installs | Needed for |
|---|---|---|
| `requirements.txt` | FastAPI, SQLAlchemy, ... | the API (the only file in the Docker image) |
| `requirements-dev.txt` | `requirements.txt` + pytest | running the tests |
| `requirements-ml.txt` | `requirements.txt` + torch, torch_geometric | training the models and the unit tests in `tests/unit/ml/` |

### 3. Start the database

The data repo starts PostGIS, creates the tables (migrations) and imports the map and the taxi data. The first time
it downloads the dataset, which takes a while.

```bash
(cd ../data && cp .env.example .env && docker compose up -d --build)
```

`up -d` returns at once, while the import keeps running in the background. Wait until it is done before step 5:

```bash
(cd ../data && docker compose logs -f get-data)   # follows the import, stops by itself when it is done
```

### 4. Connect to it

```bash
cp .env.example .env                   # the defaults are for the local database
python -m src.db.scripts.check_connection
```

### 5. Fill in the labels and trips

Only needed once per database (both are safe to run again):

```bash
python -m src.db.scripts.create_road_type_labels   # the road type of every segment, which the models learn
python -m src.db.scripts.create_trips              # taxi trips per segment, used for the traffic features
```

## Running

### API

```bash
uvicorn src.api.main:app --reload
```

Open http://localhost:8000/docs to try the endpoints. See [src/api/README.md](src/api/README.md).

### Machine learning

```bash
python -m src.ml.models.graphsage.scripts.dev_run_graphsage   # GraphSAGE, scored on the validation set
python -m src.ml.models.mlp.scripts.dev_run_mlp               # MLP, scored on the validation set
python -m src.ml.models.majority.scripts.run_majority         # baseline: always the most common road type
```

The final test runs, the hyperparameter sweeps and the ablation study are in [src/ml/README.md](src/ml/README.md).

### Tests

```bash
pytest tests/unit                      # no database needed, CI runs these on every PR
pytest tests/integration               # needs the database (TEST_DATABASE_URL in .env), every test is rolled back
```

The integration tests are only skipped when `TEST_DATABASE_URL` is not set. `.env.example` sets it, so if the database
is not running, they fail with connection errors: start it first (step 3).

Every run also prints a coverage report: which lines in `src/` the tests never ran (set in `pyproject.toml`).

See [tests/README.md](tests/README.md) for where new tests go.

## Repository structure

Code you run with `python -m` is in a `scripts/` folder. Everything else is code the scripts import.

```
road-network-information-completion/
├── src/
│   ├── api/                    # FastAPI microservice (see src/api/README.md)
│   │   ├── routes/             # API endpoints
│   │   ├── main.py             # The app
│   │   └── schemas.py          # Pydantic request/response models
│   ├── db/                     # Data layer: connection, ORM models, repositories (see src/db/README.md)
│   │   ├── models/             # One class per table
│   │   ├── repositories/       # The functions that read and write data
│   │   ├── road_type_labels.py # The road types and the label rule
│   │   └── scripts/            # check_connection, create_road_type_labels, create_trips
│   └── ml/                     # Model training (see src/ml/README.md)
│       ├── data/               # Loading the road network and building the graph
│       ├── models/             # One folder per model (graphsage/, mlp/, majority/), each with scripts/
│       ├── scripts/            # ablation_study
│       ├── config.py           # Settings shared by all models
│       └── evaluation.py       # Shared evaluation (macro-F1 etc.)
├── tests/
│   ├── unit/                   # No database needed, same folders as src/
│   └── integration/            # Need a real database, same folders as src/
├── artifacts/                  # Trained models, results and logs (git-ignored)
├── k8s/                        # Kubernetes manifests
├── .github/workflows/          # CI/CD pipelines
├── requirements.txt            # API dependencies
├── requirements-dev.txt        # Test dependencies
└── requirements-ml.txt         # ML dependencies
```

## Database

The database is PostGIS. The data repo owns the migrations (the tables), so this repo never creates tables itself.
When the API starts, it checks that the migrations it needs have run, and it does not start if not.

Everything uses the `DATABASE_URL` setting. It is read from an environment variable first, and if that is not set,
from `.env`. `.env` is not in git and not in the Docker image, so local settings never end up on the server.

| Where | Where DATABASE_URL comes from | Database |
|---|---|---|
| Your machine | `.env` (copy from `.env.example`) | local Docker database on `localhost:5432` |
| Your machine, against the server | `.env` with port 5433 + `kubectl port-forward` | server database |
| Server (Kubernetes) | the secret `db-secret` | `dataset-postgres` in namespace `main` |

### Using the server database from your machine

Needs a kubeconfig for the cluster (ask the group).

```bash
kubectl port-forward svc/dataset-postgres -n main 5433:5432   # keep this terminal open
```

Then set `DATABASE_URL=postgresql+asyncpg://USER:PASSWORD@localhost:5433/data` in `.env` and run
`python -m src.db.scripts.check_connection`. The username and password are in the secret `postgres-secret` in
namespace `main`. Change the port back to 5432 to use the local database again.

See [src/db/README.md](src/db/README.md) for the data layer and how to use it.

## Deployment

Every push to `main` builds the API's Docker image, pushes it to `ghcr.io/astep-aau/road-network-information-completion`
and deploys it to Kubernetes (namespace `cs-25-sw-5-06`, service `road-network-information-completion-service`).
The API reads `DATABASE_URL` from the secret `db-secret`.

See [src/api/README.md#deployment](src/api/README.md#deployment) for the pipeline and how to set the secret.

## License

See [LICENSE](LICENSE) file for details.
