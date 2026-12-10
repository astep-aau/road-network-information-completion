# Road-Network-Information-Completion API Microservice

A FastAPI service that reads the road network database (segments, labels, training runs, metrics and predictions) so a front end can show it. Built for deployment on Kubernetes with automated CI/CD pipelines.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Local Development](#local-development)
- [API Documentation](#api-documentation)
- [Database Schema](#database-schema)
- [Testing](#testing)
- [Deployment](#deployment)
- [Environment Variables](#environment-variables)

## Overview

This service provides a read-only REST API for a web page that shows:
- A map of the road segments, where the segments without a road type (the missing values) stand out
- The results of a model run: the predicted road types on the map, the scores and the training curve

The ML scripts write to the database themselves through the repositories in [src/db](../db/README.md).
The API uses the same repositories to read the data.

## Features

- **Async FastAPI** - High-performance async API with SQLAlchemy 2.0
- **PostgreSQL** - Production database with connection pooling
- **Testing** - Unit tests with a fake database session, and endpoint tests against a real Postgres database (rolled back after each test)
- **CORS** - Any front end can call the API from the browser (GET only)
- **Health Checks** - Kubernetes liveness/readiness probes with DB validation
- **Logging** - Debug logs locally, info logs on the cluster (set with `ENV`)
- **CI/CD** - Automated testing, building, and deployment via GitHub Actions
- **Kubernetes Deployment** - Production-ready manifests with resource limits

## Architecture

```
src/api/
├── main.py                 # FastAPI app with middleware, CORS and exception handlers
├── schemas.py              # Pydantic response models
└── routes/                 # API endpoint definitions
    ├── map.py              # GET /map/... (GeoJSON for the web page)
    ├── runs.py             # GET /runs/...
    └── health.py
```

The routes get a session with `Depends(get_session)` and use the repositories from `src/db`.
There is no separate service layer, because the repositories already do the database work.

## Local Development

Set up the project first with the [root README](../../README.md#getting-started): Python, the packages, the
database and `.env`. Then:

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

- API: http://localhost:8000
- Interactive docs: http://localhost:8000/docs
- OpenAPI schema: http://localhost:8000/openapi.json

To use the server database instead of the local one, see
[the root README](../../README.md#using-the-server-database-from-your-machine).

## API Documentation

### Map

- `GET /map/road-types` - The road type classes (`class_id`, `name`, `category`)
- `GET /map/missing?run_id=` - All segments without a label as GeoJSON, with `predicted` if `run_id` is given
- `GET /map/segments?min_lon=&min_lat=&max_lon=&max_lat=&run_id=` - All segments in the box as GeoJSON
  (at most 20000), with `label` (null if missing) and `predicted`

### Runs

- `GET /runs/` - All training runs, newest first
- `GET /runs/{run_id}` - One run with its `epochs` (training curve) and `metrics` (scores)

Example of calling it from a front end:

```js
const missing = await fetch("http://localhost:8000/map/missing?run_id=1").then(r => r.json());
const runs = await fetch("http://localhost:8000/runs/").then(r => r.json());
```

### Health Checks

- `GET /health/` - Basic health check
- `GET /health/live` - Kubernetes liveness probe
- `GET /health/ready` - Kubernetes readiness probe (validates DB connection)

For detailed API documentation, run the server and visit `/docs`.

## Database Schema

The database schema is owned by the migrations in the [astep-aau/Database](https://github.com/astep-aau/Database) repo; the API never creates
tables. The models and repositories for it are in [src/db](../db/README.md).

## Testing

### Running Tests

```bash
pytest tests/unit/api tests/integration/api      # all API tests, with a coverage report
```

### Test Structure

- `tests/unit/api/` - every route and `main.py`, with a fake database session, so no Postgres is needed
- `tests/integration/api/test_map_routes.py`, `test_run_routes.py` - need `TEST_DATABASE_URL` (skipped without it).
  They use the rolled back session from `tests/integration/conftest.py`, so they do not change your database.

See [tests/README.md](../../tests/README.md) for more details.

## Deployment

### CI/CD Pipeline

The project uses GitHub Actions for automated deployment:

#### Pull Request Workflow
`.github/workflows/pr-build-and-test.yml`
- Runs tests on every PR to `main`
- Builds Docker image
- Blocks merge if tests fail

#### Deployment Workflow
`.github/workflows/deploy.yml`
- Triggers on push to `main`
- Builds and pushes Docker image to `ghcr.io`
- Deploys to Kubernetes (cs-25-sw-5-06 namespace)
- Tags images with `:latest` and `:{git-sha}`

### Kubernetes Deployment

**Resources:**
- CPU: 300m request / 600m limit
- Memory: 512Mi request / 1Gi limit
- Replicas: 1, Recreate strategy: the old pod stops before the new one starts, so the namespace quota is
  never exceeded (the API is down for a moment on every deploy)

**Manifests:**
- `k8s/deployment.yaml` - Main deployment configuration
- `k8s/service.yaml` - ClusterIP service (port 80 → 8000)
- `k8s/secret.yaml` - Database credentials (git-ignored, copy it from `k8s/secret.example.yaml`)

**Access:**
- Within cluster: `http://road-network-information-completion-service`
- Other namespaces: `http://road-network-information-completion-service.cs-25-sw-5-06`

### Setting DATABASE_URL on the server

The API on the server reads `DATABASE_URL` from the Kubernetes secret `db-secret`. It is not pushed
with the code, you create it once with kubectl (and again only if the password changes):

```bash
kubectl create secret generic db-secret -n cs-25-sw-5-06 \
  --from-literal=DATABASE_URL='postgresql+asyncpg://USER:PASSWORD@dataset-postgres.main.svc.cluster.local:5432/data'
```

If it already exists, delete it first with `kubectl delete secret db-secret -n cs-25-sw-5-06`. Then
restart the API so it reads the new value:

```bash
kubectl rollout restart deployment/road-network-information-completion -n cs-25-sw-5-06
```

You can also copy `k8s/secret.example.yaml` to `k8s/secret.yaml` (git-ignored), fill it in and run
`kubectl apply -f k8s/secret.yaml`.

### Manual Deployment

```bash
# Build Docker image
docker build -t ghcr.io/astep-aau/road-network-information-completion:latest .

# Push to registry
docker push ghcr.io/astep-aau/road-network-information-completion:latest

# Deploy to Kubernetes (requires kubeconfig)
kubectl apply -f k8s/deployment.yaml -n cs-25-sw-5-06
kubectl apply -f k8s/service.yaml -n cs-25-sw-5-06
```

## Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `DATABASE_URL` | PostgreSQL connection string (`postgresql+asyncpg://...`) | - | Yes |
| `DEBUG` | Enable SQL query logging | `false` | No |
| `DB_CHECK_MIGRATIONS` | Check on startup that the database has run the expected migration | `true` | No |
| `ENV` | Environment (local/cluster), sets the log level | `local` | No |

Settings are read from the environment first, then from `.env` (see `src/db/config.py`).

### Example Configurations

**Local Development:**
```bash
DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/data
DEBUG=true
```

**Cluster (Kubernetes):** `DATABASE_URL` comes from the `db-secret` secret (see `k8s/secret.example.yaml`)
and points at `dataset-postgres.main.svc.cluster.local:5432`, the database service in namespace `main`.
```yaml
env:
  - name: ENV
    value: "cluster"
  - name: DEBUG
    value: "false"
  - name: DATABASE_URL
    valueFrom:
      secretKeyRef:
        name: db-secret
        key: DATABASE_URL
```
