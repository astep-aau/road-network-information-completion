# Tests

```
tests/
├── unit/               # No database needed, CI runs these on every PR
│   ├── api/
│   ├── db/
│   └── ml/             # needs requirements-ml.txt
└── integration/        # Real Postgres, skipped unless TEST_DATABASE_URL is set
    ├── conftest.py     # Database fixtures (rolled back session, fake segments, ...)
    ├── api/
    ├── db/
    └── ml/
```

Inside `unit/` and `integration/`, the folders match `src/`, so the tests for `src/ml/data/split_graph.py` are in
`tests/unit/ml/data/test_split_graph.py`.

Where does a new test go?
- It does not need a database (or the database is mocked): `unit/`
- It needs a real database: `integration/`

## Running the tests

Install `requirements-dev.txt` and `requirements-ml.txt` first (see the [root README](../README.md#getting-started)).

```bash
pytest                                  # all tests
pytest tests/unit                       # only the unit tests
pytest tests/integration                # the integration tests, against TEST_DATABASE_URL from .env
                                        # (every test is rolled back, so nothing is changed)
pytest tests/unit/api/test_health_routes.py                        # one file
pytest tests/unit/api/test_health_routes.py::test_health_liveness  # one test
```

Every run also prints a coverage report: which lines in `src/` the tests never ran (set in `pyproject.toml`).

See [best_practices.md](best_practices.md) for how to write tests.
