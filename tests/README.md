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

# Run all tests
```bash
pytest
```

# Run only the unit tests
```bash
pytest tests/unit -v
```

# Run the integration tests against your local database
# (TEST_DATABASE_URL from .env; every test is rolled back, so nothing is changed)
```bash
pytest tests/integration -v
```

# Run with coverage report
```bash
pytest --cov
```

# Run specific test file
```bash
pytest tests/unit/api/test_health_routes.py
```

# Run specific test function
```bash
pytest tests/unit/api/test_health_routes.py::test_health_liveness
```

See [best_practices.md](best_practices.md) for how to write tests.
