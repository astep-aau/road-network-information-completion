import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import health, map, runs
from src.db.config import settings
from src.db.engine import check_database, engine
from src.db.exceptions import NotFoundError

# On the server (k8s/deployment.yaml sets ENV=cluster) only INFO and up, so the cluster logs are not flooded.
# Locally also DEBUG messages, e.g. from the health checks.
logging.basicConfig(
    level=logging.INFO if os.getenv("ENV") == "cluster" else logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs when the API starts and stops: FastAPI runs the code before yield at startup, and the code after yield
    at shutdown. Given to FastAPI(lifespan=...) below."""
    # Startup: the tables are made by the migrations in the data repo, so we only check that
    # the database is there and up to date (the API stops with an error if not).
    # Skipped for SQLite, which CI uses for the unit tests and which does not have our tables.
    if settings.db_check_migrations and not settings.database_url.startswith("sqlite"):
        logger.info("Application startup - checking the database")
        await check_database()
        logger.info("Database is ready")
    yield
    # Shutdown: Close connections
    logger.info("Application shutdown - closing database connections")
    await engine.dispose()
    logger.info("Database connections closed")


app = FastAPI(title="Road-Network-Information-Completion API", lifespan=lifespan)

# Lets a front end on another address (e.g. a dev server on localhost:5173) call the API.
# The API only reads data, so it is fine to allow every origin.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Runs around every request: logs which route was called, the answer's status code and how long it took.
    call_next(request) runs the route itself and gives back its response."""
    start_time = time.time()
    logger.info(f"Request: {request.method} {request.url.path}")

    response = await call_next(request)

    duration = time.time() - start_time
    logger.info(f"Response: {response.status_code} | Duration: {duration:.3f}s")

    return response


@app.exception_handler(NotFoundError)
async def not_found_handler(request: Request, exc: NotFoundError):
    """Turns a NotFoundError into a 404 answer with the error message. No route changes rows today, so only
    update() and delete() raise it, but this way a future route that uses them answers 404 instead of 500."""
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Any other crash in a route: the full error goes to the log (kubectl logs), the caller only gets
    "Internal server error", so error details from inside the code (e.g. SQL) are not sent to whoever called the API.
    """
    logger.error(f"Unexpected error: {type(exc).__name__}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


# Adds the routes from src/api/routes/ (/runs, /map and /health)
app.include_router(runs.router)
app.include_router(map.router)
app.include_router(health.router)
