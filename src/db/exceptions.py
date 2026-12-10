class NotFoundError(Exception):
    """Raised when we try to update or delete a row that does not exist.

    The API turns it into a 404 answer (see src/api/main.py). It is our own error instead of FastAPI's
    HTTPException, so the db code also works in the ML scripts, where there is no web server."""
