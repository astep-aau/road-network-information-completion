from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.db.config import EXPECTED_MIGRATION, settings

# The one connection pool that the whole program shares. It is made when this file is imported, so
# importing anything from src.db needs a DATABASE_URL, even in tests that never touch the database.
if settings.database_url.startswith("sqlite"):
    # SQLite is only used when CI runs the unit tests (they never connect to it),
    # and it does not support the pool settings below
    engine = create_async_engine(settings.database_url, echo=settings.debug)
else:
    engine = create_async_engine(
        settings.database_url,
        echo=settings.debug,
        pool_size=5,  # connections kept open between requests
        max_overflow=10,  # extra connections when it is busy, so up to 15 at once
        pool_pre_ping=True,  # after a database restart the old connections are dead, this tests them before use
        pool_recycle=1800,  # replace connections after 30 minutes, since firewalls and servers can cut old ones
    )

# expire_on_commit=False: the objects you got from a query can still be read after the commit.
# Otherwise reading them would make a new query, and async SQLAlchemy raises an error for that.
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


# Lets the function be used in an "async with" block. The code before yield runs when the block starts,
# and the code after yield runs when it ends, also if it ends with an error.
@asynccontextmanager
async def session_scope():
    """Gives a database session. Everything is committed at the end of the "async with" block.
    If an error happens, everything is rolled back instead, so we never save half of something.

    Use it in scripts like this:
        async with session_scope() as session:
            ...
    """
    async with SessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# No decorator here: FastAPI's Depends wants a plain function with yield. It gives the route the session,
# and runs the rest (the commit or rollback) when the route is done.
async def get_session():
    """Same as session_scope, but for FastAPI routes: session: AsyncSession = Depends(get_session)"""
    async with session_scope() as session:
        yield session


async def check_database(db_engine=engine, expected_migration=EXPECTED_MIGRATION):
    """Checks that we can connect to the database and that it has run the migration we expect.
    The tables are made by the migrations in the data repo, so we only check them here."""
    async with db_engine.connect() as connection:
        result = await connection.execute(
            text("SELECT name FROM public.schema_migrations WHERE name = :name"),
            {"name": expected_migration},
        )
        if result.first() is None:
            raise RuntimeError(
                f"The database has not run the migration {expected_migration}. "
                "Run the migrations in the data repo first (docker compose run --rm migrate)."
            )
