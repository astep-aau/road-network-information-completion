from pydantic_settings import BaseSettings, SettingsConfigDict

# The newest migration from the data repo (astep-aau/Database) that our models are written for.
# If the database has not run this migration yet, the API will not start.
# Update it when our code starts using tables or columns from a newer migration.
EXPECTED_MIGRATION = "attribute_prediction/0020_segment_key.sql"


class Settings(BaseSettings):
    """The database settings. Each field is read from the environment variable with the same name in capitals,
    e.g. database_url from DATABASE_URL. Made once below as `settings`, which the rest of the code imports."""

    # Looks for environment variables first, and if they are not set it reads the .env file.
    # Locally we use .env, on the server the values come from the kubernetes secret.
    # extra="ignore": .env also holds values that are not database settings (e.g. TEST_DATABASE_URL),
    # and without it Settings() would crash on them.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Required, there is no default. Example: postgresql+asyncpg://postgres:postgres@localhost:5432/data
    database_url: str
    # If true, all SQL queries are printed (nice for debugging)
    debug: bool = False
    # Set to false to skip the migration check when the API starts
    db_check_migrations: bool = True


settings = Settings()
