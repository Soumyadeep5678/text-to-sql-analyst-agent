import pytest

from sql_analyst import seed
from sql_analyst.config import Settings
from sql_analyst.db import ReadOnlyDB


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    return seed.build(tmp_path_factory.mktemp("data") / "retail.db")


@pytest.fixture
def settings(db_path) -> Settings:
    return Settings(_env_file=None, db_path=db_path, openai_api_key="test")


@pytest.fixture
def db(settings) -> ReadOnlyDB:
    return ReadOnlyDB(settings.db_path, settings.allowed_tables)
