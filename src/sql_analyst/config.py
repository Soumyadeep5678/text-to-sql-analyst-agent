from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "azure"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    azure_openai_api_key: str = ""
    azure_openai_endpoint: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = ""

    db_path: Path = PROJECT_ROOT / "data" / "retail.db"
    allowed_tables: tuple[str, ...] = ("customers", "products", "orders", "order_items")
    max_rows: int = 200
    max_sql_attempts: int = 3  # per pipeline: first try + 2 repairs


@lru_cache
def get_settings() -> Settings:
    return Settings()
