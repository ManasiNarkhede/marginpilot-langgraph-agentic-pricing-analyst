from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Role = Literal["viewer", "analyst", "approver"]


class ApiUser(BaseModel):
    user: str
    role: Role


class Settings(BaseSettings):
    # Empty values in .env (e.g. "LLM_PRICE_PER_MTOK=") fall back to the defaults below.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    database_url: str = "postgresql://mp:mp@localhost:5432/marginpilot"
    reader_database_url: str = "postgresql://mp_reader:mp_reader@localhost:5432/marginpilot"
    mlflow_tracking_uri: str = "sqlite:///mlruns.db"

    openrouter_api_key: SecretStr = SecretStr("")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_router_model: str = ""
    llm_analyst_model: str = ""
    llm_fallback_model: str = ""
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 2
    llm_max_output_tokens: int = 2000
    # Blended USD per million tokens, for cost estimates in evaluation reports
    llm_price_per_mtok: float | None = None

    # Per-turn limits for the agent
    max_tool_calls: int = 12
    max_turn_tokens: int = 40_000
    max_replans: int = 2

    # Policy documents for the knowledge store
    knowledge_dir: str = "knowledge"

    # Approved reports
    report_outbox: str = "outbox"
    report_webhook_url: str | None = None

    # HTTP API: API key -> user and role, and the browser origins allowed to call it
    api_keys: dict[str, ApiUser] = {}
    # Sign in as a configured user without a key. Only for running on your own machine (see api/auth.py).
    local_sign_in: bool = False
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
