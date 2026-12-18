"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for PitchLenz API."""

    app_name: str = "PitchLenz"
    app_version: str = "1.0.0"

    llm_mode: Literal["auto", "gemini", "mock"] = "auto"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    index_dir: Path = Path("data/indices")
    max_upload_mb: int = 20
    chunk_size: int = 900
    chunk_overlap: int = 150
    mock_embedding_dim: int = 384

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_mode(self) -> Literal["gemini", "mock"]:
        """Resolve effective runtime mode based on configuration and API key presence."""
        if self.llm_mode == "mock":
            return "mock"
        if self.llm_mode == "gemini":
            return "gemini"
        key = (self.gemini_api_key or "").strip()
        if key and not key.lower().startswith("your_"):
            return "gemini"
        return "mock"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
