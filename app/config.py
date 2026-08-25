import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    rapidapi_key: str = ""
    tesseract_cmd: str = ""

    embedding_threshold: float = 0.05
    embedding_top_k: int = 10
    cache_ttl: int = 86400

    openai_model_parse: str = "gpt-4o-mini"
    openai_model_score: str = "gpt-4o-mini"
    openai_model_recommend: str = "gpt-4o-mini"
    openai_model_agent: str = "gpt-4o-mini"

    base_dir: Path = Path(__file__).resolve().parent.parent
    cache_dir: Path = base_dir / "cache"

    jsearch_host: str = "jsearch.p.rapidapi.com"
    jsearch_url: str = "https://jsearch.p.rapidapi.com/search"

    # LangSmith (tracing optionnel)
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "ai-cv-agent"


settings = Settings()
settings.cache_dir.mkdir(parents=True, exist_ok=True)

# Activer LangSmith si configuré
if settings.langchain_tracing_v2 and settings.langchain_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
