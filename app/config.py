# app/config.py

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",          
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    port: int = 8000
    host: str = "0.0.0.0"
    reload: bool = False

    llm_model: str = "microsoft/phi-2"
    llm_max_new_tokens: int = 512
    llm_temperature: float = 0.1     
    llm_timeout_seconds: int = 120
    top_k_vector: int = 5
    max_context_chars: int = 3000
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 50

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    json_data_dir: str = "./data/patients"
    sqlite_db_path: str = "./data/medical_records.db"
    chroma_db_path: str = "./data/chroma_db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

settings = get_settings()