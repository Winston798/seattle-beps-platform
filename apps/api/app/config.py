"""Environment-driven configuration (Pydantic Settings). No secret has a default value."""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_project_root() -> Path:
    env = os.getenv("PROJECT_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "ml_pipeline").is_dir() and (p / "knowledge_base").is_dir():
            return p
    return Path("/srv")


PROJECT_ROOT = _find_project_root()
# make the shared feature module (beps_features) and the knowledge_base package importable
for _p in (PROJECT_ROOT, PROJECT_ROOT / "ml_pipeline"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(str(PROJECT_ROOT / ".env"),), env_file_encoding="utf-8",
                                      extra="ignore")

    # ---- hosted LLM / embedding (OpenAI-compatible endpoint; default Zhipu BigModel) ----
    llm_provider: str = "zhipu"
    llm_api_key: str | None = None
    llm_base_url: str = "https://open.bigmodel.cn/api/paas/v4"
    llm_model: str = "glm-5.3"
    llm_judge_model: str | None = None  # defaults to llm_model (same provider, top tier)
    llm_reasoning_effort: str | None = "high"  # GLM-5.x always reasons: low | high | max
    embedding_model: str = "embedding-3"
    embedding_dimensions: int = 1024
    llm_timeout_s: float = 120.0

    # ---- storage ----
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "beps_platform"
    chroma_host: str | None = None  # empty -> embedded PersistentClient (local dev)
    chroma_port: int = 8000
    chroma_collection: str = "beps_knowledge"
    chroma_persist_dir: str = str(PROJECT_ROOT / "knowledge_base" / ".chroma")

    # ---- paths & behaviour ----
    artifacts_dir: str = str(PROJECT_ROOT / "ml_pipeline" / "artifacts")
    docs_dir: str = str(PROJECT_ROOT / "data" / "docs")
    api_self_url: str = "http://127.0.0.1:8000"  # agent tool calls /api/v1/predict over HTTP
    auto_ingest: bool = True
    rag_top_k: int = 5
    rag_fetch_k: int = 20
    rag_mmr_lambda: float = 0.7
    borderline_band_pct: float = 15.0
    agent_max_tool_rounds: int = 6   # planner: LLM tool-calling rounds before it must answer
    agent_max_scenarios: int = 6     # planner: distinct predicted scenarios per request
    cors_origins: str = "*"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    return Settings()
