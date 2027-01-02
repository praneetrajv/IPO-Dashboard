"""Application settings, loaded from environment variables / the repo-root .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    app_name: str = "IPO Intelligence"
    app_env: str = "development"
    database_url: str = "postgresql+psycopg://ipo:ipo_dev_password@localhost:5433/ipo_intelligence"
    cors_origins: list[str] = ["http://localhost:5173"]

    # Document ingestion
    documents_dir: Path = REPO_ROOT / "documents" / "raw"
    max_upload_mb: int = 150  # large RHPs run to 40-80 MB
    # A page with fewer characters than this in its text layer is treated as scanned and sent to OCR.
    ocr_min_chars: int = 50
    ocr_dpi: int = 300
    ocr_language: str = "eng"
    # Full path to tesseract.exe if it is not on PATH, e.g. C:/Program Files/Tesseract-OCR/tesseract.exe
    tesseract_cmd: str | None = None

    # Risk classifier: the fine-tuned model saved by `ml_training/risk_classifier/transformer.py --save`. If the folder
    # or PyTorch is missing, risk factors are still extracted and shown, without a category.
    risk_model_dir: Path = REPO_ROOT / "ml_training" / "models" / "risk_classifier"
    risk_model_device: str = "auto"  # auto (GPU if there is one), cpu or cuda


@lru_cache
def get_settings() -> Settings:
    return Settings()
