from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        extra="ignore",
    )

    watsonx_api_key: SecretStr
    watsonx_url: str
    watsonx_wx_url: str
    watsonx_project_id: str
    watsonx_space_id: str = ""
    # Optional. Defaults to the deployment space's own bucket.
    cos_bucket: str = ""
    watsonx_api_version: str

    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_db: str = "watsonx_chatbot"

    iam_url: str = "https://iam.cloud.ibm.com/identity/token"
    frontend_origin: str = "http://127.0.0.1:5173"
    request_timeout_seconds: float = 60.0


def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
