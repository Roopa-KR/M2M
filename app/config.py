from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    log_level: str = Field(default="info", alias="LOG_LEVEL")

    model_name: str = Field(default="facebook/m2m100_418M", alias="MODEL_NAME")
    max_input_chars: int = Field(default=3000, alias="MAX_INPUT_CHARS")
    default_max_new_tokens: int = Field(default=256, alias="DEFAULT_MAX_NEW_TOKENS")
    batch_max_items: int = Field(default=20, alias="BATCH_MAX_ITEMS")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
