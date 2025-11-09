from pydantic_settings import SettingsConfigDict, BaseSettings


class Settings(BaseSettings):
    api_key: str = None
    mode: str = "development"
    loras_dir_path: str = "loras"
    port: int = 8000
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()