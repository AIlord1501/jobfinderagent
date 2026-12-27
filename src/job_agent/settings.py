from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://jobagent:jobagent@localhost:5432/jobagent"
    redis_url: str = "redis://localhost:6379/0"
    gemini_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    google_credentials_path: str = "./secrets/google_credentials.json"
    gmail_token_path: str = "./secrets/gmail_token.json"
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "job-agent/0.1 (read-only)"
    telegram_api_id: int = 0
    telegram_api_hash: str = ""
    telegram_session_path: str = "./secrets/telethon"
    sources_path: str = "config/sources.yaml"
    profile_path: str = "config/master_profile.yaml"
    extract_model: str = "gemini-2.5-flash"
    embed_model: str = "text-embedding-004"


def get_settings() -> Settings:
    return Settings()
