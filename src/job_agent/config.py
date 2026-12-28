from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    DATABASE_URL: str = "postgresql+asyncpg://jobagent:jobagent@localhost:5432/jobagent"
    REDIS_URL: str = "redis://localhost:6379/0"

    # --- LLM (litellm). Defaults run 100% locally on Ollama. Override in .env to use a cloud model.
    OLLAMA_API_BASE: str = "http://localhost:11434"
    LLM_FAST_MODEL: str = "ollama_chat/qwen2.5:7b"
    LLM_SMART_MODEL: str = "ollama_chat/qwen2.5:7b"
    LLM_VISION_MODEL: str = "ollama_chat/qwen2.5vl:7b"
    EMBEDDING_MODEL: str = "ollama/nomic-embed-text"
    LLM_API_KEY: str = ""        # only for cloud models (e.g. gemini/gemini-2.5-flash); unused for Ollama
    LLM_NUM_CTX: int = 8192      # Ollama context window (default 2048 would truncate JDs)
    LLM_TIMEOUT: int = 300
    LLM_MAX_RETRIES: int = 2     # re-asks after malformed JSON

    # --- Apply worker (anti-ban)
    APPLY_DAILY_CAP: int = 10
    APPLY_JITTER_MIN: float = 10.0   # seconds of random delay before each application
    APPLY_JITTER_MAX: float = 20.0
    ANSWER_CONFIDENCE_MIN: float = 0.85
    QA_SIMILARITY_MIN: float = 0.88
    BROWSER_PROFILE_DIR: str = "./.browser_profile"
    BROWSER_HEADLESS: bool = True
    OUTPUT_DIR: str = "./output"
    DEFAULT_RESUME_PATH: str = "./output/resume.pdf"   # used until the M3 resume builder exists
    FIT_THRESHOLD: int = 75

    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""
    GOOGLE_CREDENTIALS_PATH: str = "./secrets/google_credentials.json"
    GMAIL_TOKEN_PATH: str = "./secrets/gmail_token.json"
    REDDIT_CLIENT_ID: str = ""
    REDDIT_CLIENT_SECRET: str = ""
    REDDIT_USER_AGENT: str = "job-agent/0.1 (read-only)"
    TELEGRAM_API_ID: int = 0
    TELEGRAM_API_HASH: str = ""
    TELEGRAM_SESSION_PATH: str = "./secrets/telethon"
    SOURCES_PATH: str = "config/sources.yaml"
    PROFILE_PATH: str = "config/master_profile.yaml"


def get_settings() -> Settings:
    return Settings()
