from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from job_agent.settings import get_settings


def make_engine(url: str | None = None, *, null_pool: bool = False) -> AsyncEngine:
    kwargs = {"poolclass": NullPool} if null_pool else {"pool_pre_ping": True}
    return create_async_engine(url or get_settings().database_url, **kwargs)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)
