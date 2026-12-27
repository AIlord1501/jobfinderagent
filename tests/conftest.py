import pathlib

import pytest
import pytest_asyncio
from sqlalchemy import text

from job_agent.db.session import make_engine, make_sessionmaker

MIGRATION = pathlib.Path(__file__).parent.parent / "migrations" / "001_init.sql"


@pytest_asyncio.fixture
async def session():
    engine = make_engine(null_pool=True)
    async with engine.begin() as conn:
        raw = await conn.get_raw_connection()
        await raw.driver_connection.execute(MIGRATION.read_text())  # multi-statement
        await conn.execute(text(
            "TRUNCATE email_events, applications, jobs, qa_memory, raw_opportunities CASCADE"))
    async with make_sessionmaker(engine)() as s:
        yield s
    await engine.dispose()
