from fastapi import FastAPI
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from sqlalchemy import text

from job_agent.db.session import make_engine
from job_agent.settings import get_settings

app = FastAPI(title="Job Agent")


async def _check_postgres(url: str) -> bool:
    engine = make_engine(url, null_pool=True)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        await engine.dispose()


async def _check_redis(url: str) -> bool:
    client = Redis.from_url(url)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


@app.get("/health")
async def health() -> JSONResponse:
    s = get_settings()
    pg, rd = await _check_postgres(s.database_url), await _check_redis(s.redis_url)
    ok = pg and rd
    return JSONResponse(
        {"status": "ok" if ok else "degraded", "postgres": pg, "redis": rd},
        status_code=200 if ok else 503,
    )
