"""Redis: exact-match answer cache and the per-tenant cache epoch."""
import redis

from rag import config


def connect() -> redis.Redis:
    return redis.Redis.from_url(config.REDIS_URL, decode_responses=True)


def epoch(r: redis.Redis, tenant: str) -> str:
    """Part of every cache lookup. Bumping it makes all older cached answers unreachable."""
    return ":".join(value or "0" for value in r.mget("epoch:global", f"epoch:{tenant}"))
