"""Fixed-window rate limits in Redis."""

import functools
import time

import redis

from app import config


@functools.cache
def _redis() -> redis.Redis:
    return redis.Redis.from_url(config.REDIS_URL)


def over_limit(
    name: str,
    who: object,
    limit: int,
    window_s: int,
    amount: int = 1,
) -> int:
    key = f"limit:{name}:{who}:{int(time.time() // window_s)}"
    with _redis().pipeline() as pipe:
        used, _ = pipe.incrby(key, amount).expire(key, window_s).execute()
    return window_s - int(time.time()) % window_s if used > limit else 0
