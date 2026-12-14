import functools
import time

import redis

from app import config
from app.services.errors import TooMany


class RateLimiter:
    @functools.cached_property
    def redis(self) -> redis.Redis:
        return redis.Redis.from_url(config.REDIS_URL)

    def check(
        self, name: str, who: object, limit: int, window_s: int, amount: int = 1
    ) -> None:
        key = f"limit:{name}:{who}:{int(time.time() // window_s)}"
        with self.redis.pipeline() as pipe:
            used, _ = pipe.incrby(key, amount).expire(key, window_s).execute()
        if used > limit:
            raise TooMany(
                f"rate limit reached ({name})",
                retry_after=window_s - int(time.time()) % window_s,
            )


limiter = RateLimiter()
