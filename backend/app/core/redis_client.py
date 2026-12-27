from __future__ import annotations

from redis.asyncio import Redis


class RedisManager:
    """Manages async Redis connectivity and clean teardown."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self.client: Redis = Redis.from_url(
            redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )

    async def check_health(self) -> tuple[bool, str]:
        try:
            pong = await self.client.ping()
            return bool(pong), "connected" if pong else "no_pong"
        except Exception as exc:  # noqa: BLE001
            return False, f"unavailable ({type(exc).__name__})"

    async def close(self) -> None:
        await self.client.aclose()
