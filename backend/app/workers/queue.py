from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Protocol

logger = logging.getLogger("cv_platform_backend.queue")


class QueueClientProtocol(Protocol):
    async def rpush(self, key: str, value: str) -> int: ...
    async def lpop(self, key: str) -> str | None: ...
    async def llen(self, key: str) -> int: ...


class RedisQueueUnavailableError(RuntimeError):
    """Raised when distributed Redis lock/queue coordination cannot be verified."""


CAMPAIGN_METADATA_QUEUE_KEY = "cv:jobs:campaign_metadata"
CAMPAIGN_CALL_QUEUE_KEY = "cv:jobs:campaign_calls"
CAMPAIGN_CALL_CLAIM_PREFIX = "cv:locks:campaign_call:"
DEMO_HEALTH_QUEUE_KEY = "cv:jobs:demo_tasks"

_RELEASE_CLAIM_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
end
return 0
"""

_RENEW_CLAIM_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("expire", KEYS[1], tonumber(ARGV[2]))
end
return 0
"""


class BackgroundJobQueue:
    """Redis job queue foundation for scheduling metadata and Stage 4C single-worker call jobs."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def enqueue_campaign_schedule_metadata(
        self,
        *,
        campaign_id: str,
        agent_key: str,
        scheduled_at: str | None,
        action: str = "metadata_registered",
    ) -> str | None:
        job_id = str(uuid.uuid4())
        payload = {
            "job_id": job_id,
            "job_type": "campaign_schedule_metadata",
            "campaign_id": campaign_id,
            "agent_key": agent_key,
            "scheduled_at": scheduled_at,
            "action": action,
            "phase": "phase_3_no_dialing",
            "enqueued_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            await self._redis.rpush(CAMPAIGN_METADATA_QUEUE_KEY, json.dumps(payload))
            return job_id
        except Exception:  # noqa: BLE001
            return None

    async def enqueue_campaign_call(
        self,
        *,
        campaign_id: str,
        campaign_student_id: str,
        call_id: str | None = None,
        attempt: int = 1,
    ) -> str | None:
        job_id = str(uuid.uuid4())
        payload = {
            "job_id": job_id,
            "job_type": "campaign_call",
            "campaign_id": campaign_id,
            "campaign_student_id": campaign_student_id,
            "call_id": call_id,
            "attempt": int(attempt),
            "enqueued_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            await self._redis.rpush(CAMPAIGN_CALL_QUEUE_KEY, json.dumps(payload))
            return job_id
        except Exception:  # noqa: BLE001
            return None

    async def dequeue_campaign_call(self) -> dict[str, Any] | None:
        lpop_fn = getattr(self._redis, "lpop", None)
        if not callable(lpop_fn):
            return None
        raw = await lpop_fn(CAMPAIGN_CALL_QUEUE_KEY)
        if not raw:
            return None
        try:
            decoded = json.loads(raw)
        except Exception:  # noqa: BLE001
            return None
        return decoded if isinstance(decoded, dict) else None

    async def acquire_call_claim(
        self,
        campaign_student_id: str,
        *,
        worker_id: str,
        ttl_seconds: int = 300,
        fail_closed: bool = True,
    ) -> bool:
        """Acquire an expiring Redis NX claim lock for `campaign_student_id`.

        Fails closed (raises `RedisQueueUnavailableError`) when `fail_closed=True`
        and Redis cannot verify lock state, preventing split-brain duplicate claims.
        """
        set_fn = getattr(self._redis, "set", None)
        if not callable(set_fn):
            if fail_closed:
                raise RedisQueueUnavailableError("Redis client does not support atomic SET NX.")
            return True
        lock_key = f"{CAMPAIGN_CALL_CLAIM_PREFIX}{campaign_student_id}"
        try:
            acquired = await set_fn(lock_key, worker_id, nx=True, ex=max(10, int(ttl_seconds)))
            return bool(acquired)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis acquire_call_claim failed (%s): %s", lock_key, type(exc).__name__)
            if fail_closed:
                raise RedisQueueUnavailableError(
                    f"Redis unavailable during lock acquisition: {type(exc).__name__}"
                ) from exc
            return True

    async def has_active_call_claim(self, campaign_student_id: str) -> bool:
        """Return True if a Redis claim lock currently exists for `campaign_student_id`."""
        lock_key = f"{CAMPAIGN_CALL_CLAIM_PREFIX}{campaign_student_id}"
        get_fn = getattr(self._redis, "get", None)
        if callable(get_fn):
            val = await get_fn(lock_key)
            return val is not None
        exists_fn = getattr(self._redis, "exists", None)
        if callable(exists_fn):
            return bool(await exists_fn(lock_key))
        return False

    async def renew_call_claim(
        self,
        campaign_student_id: str,
        *,
        worker_id: str,
        ttl_seconds: int = 300,
    ) -> bool:
        """Extend the Redis claim lease ONLY if currently owned by `worker_id` (atomic Lua)."""
        lock_key = f"{CAMPAIGN_CALL_CLAIM_PREFIX}{campaign_student_id}"
        if not worker_id:
            return False
        clamped_ttl = max(10, int(ttl_seconds))
        eval_fn = getattr(self._redis, "eval", None)
        try:
            if callable(eval_fn):
                res = await eval_fn(_RENEW_CLAIM_LUA, 1, lock_key, worker_id, str(clamped_ttl))
                return bool(int(res or 0) == 1)
            get_fn = getattr(self._redis, "get", None)
            set_fn = getattr(self._redis, "set", None)
            if callable(get_fn) and callable(set_fn):
                if await get_fn(lock_key) == worker_id:
                    await set_fn(lock_key, worker_id, ex=clamped_ttl)
                    return True
            return False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis renew_call_claim failed (%s): %s", lock_key, type(exc).__name__)
            return False

    async def release_call_claim(
        self,
        campaign_student_id: str,
        *,
        worker_id: str | None = None,
    ) -> bool:
        """Release the Redis claim lock ONLY when owned by `worker_id` (atomic Lua CAS)."""
        lock_key = f"{CAMPAIGN_CALL_CLAIM_PREFIX}{campaign_student_id}"
        if not worker_id:
            return False
        eval_fn = getattr(self._redis, "eval", None)
        try:
            if callable(eval_fn):
                res = await eval_fn(_RELEASE_CLAIM_LUA, 1, lock_key, worker_id)
                return bool(int(res or 0) == 1)
            # Fallback for lightweight in-memory test doubles lacking Lua eval
            get_fn = getattr(self._redis, "get", None)
            del_fn = getattr(self._redis, "delete", None)
            if callable(get_fn) and callable(del_fn):
                current = await get_fn(lock_key)
                if current == worker_id:
                    deleted = await del_fn(lock_key)
                    return bool(deleted)
                return False
            return False
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis release_call_claim failed (%s): %s", lock_key, type(exc).__name__)
            return False

    async def call_queue_depth(self) -> int | None:
        try:
            return int(await self._redis.llen(CAMPAIGN_CALL_QUEUE_KEY))
        except Exception:  # noqa: BLE001
            return None

    async def queue_depth(self) -> int | None:
        try:
            return int(await self._redis.llen(CAMPAIGN_METADATA_QUEUE_KEY))
        except Exception:  # noqa: BLE001
            return None
