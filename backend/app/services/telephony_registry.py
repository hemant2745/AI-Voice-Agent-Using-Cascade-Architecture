"""Single-process telephony session registry & horizontal worker-routing abstraction."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger("cv_platform_backend.telephony_registry")


class TelephonySessionError(RuntimeError):
    """Base error raised cleanly on invalid, expired, or duplicate WS attachment."""


class StreamTokenValidationError(TelephonySessionError):
    """Raised when WS stream token is invalid, expired, replayed, or wrong call/worker."""


class DuplicateStreamAttachmentError(TelephonySessionError):
    """Raised when a call already has an attached active WebSocket."""


class WrongWorkerRouteError(TelephonySessionError):
    """Raised when a WebSocket reaches a worker process that does not own `call_id`."""


class WorkerRouteUnavailableError(TelephonySessionError):
    """Raised when required distributed Redis worker routing cannot be reached."""


class ReplayCacheUnavailableError(TelephonySessionError):
    """Raised when mandatory distributed Redis webhook replay cache is unavailable."""


@dataclass(frozen=True)
class WorkerRoutingDescriptor:
    """Explicit routing record binding a `call_id` to its owning backend worker.

    Single-process local deployments use an in-memory registry directly.
    Multi-container ECS/Fargate deployments MUST populate `public_ws_base_url`
    with a worker-addressable sticky endpoint (e.g., internal service-discovery /
    target-group path `/w/{worker_id}/ws/telephony/vobiz/{call_id}` or dedicated
    ALB sticky host) via `RedisWorkerRouteStore` so `answer_url` emits the owning
    worker's `wss://` URL and never silently misroutes media to another container.
    """

    worker_id: str
    call_id: str
    public_ws_base_url: str
    issued_at: float = field(default_factory=time.time)


class WorkerRouteStoreProtocol(Protocol):
    async def register_route(
        self,
        route: WorkerRoutingDescriptor,
        *,
        ttl_seconds: int = 3600,
    ) -> None: ...

    async def get_route(self, call_id: str) -> WorkerRoutingDescriptor | None: ...

    async def delete_route(
        self,
        call_id: str,
        *,
        expected_worker_id: str | None = None,
    ) -> None: ...


_DELETE_ROUTE_OWNER_LUA = """
if redis.call("get", KEYS[2]) == ARGV[1] then
    redis.call("del", KEYS[2])
    return redis.call("del", KEYS[1])
end
return 0
"""


class RedisWorkerRouteStore:
    """Optional Redis-backed lookup table mapping `call_id` -> owning worker endpoint."""

    _PREFIX = "cv:telephony:route:"
    _OWNER_PREFIX = "cv:telephony:route_owner:"

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def register_route(
        self,
        route: WorkerRoutingDescriptor,
        *,
        ttl_seconds: int = 3600,
    ) -> None:
        key = f"{self._PREFIX}{route.call_id}"
        owner_key = f"{self._OWNER_PREFIX}{route.call_id}"
        payload = json.dumps(
            {
                "worker_id": route.worker_id,
                "call_id": route.call_id,
                "public_ws_base_url": route.public_ws_base_url,
                "issued_at": route.issued_at,
            }
        )
        set_fn = getattr(self._redis, "set", None)
        if not callable(set_fn):
            raise WorkerRouteUnavailableError("Redis client does not support route registration.")
        ttl = max(60, int(ttl_seconds))
        try:
            await set_fn(owner_key, route.worker_id, ex=ttl)
            await set_fn(key, payload, ex=ttl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis register_route failed: %s", type(exc).__name__)
            raise WorkerRouteUnavailableError(
                f"Redis route store unavailable during register: {type(exc).__name__}"
            ) from exc

    async def get_route(self, call_id: str) -> WorkerRoutingDescriptor | None:
        get_fn = getattr(self._redis, "get", None)
        if not callable(get_fn):
            raise WorkerRouteUnavailableError("Redis client does not support route lookup.")
        try:
            raw = await get_fn(f"{self._PREFIX}{call_id}")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis get_route failed: %s", type(exc).__name__)
            raise WorkerRouteUnavailableError(
                f"Redis route store unavailable during lookup: {type(exc).__name__}"
            ) from exc
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        return WorkerRoutingDescriptor(
            worker_id=str(data.get("worker_id") or ""),
            call_id=str(data.get("call_id") or call_id),
            public_ws_base_url=str(data.get("public_ws_base_url") or ""),
            issued_at=float(data.get("issued_at") or time.time()),
        )

    async def delete_route(
        self,
        call_id: str,
        *,
        expected_worker_id: str | None = None,
    ) -> None:
        key = f"{self._PREFIX}{call_id}"
        owner_key = f"{self._OWNER_PREFIX}{call_id}"
        eval_fn = getattr(self._redis, "eval", None)
        get_fn = getattr(self._redis, "get", None)
        del_fn = getattr(self._redis, "delete", None)
        try:
            if expected_worker_id:
                if callable(eval_fn):
                    await eval_fn(_DELETE_ROUTE_OWNER_LUA, 2, key, owner_key, expected_worker_id)
                    return
                if callable(get_fn) and callable(del_fn):
                    current = await get_fn(owner_key)
                    if current is None:
                        existing = await self.get_route(call_id)
                        if existing is not None and existing.worker_id == expected_worker_id:
                            await del_fn(key)
                        return
                    if str(current) == expected_worker_id:
                        await del_fn(key)
                        await del_fn(owner_key)
                    return
            elif callable(del_fn):
                await del_fn(key)
                await del_fn(owner_key)
        except WorkerRouteUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis delete_route failed: %s", type(exc).__name__)
            raise WorkerRouteUnavailableError(
                f"Redis route store unavailable during cleanup: {type(exc).__name__}"
            ) from exc


class InMemoryReplayNonceCache:
    """Bounded in-memory fallback replay cache when Redis isn't attached (tests/dev)."""

    def __init__(self) -> None:
        self._seen: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def check_and_mark_nonce(self, nonce: str, *, ttl_seconds: int = 300) -> bool:
        now = time.monotonic()
        async with self._lock:
            expired = [k for k, exp in self._seen.items() if exp <= now]
            for k in expired:
                del self._seen[k]
            if nonce in self._seen:
                return False
            self._seen[nonce] = now + max(10, int(ttl_seconds))
            return True


class RedisReplayNonceCache:
    """Fail-closed Redis SET NX EX backed webhook nonce replay cache."""

    _PREFIX = "cv:telephony:nonce:"

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    async def check_and_mark_nonce(self, nonce: str, *, ttl_seconds: int = 300) -> bool:
        set_fn = getattr(self._redis, "set", None)
        if not callable(set_fn):
            raise ReplayCacheUnavailableError("Redis client does not support SET NX replay check.")
        try:
            res = await set_fn(
                f"{self._PREFIX}{nonce}",
                "1",
                ex=max(10, int(ttl_seconds)),
                nx=True,
            )
            return bool(res)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis nonce replay check failed: %s", type(exc).__name__)
            raise ReplayCacheUnavailableError(
                f"Distributed webhook replay cache unavailable: {type(exc).__name__}"
            ) from exc


@dataclass
class PendingCallSession:
    """In-memory registration record for one active or pending telephony session."""

    call_id: str
    worker_id: str
    bridge: Any
    signing_secret: str
    external_call_id: str | None = None
    attempt_id: str | None = None
    public_ws_base_url: str = ""
    attached: bool = False
    closed: bool = False
    terminal_outcome: str | None = None
    terminal_reason: str | None = None
    attached_event: asyncio.Event = field(default_factory=asyncio.Event)
    terminal_event: asyncio.Event = field(default_factory=asyncio.Event)
    issued_jtis: dict[str, float] = field(default_factory=dict)
    consumed_jtis: set[str] = field(default_factory=set)


class TelephonySessionRegistry:
    """Tracks pending calls, worker ownership, single-use WS tokens, and attachment lifecycle."""

    def __init__(
        self,
        *,
        worker_id: str = "worker-local-1",
        default_ws_base_url: str = "",
        route_store: WorkerRouteStoreProtocol | None = None,
        require_route_store: bool = False,
        route_ttl_seconds: int = 3600,
    ) -> None:
        self._worker_id = worker_id.strip() or "worker-local-1"
        self._default_ws_base_url = default_ws_base_url.rstrip("/")
        self._route_store = route_store
        self._require_route_store = bool(require_route_store)
        self._route_ttl_seconds = max(60, int(route_ttl_seconds))
        self._sessions: dict[str, PendingCallSession] = {}
        self._ext_to_call_id: dict[str, str] = {}
        self._lock = asyncio.Lock()

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def has_route_store(self) -> bool:
        return self._route_store is not None

    async def register_pending_call(
        self,
        *,
        call_id: str,
        bridge: Any,
        signing_secret: str,
        external_call_id: str | None = None,
        attempt_id: str | None = None,
        public_ws_base_url: str | None = None,
    ) -> PendingCallSession:
        if not signing_secret or not signing_secret.strip():
            raise StreamTokenValidationError("A non-empty signing_secret is required.")
        if self._require_route_store and self._route_store is None:
            raise WorkerRouteUnavailableError(
                "Multi-worker telephony routing requires RedisWorkerRouteStore, which is unavailable."
            )
        ws_base = (public_ws_base_url or self._default_ws_base_url).rstrip("/")
        session = PendingCallSession(
            call_id=call_id,
            worker_id=self._worker_id,
            bridge=bridge,
            signing_secret=signing_secret.strip(),
            external_call_id=external_call_id,
            attempt_id=attempt_id.strip() if isinstance(attempt_id, str) and attempt_id.strip() else None,
            public_ws_base_url=ws_base,
        )
        async with self._lock:
            self._sessions[call_id] = session
            if external_call_id:
                self._ext_to_call_id[external_call_id] = call_id

        if self._route_store is not None:
            try:
                await self._route_store.register_route(
                    WorkerRoutingDescriptor(
                        worker_id=self._worker_id,
                        call_id=call_id,
                        public_ws_base_url=ws_base,
                    ),
                    ttl_seconds=self._route_ttl_seconds,
                )
            except WorkerRouteUnavailableError:
                async with self._lock:
                    self._sessions.pop(call_id, None)
                    if external_call_id:
                        self._ext_to_call_id.pop(external_call_id, None)
                if self._require_route_store:
                    raise
                logger.warning(
                    "Best-effort worker route registration failed in local mode for call_id=%s",
                    call_id,
                )
        return session

    async def bind_external_call_id(self, *, call_id: str, external_call_id: str) -> None:
        async with self._lock:
            sess = self._sessions.get(call_id)
            if sess is not None:
                sess.external_call_id = external_call_id
                self._ext_to_call_id[external_call_id] = call_id

    async def resolve_call_id_by_external(self, external_call_id: str) -> str | None:
        async with self._lock:
            return self._ext_to_call_id.get(external_call_id)

    async def active_session_count(self) -> int:
        async with self._lock:
            return sum(1 for sess in self._sessions.values() if not sess.closed)

    async def get_terminal_outcome(self, call_id: str) -> str | None:
        async with self._lock:
            sess = self._sessions.get(call_id)
            return sess.terminal_outcome if sess is not None else None

    async def issue_stream_token(
        self,
        *,
        call_id: str,
        ttl_seconds: int = 300,
    ) -> tuple[str, WorkerRoutingDescriptor]:
        """Issue an HMAC-signed, single-use, short-lived stream token for `call_id`."""
        async with self._lock:
            sess = self._sessions.get(call_id)
            if sess is None:
                if self._require_route_store and self._route_store is None:
                    raise WorkerRouteUnavailableError(
                        "Multi-worker telephony routing requires RedisWorkerRouteStore."
                    )
                if self._route_store is not None:
                    remote = await self._route_store.get_route(call_id)
                    if remote is not None and remote.worker_id != self._worker_id:
                        raise WrongWorkerRouteError(
                            f"Call '{call_id}' is owned by worker '{remote.worker_id}', not '{self._worker_id}'."
                        )
                raise TelephonySessionError(f"No pending telephony session for call '{call_id}'.")
            if sess.closed:
                raise TelephonySessionError(f"Session for call '{call_id}' is already closed.")
            if sess.attached:
                raise DuplicateStreamAttachmentError(
                    f"Call '{call_id}' already has an attached WebSocket stream."
                )

            exp = int(time.time()) + max(10, int(ttl_seconds))
            jti = secrets.token_hex(12)
            sess.issued_jtis[jti] = float(exp)
            canonical = f"{call_id}:{sess.worker_id}:{exp}:{jti}"
            sig = hmac.new(
                sess.signing_secret.encode("utf-8"),
                canonical.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            token = f"{sess.worker_id}.{exp}.{jti}.{sig}"
            route = WorkerRoutingDescriptor(
                worker_id=sess.worker_id,
                call_id=call_id,
                public_ws_base_url=sess.public_ws_base_url or self._default_ws_base_url,
            )
            return token, route

    async def consume_stream_token_and_attach(
        self,
        *,
        call_id: str,
        token: str,
    ) -> Any:
        """Verify stream token strictly (sig, expiry, worker, single-use) and return `bridge`."""
        parts = (token or "").strip().split(".")
        if len(parts) != 4:
            raise StreamTokenValidationError("Malformed WebSocket stream token.")
        token_worker, exp_raw, jti, sig_hex = parts
        try:
            exp = int(exp_raw)
        except ValueError as exc:
            raise StreamTokenValidationError("Malformed stream token expiry.") from exc

        async with self._lock:
            sess = self._sessions.get(call_id)
            if sess is None:
                if self._require_route_store and self._route_store is None:
                    raise WorkerRouteUnavailableError(
                        "Multi-worker telephony routing requires RedisWorkerRouteStore."
                    )
                if self._route_store is not None:
                    remote = await self._route_store.get_route(call_id)
                    if remote is not None and remote.worker_id != self._worker_id:
                        raise WrongWorkerRouteError(
                            f"Call '{call_id}' belongs to worker '{remote.worker_id}'."
                        )
                raise StreamTokenValidationError(f"Unknown call session '{call_id}'.")

            if sess.closed:
                raise StreamTokenValidationError(f"Call session '{call_id}' is closed.")
            if token_worker != self._worker_id or sess.worker_id != self._worker_id:
                raise WrongWorkerRouteError(
                    f"Worker mismatch for call '{call_id}': token={token_worker}, host={self._worker_id}."
                )
            if sess.attached:
                raise DuplicateStreamAttachmentError(
                    f"Duplicate WebSocket attachment rejected for call '{call_id}'."
                )

            canonical = f"{call_id}:{token_worker}:{exp}:{jti}"
            expected_sig = hmac.new(
                sess.signing_secret.encode("utf-8"),
                canonical.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(expected_sig, sig_hex):
                raise StreamTokenValidationError("Invalid WebSocket stream token signature.")
            if int(time.time()) > exp:
                raise StreamTokenValidationError("WebSocket stream token expired.")
            if jti in sess.consumed_jtis:
                raise StreamTokenValidationError("WebSocket stream token replay detected.")
            if jti not in sess.issued_jtis:
                raise StreamTokenValidationError("Unrecognized WebSocket stream token.")

            sess.consumed_jtis.add(jti)
            sess.attached = True
            sess.attached_event.set()
            return sess.bridge

    async def wait_for_attachment(
        self,
        *,
        call_id: str,
        timeout_seconds: float = 45.0,
    ) -> str:
        """Wait boundedly until either WS attaches (`'attached'`) or call terminates early (`'terminal'`)."""
        async with self._lock:
            sess = self._sessions.get(call_id)
        if sess is None:
            raise TelephonySessionError(f"Unknown call session '{call_id}'.")

        attach_task = asyncio.create_task(sess.attached_event.wait())
        term_task = asyncio.create_task(sess.terminal_event.wait())
        try:
            done, pending = await asyncio.wait(
                {attach_task, term_task},
                timeout=max(0.1, float(timeout_seconds)),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if sess.attached_event.is_set():
                return "attached"
            if sess.terminal_event.is_set():
                return "terminal"
            if not done:
                return "timeout"
            return "timeout"
        except asyncio.CancelledError:
            attach_task.cancel()
            term_task.cancel()
            raise

    async def notify_call_terminal(
        self,
        *,
        call_id: str | None = None,
        external_call_id: str | None = None,
        attempt_id: str | None = None,
        outcome: str,
        reason: str = "",
    ) -> bool:
        """Wake waiting session early when carrier reports busy/no-answer/failed before WS connects."""
        cleaned_attempt = (attempt_id or "").strip() or None
        async with self._lock:
            resolved_id = call_id or (
                self._ext_to_call_id.get(external_call_id) if external_call_id else None
            )
            sess = self._sessions.get(resolved_id) if resolved_id else None
            if sess is None:
                return False
            if sess.attempt_id and (not cleaned_attempt or cleaned_attempt != sess.attempt_id):
                logger.info(
                    "Ignoring missing or stale attempt terminal signal (call_id=%s, got=%s, active=%s).",
                    resolved_id,
                    cleaned_attempt or "<missing>",
                    sess.attempt_id,
                )
                return False
            sess.terminal_outcome = outcome
            sess.terminal_reason = reason
            sess.closed = True
            sess.terminal_event.set()
            bridge = sess.bridge

        close_fn = getattr(bridge, "close", None)
        if callable(close_fn):
            try:
                maybe_coro = close_fn()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except Exception:  # noqa: BLE001
                pass
        return True

    async def release_call(self, call_id: str) -> None:
        async with self._lock:
            sess = self._sessions.pop(call_id, None)
            if sess is not None:
                sess.closed = True
                sess.terminal_event.set()
                if sess.external_call_id:
                    self._ext_to_call_id.pop(sess.external_call_id, None)
        if self._route_store is not None:
            try:
                await self._route_store.delete_route(
                    call_id,
                    expected_worker_id=self._worker_id,
                )
            except WorkerRouteUnavailableError:
                pass
