"""Agent Playground REST + WebSocket endpoints (browser-based live voice testing)."""

from __future__ import annotations

import asyncio
import hmac
import logging
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_db, get_encryptor
from app.core.config import BackendSettings
from app.core.security import CredentialEncryptor, redact_sensitive_text
from app.schemas.platform import (
    PlaygroundSessionCreateRequest,
    PlaygroundSessionCreateResponse,
    PlaygroundSessionDeleteResponse,
)
from app.services.playground import PlaygroundError, PlaygroundSessionManager

logger = logging.getLogger("cv_platform_backend.api.playground")

router = APIRouter(tags=["playground"])


def get_or_init_playground_manager(
    app: Any,
    settings: BackendSettings | None = None,
    encryptor: CredentialEncryptor | None = None,
) -> PlaygroundSessionManager:
    """Return process-singleton `PlaygroundSessionManager` bound to `app.state`."""
    mgr = getattr(app.state, "playground_manager", None)
    if isinstance(mgr, PlaygroundSessionManager):
        return mgr
    resolved_settings = settings or getattr(app.state, "settings", None)
    resolved_encryptor = encryptor or getattr(app.state, "encryptor", None)
    if resolved_settings is None:
        raise RuntimeError("BackendSettings missing on app.state for Playground initialization.")
    if resolved_encryptor is None:
        resolved_encryptor = CredentialEncryptor(resolved_settings.credential_encryption_key)
    mgr = PlaygroundSessionManager(
        settings=resolved_settings,
        encryptor=resolved_encryptor,
    )
    app.state.playground_manager = mgr
    return mgr


def _verify_operator_header_if_configured(
    settings: BackendSettings,
    provided_token: str | None,
) -> None:
    expected = (settings.playground_access_token or "").strip()
    if not expected:
        return
    if not provided_token or not hmac.compare_digest(expected, provided_token.strip()):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing or invalid X-Playground-Token header.",
        )


def _is_ws_origin_allowed(websocket: WebSocket, settings: BackendSettings) -> bool:
    origin = (websocket.headers.get("origin") or "").strip().rstrip("/")
    allowed = [o.strip().rstrip("/") for o in settings.cors_origin_list if o.strip()]
    if settings.app_env == "production":
        if not origin:
            return False
        return origin in allowed
    if not origin:
        return True
    if "*" in allowed or origin in allowed:
        return True
    return False


@router.post(
    "/api/v1/playground/sessions",
    response_model=PlaygroundSessionCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_playground_session(
    payload: PlaygroundSessionCreateRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    settings: BackendSettings = Depends(get_app_settings),
    encryptor: CredentialEncryptor = Depends(get_encryptor),
    x_playground_token: str | None = Header(default=None, alias="X-Playground-Token"),
) -> PlaygroundSessionCreateResponse:
    _verify_operator_header_if_configured(settings, x_playground_token)
    mgr = get_or_init_playground_manager(request.app, settings=settings, encryptor=encryptor)
    try:
        record = await mgr.create_session(
            db,
            request=request,
            agent_id=payload.agent_id,
            agent_key=payload.agent_key,
            student_data=payload.student_data,
            llm_profile_id=payload.llm_profile_id,
            stt_profile_id=payload.stt_profile_id,
            tts_profile_id=payload.tts_profile_id,
            prompt_id=payload.prompt_id,
            prompt_version_id=payload.prompt_version_id,
        )
    except PlaygroundError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail_payload) from exc

    raw_token = str(getattr(record, "_raw_ws_token", "") or "")
    ws_url = mgr.derive_ws_url(request, session_id=record.session_id, ws_token=raw_token)
    return PlaygroundSessionCreateResponse(
        session_id=record.session_id,
        ws_url=ws_url,
        ws_token=raw_token,
        expires_in_seconds=settings.playground_stream_token_ttl_seconds,
        max_session_seconds=record.max_session_seconds,
        sample_rate_hz=record.sample_rate_hz,
        frame_duration_ms=record.frame_duration_ms,
        agent_id=record.agent_id,
        agent_key=record.agent_key,
        agent_display_name=record.agent_display_name,
        normalized_student=record.normalized_student,
        active_session_count=mgr.active_count,
        max_concurrent_sessions=settings.playground_max_concurrent_sessions,
    )


@router.delete(
    "/api/v1/playground/sessions/{session_id}",
    response_model=PlaygroundSessionDeleteResponse,
)
async def delete_playground_session(
    session_id: str,
    request: Request,
    settings: BackendSettings = Depends(get_app_settings),
    x_playground_token: str | None = Header(default=None, alias="X-Playground-Token"),
) -> PlaygroundSessionDeleteResponse:
    _verify_operator_header_if_configured(settings, x_playground_token)
    mgr = get_or_init_playground_manager(request.app, settings=settings)
    closed = await mgr.close_session(session_id, reason="terminated_by_user")
    return PlaygroundSessionDeleteResponse(
        session_id=session_id,
        closed=closed,
        detail="Playground session ended." if closed else "Playground session already closed.",
    )


@router.websocket("/ws/playground/sessions/{session_id}")
async def playground_voice_websocket(
    websocket: WebSocket,
    session_id: str,
    token: str = Query(default=""),
) -> None:
    app = websocket.app
    settings: BackendSettings | None = getattr(app.state, "settings", None)
    if settings is None or not settings.playground_enabled:
        await websocket.close(code=1008, reason="Playground disabled")
        return

    if not _is_ws_origin_allowed(websocket, settings):
        logger.warning("Rejected Playground WebSocket origin for session=%s", session_id)
        await websocket.close(code=1008, reason="Origin not allowed")
        return

    mgr = get_or_init_playground_manager(app, settings=settings)
    try:
        record = await mgr.authenticate_and_claim_ws(session_id=session_id, raw_token=token)
    except PlaygroundError as exc:
        logger.warning("Rejected Playground WebSocket auth (session=%s): %s", session_id, exc)
        await websocket.close(code=1008, reason="Unauthorized session")
        return

    await websocket.accept()
    try:
        bridge, runner = mgr.create_runner_and_bridge(record)
    except Exception as exc:  # noqa: BLE001
        safe_err = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
        logger.error("Failed to initialize Playground voice pipeline (session=%s): %s", session_id, safe_err)
        try:
            await websocket.send_json({"type": "error", "message": "Unable to initialize agent voice session."})
        except Exception:  # noqa: BLE001
            pass
        await mgr.close_session(session_id)
        try:
            await websocket.close(code=1011, reason="Initialization failed")
        except Exception:  # noqa: BLE001
            pass
        return

    await websocket.send_json(
        {
            "type": "ready",
            "session_id": record.session_id,
            "agent_id": record.agent_id,
            "agent_key": record.agent_key,
            "agent_display_name": record.agent_display_name,
            "sample_rate_hz": record.sample_rate_hz,
            "frame_duration_ms": record.frame_duration_ms,
            "max_duration_seconds": record.max_session_seconds,
        }
    )

    runner_task: asyncio.Task[int] = asyncio.create_task(
        runner.run(),
        name=f"playground-runner-{session_id}",
    )
    record.runner_task = runner_task

    async def _send_loop() -> None:
        await bridge.pump_outbound(
            send_bytes=websocket.send_bytes,
            send_text=websocket.send_text,
        )

    async def _recv_loop() -> None:
        try:
            while True:
                msg = await websocket.receive()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    bridge.handle_incoming_bytes(msg["bytes"])
                elif msg.get("text") is not None:
                    bridge.handle_incoming_text(msg["text"])
                    if bridge.end_requested:
                        break
        except WebSocketDisconnect:
            pass
        finally:
            bridge.audio_out.stop()
            bridge.audio_in.mark_remote_hangup()
            bridge.audio_in.stop()

    send_task = asyncio.create_task(_send_loop(), name=f"playground-ws-send-{session_id}")
    recv_task = asyncio.create_task(_recv_loop(), name=f"playground-ws-recv-{session_id}")

    try:
        done, _ = await asyncio.wait(
            {runner_task, recv_task, send_task},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if runner_task in done:
            try:
                exc = runner_task.exception()
            except asyncio.CancelledError:
                exc = None
            if exc is not None:
                safe_err = redact_sensitive_text(f"{type(exc).__name__}: {exc}")
                logger.error("Playground runner failed (session=%s): %s", session_id, safe_err)
                bridge.send_error("Voice agent session interrupted due to an internal error.")

            if not recv_task.done():
                recv_task.cancel()
            # Drain remaining outbound events/audio cleanly before closing WS
            bridge._enqueue_item(None, priority_drop=True)
            if not send_task.done():
                try:
                    await asyncio.wait_for(send_task, timeout=2.0)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    send_task.cancel()
        else:
            # Browser disconnected or ended session: stop Cascade cleanly
            bridge.audio_out.stop()
            bridge.audio_in.mark_remote_hangup()
            bridge.audio_in.stop()
            if not runner_task.done():
                try:
                    await asyncio.wait_for(runner_task, timeout=4.0)
                except asyncio.TimeoutError:
                    runner_task.cancel()
                    try:
                        await asyncio.wait_for(runner_task, timeout=2.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        pass
                except (asyncio.CancelledError, Exception):
                    pass
            bridge._enqueue_item(None, priority_drop=True)
            if not send_task.done():
                send_task.cancel()
    finally:
        for task in (recv_task, send_task):
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        await mgr.close_session(session_id)
        try:
            await websocket.close()
        except Exception:  # noqa: BLE001
            pass
