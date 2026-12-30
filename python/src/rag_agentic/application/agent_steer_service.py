"""Application service for durable mid-turn agent message queues."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any, Protocol
from uuid import UUID, uuid4

from rag_agentic.application.stream_manager import StreamEvent, StreamManager


logger = logging.getLogger(__name__)
MAX_STEER_QUEUE_DEPTH = 10
MAX_STEER_QUERY_LENGTH = 10_000
STEER_DELIVERY_INJECT = "inject"
STEER_DELIVERY_AFTER = "after"
STEER_CONSUMED_KEY = "consumed"
AUTOMATION_SESSION_KIND = "automation"


class SteerRequestError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class OwnedSessionReader(Protocol):
    def get_owned_session(self, principal: Any, session_id: str) -> Any: ...


class SessionMessageReader(Protocol):
    def get_message(self, session_id: str, message_id: str) -> Any: ...


class AgentSteerService:
    """Validate ownership and mutate the stream manager's per-run steer queue."""

    def __init__(
        self,
        streams: StreamManager,
        sessions: OwnedSessionReader,
        messages: SessionMessageReader,
    ) -> None:
        self._streams = streams
        self._sessions = sessions
        self._messages = messages

    def submit(
        self, principal: Any, session_id: str, body: Mapping[str, Any]
    ) -> dict[str, Any]:
        session = self._owned_session(principal, session_id)
        self._reject_automation(session)
        query = body.get("query")
        if not isinstance(query, str):
            raise SteerRequestError(400, "query must not be empty")
        query = query.replace("\x00", "").strip()
        if not query:
            raise SteerRequestError(400, "query must not be empty")
        if len(query) > MAX_STEER_QUERY_LENGTH:
            raise SteerRequestError(400, "query too long")
        delivery_value = body.get("delivery")
        if delivery_value is not None and not isinstance(delivery_value, str):
            raise SteerRequestError(400, "delivery must be a string")
        delivery = (delivery_value or "").strip().lower() or STEER_DELIVERY_AFTER
        if delivery not in {STEER_DELIVERY_AFTER, STEER_DELIVERY_INJECT}:
            raise SteerRequestError(
                400, f"invalid delivery {delivery!r} (want inject or after)"
            )
        expected_id = _optional_string(body, "expected_assistant_message_id")
        steer_id = _optional_string(body, "steer_id")
        mentions = _normalize_mentions(body.get("mentioned_items"))
        channel = _optional_string(body, "channel")

        assistant_id = self._live_agent_run(session_id)
        if steer_id and expected_id:
            previous = self._get_steer_events(
                session_id, expected_id, 503, "Failed to look up previous delivery"
            )
            for event in previous:
                if event.id == steer_id and event.data.get(STEER_CONSUMED_KEY) is True:
                    if event.content != query:
                        raise SteerRequestError(
                            409, "steer_id already belongs to another message"
                        )
                    return {
                        "success": True,
                        "status": "already_injected",
                        "steer_id": steer_id,
                    }
        if expected_id and assistant_id and expected_id != assistant_id:
            raise SteerRequestError(409, "The active turn changed; retry the message")
        if not assistant_id:
            return {"success": True, "status": "new_run"}

        existing = self._get_steer_events(
            session_id, assistant_id, 500, "Failed to check steer queue"
        )
        if not steer_id:
            steer_id = str(uuid4())
        else:
            try:
                UUID(steer_id)
            except (ValueError, AttributeError) as exc:
                raise SteerRequestError(400, "invalid steer_id") from exc
        for event in existing:
            if event.id != steer_id:
                continue
            if event.content != query:
                raise SteerRequestError(
                    409, "steer_id already belongs to another message"
                )
            return {
                "success": True,
                "status": "queued",
                "steer_id": steer_id,
                "assistant_message_id": assistant_id,
                "delivery": _delivery_of(event),
            }
        pending = sum(
            event.data.get(STEER_CONSUMED_KEY) is not True for event in existing
        )
        if pending >= MAX_STEER_QUEUE_DEPTH:
            raise SteerRequestError(
                400, "too many queued messages for the running turn"
            )

        event = StreamEvent(
            id=steer_id,
            type="steer",
            content=query,
            done=True,
            data={
                "steer_id": steer_id,
                "channel": channel,
                "delivery": delivery,
                "mentioned_items": mentions,
            },
        )
        try:
            self._streams.append_steer_events(session_id, assistant_id, [event])
        except Exception as exc:
            raise SteerRequestError(500, "Failed to queue message") from exc

        try:
            current_id = self._live_agent_run(session_id)
        except SteerRequestError as exc:
            raise SteerRequestError(500, "Failed to queue message") from exc
        if current_id == assistant_id:
            queued_on = assistant_id
        elif not current_id:
            return {"success": True, "status": "new_run"}
        else:
            try:
                self._streams.append_steer_events(session_id, current_id, [event])
                self._streams.delete_steer_event(session_id, assistant_id, steer_id)
            except Exception as exc:
                raise SteerRequestError(500, "Failed to queue message") from exc
            queued_on = current_id
        return {
            "success": True,
            "status": "queued",
            "steer_id": steer_id,
            "delivery": delivery,
            "assistant_message_id": queued_on,
        }

    def list_pending(self, principal: Any, session_id: str) -> dict[str, Any]:
        self._owned_session(principal, session_id)
        assistant_id = self._live_agent_run(session_id)
        if not assistant_id:
            return {"success": True, "items": []}
        events = self._get_steer_events(
            session_id, assistant_id, 500, "Failed to load queued messages"
        )
        items = [
            {
                "steer_id": event.id,
                "content": event.content,
                "delivery": _delivery_of(event),
                **(
                    {"mentioned_items": event.data["mentioned_items"]}
                    if event.data.get("mentioned_items") is not None
                    else {}
                ),
            }
            for event in events
            if event.data.get(STEER_CONSUMED_KEY) is not True
        ]
        return {"success": True, "assistant_message_id": assistant_id, "items": items}

    def promote(self, principal: Any, session_id: str, steer_id: str) -> dict[str, Any]:
        session = self._owned_session(principal, session_id)
        self._reject_automation(session)
        if not steer_id:
            raise SteerRequestError(400, "session ID and steer ID are required")
        assistant_id = self._live_agent_run(session_id)
        if not assistant_id:
            return {"success": True, "status": "new_run"}
        events = self._get_steer_events(
            session_id, assistant_id, 500, "Failed to update queued message"
        )
        for event in events:
            if event.id == steer_id and event.data.get(STEER_CONSUMED_KEY) is True:
                return {
                    "success": True,
                    "status": "already_injected",
                    "steer_id": steer_id,
                }
        try:
            updated = self._streams.update_steer_event_data(
                session_id, assistant_id, steer_id, {"delivery": STEER_DELIVERY_INJECT}
            )
        except Exception as exc:
            raise SteerRequestError(500, "Failed to update queued message") from exc
        if not updated:
            raise SteerRequestError(404, "Queued message not found")
        return {
            "success": True,
            "status": "queued",
            "steer_id": steer_id,
            "delivery": STEER_DELIVERY_INJECT,
            "assistant_message_id": assistant_id,
        }

    def delete(self, principal: Any, session_id: str, steer_id: str) -> dict[str, Any]:
        self._owned_session(principal, session_id)
        if not steer_id:
            raise SteerRequestError(400, "session ID and steer ID are required")
        assistant_id = self._live_agent_run(session_id)
        if not assistant_id:
            return {"success": True, "status": "gone"}
        events = self._get_steer_events(
            session_id, assistant_id, 500, "Failed to delete queued message"
        )
        for event in events:
            if event.id == steer_id and event.data.get(STEER_CONSUMED_KEY) is True:
                return {
                    "success": True,
                    "status": "already_injected",
                    "removed": False,
                    "steer_id": steer_id,
                }
        try:
            removed = self._streams.delete_steer_event(
                session_id, assistant_id, steer_id
            )
        except Exception as exc:
            raise SteerRequestError(500, "Failed to delete queued message") from exc
        return {
            "success": True,
            "status": "deleted",
            "removed": removed,
            "steer_id": steer_id,
        }

    def _owned_session(self, principal: Any, session_id: str) -> Any:
        if not session_id.strip():
            raise SteerRequestError(400, "session ID is required")
        try:
            session = self._sessions.get_owned_session(principal, session_id)
        except Exception as exc:
            raise SteerRequestError(404, "Session not found") from exc
        if session is None:
            raise SteerRequestError(404, "Session not found")
        return session

    @staticmethod
    def _reject_automation(session: Any) -> None:
        if _field(session, "kind") == AUTOMATION_SESSION_KIND:
            raise SteerRequestError(
                403, "automation conversations do not accept manual messages"
            )

    def _live_agent_run(self, session_id: str) -> str:
        try:
            assistant_id, _request_id = self._streams.get_live_run(session_id)
        except Exception as exc:
            raise SteerRequestError(503, "Failed to look up running turn") from exc
        if not assistant_id:
            return ""
        try:
            message = self._messages.get_message(session_id, assistant_id)
        except Exception as exc:
            raise SteerRequestError(503, "Failed to look up running turn") from exc
        run_state = _field(message, "run_state") if message is not None else None
        if (
            message is None
            or _field(message, "is_completed") is True
            or run_state == "awaiting_input"
        ):
            try:
                self._streams.clear_live_run(session_id, assistant_id)
            except Exception:
                logger.warning(
                    "stale live run cleanup failed session_id=%s",
                    session_id,
                    exc_info=True,
                )
            return ""
        return assistant_id

    def _get_steer_events(
        self, session_id: str, message_id: str, status_code: int, detail: str
    ) -> list[StreamEvent]:
        try:
            events, _offset = self._streams.get_steer_events(session_id, message_id, 0)
            return events
        except Exception as exc:
            raise SteerRequestError(status_code, detail) from exc


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _optional_string(body: Mapping[str, Any], name: str) -> str:
    value = body.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SteerRequestError(400, f"{name} must be a string")
    return value


def _delivery_of(event: StreamEvent) -> str:
    return (
        STEER_DELIVERY_AFTER
        if event.data.get("delivery") == STEER_DELIVERY_AFTER
        else STEER_DELIVERY_INJECT
    )


def _normalize_mentions(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise SteerRequestError(400, "mentioned_items must be a list")
    allowed = (
        "id",
        "name",
        "type",
        "kb_type",
        "kb_id",
        "kb_name",
        "service_id",
        "skill_name",
    )
    result = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise SteerRequestError(400, "mentioned_items entries must be objects")
        result.append(
            {
                key: item.get(key, "") if isinstance(item.get(key, ""), str) else ""
                for key in allowed
            }
        )
    return result


__all__ = [
    "AgentSteerService",
    "AUTOMATION_SESSION_KIND",
    "MAX_STEER_QUEUE_DEPTH",
    "MAX_STEER_QUERY_LENGTH",
    "STEER_DELIVERY_AFTER",
    "STEER_DELIVERY_INJECT",
    "SteerRequestError",
]
