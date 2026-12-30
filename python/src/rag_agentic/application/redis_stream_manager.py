"""Redis-backed agent event and live-run storage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
from datetime import datetime, timezone
import json
from typing import Any

from redis import Redis
from redis.exceptions import RedisError

from rag_agentic.application.stream_manager import LiveRunExistsError, StreamEvent
from rag_agentic.models.api import TokenUsage


DEFAULT_STREAM_TTL_SECONDS = 60 * 60
_STEER_UPDATE_MAX_ATTEMPTS = 3

_APPEND_STEER_UNIQUE = """
local seen = {}
for _, raw in ipairs(redis.call('LRANGE', KEYS[1], 0, -1)) do
  local ok, event = pcall(cjson.decode, raw)
  if ok and event.id then seen[event.id] = true end
end
for i = 2, #ARGV do
  local event = cjson.decode(ARGV[i])
  if not event.id or event.id == '' or not seen[event.id] then
    redis.call('RPUSH', KEYS[1], ARGV[i])
    if event.id then seen[event.id] = true end
  end
end
redis.call('EXPIRE', KEYS[1], ARGV[1])
return 1
"""

_STEER_UPDATE_CAS = """
if redis.call('LINDEX', KEYS[1], ARGV[1]) ~= ARGV[2] then
  return 0
end
redis.call('LSET', KEYS[1], ARGV[1], ARGV[3])
return 1
"""

_CLEAR_LIVE_RUN_CAS = """
local raw = redis.call('GET', KEYS[1])
if not raw then return 0 end
if string.find(raw, ARGV[1], 1, true) == nil then return 0 end
redis.call('DEL', KEYS[1])
return 1
"""


class RedisStreamManager:
    """Redis implementation matching Go stream list and live-run semantics."""

    def __init__(
        self,
        client: Redis,
        *,
        prefix: str = "stream:events",
        ttl_seconds: int = DEFAULT_STREAM_TTL_SECONDS,
        owns_client: bool = False,
    ) -> None:
        if client is None:
            raise ValueError("Redis client is required")
        self.client = client
        self.prefix = prefix or "stream:events"
        self.ttl_seconds = ttl_seconds if ttl_seconds > 0 else 24 * 60 * 60
        self.owns_client = owns_client

    def close(self) -> None:
        if self.owns_client:
            self.client.close()

    def _key(self, session_id: str, message_id: str) -> str:
        return f"{self.prefix}:{session_id}:{message_id}"

    def _steer_key(self, session_id: str, message_id: str) -> str:
        return f"{self._key(session_id, message_id)}:steer"

    def _live_run_key(self, session_id: str) -> str:
        return f"{self.prefix}:{session_id}:live-run"

    @staticmethod
    def _serialize_event(event: StreamEvent) -> str:
        if event.timestamp is None:
            event.timestamp = datetime.now(timezone.utc)
        payload: dict[str, Any] = {
            "id": event.id,
            "type": event.type,
            "content": event.content,
            "done": event.done,
            "timestamp": event.timestamp.isoformat(),
        }
        if event.data:
            payload["data"] = event.data
        if event.usage is not None:
            payload["usage"] = asdict(event.usage)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _decode_event(raw: bytes | str) -> StreamEvent:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("stream event must be a JSON object")
        timestamp = value.get("timestamp")
        if timestamp:
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        raw_usage = value.get("usage")
        usage = None
        if isinstance(raw_usage, Mapping):
            usage_fields = {item.name for item in fields(TokenUsage)}
            usage = TokenUsage(
                **{key: item for key, item in raw_usage.items() if key in usage_fields}
            )
        return StreamEvent(
            id=str(value.get("id") or ""),
            type=str(value.get("type") or ""),
            content=str(value.get("content") or ""),
            done=value.get("done") is True,
            timestamp=timestamp,
            data=dict(value.get("data") or {}),
            usage=usage,
        )

    @staticmethod
    def _text(raw: bytes | str) -> str:
        return raw.decode("utf-8") if isinstance(raw, bytes) else raw

    def append_event(
        self, session_id: str, message_id: str, event: StreamEvent
    ) -> None:
        key = self._key(session_id, message_id)
        try:
            self.client.rpush(key, self._serialize_event(event))
            self.client.expire(key, self.ttl_seconds)
            self._touch_live_run(session_id)
        except (RedisError, TypeError, ValueError) as exc:
            raise RuntimeError("failed to append stream event in Redis") from exc

    def reset_events(self, session_id: str, message_id: str) -> None:
        try:
            self.client.delete(self._key(session_id, message_id))
        except RedisError as exc:
            raise RuntimeError("failed to reset stream events in Redis") from exc

    def get_events(
        self, session_id: str, message_id: str, from_offset: int
    ) -> tuple[list[StreamEvent], int]:
        offset = from_offset
        try:
            results = self.client.lrange(self._key(session_id, message_id), offset, -1)
        except RedisError as exc:
            raise RuntimeError("failed to get stream events from Redis") from exc
        if not results:
            self._touch_live_run(session_id)
            return [], offset
        events: list[StreamEvent] = []
        for raw in results:
            try:
                events.append(self._decode_event(raw))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        self._touch_live_run(session_id)
        return events, offset + len(results)

    def append_steer_events(
        self, session_id: str, message_id: str, events: Sequence[StreamEvent]
    ) -> None:
        if not events:
            return
        key = self._steer_key(session_id, message_id)
        try:
            payloads = [self._serialize_event(event) for event in events]
            self.client.eval(_APPEND_STEER_UNIQUE, 1, key, self.ttl_seconds, *payloads)
            self._touch_live_run(session_id)
        except (RedisError, TypeError, ValueError) as exc:
            raise RuntimeError("failed to append steer events in Redis") from exc

    def get_steer_events(
        self, session_id: str, message_id: str, from_offset: int
    ) -> tuple[list[StreamEvent], int]:
        offset = from_offset
        try:
            results = self.client.lrange(
                self._steer_key(session_id, message_id), offset, -1
            )
        except RedisError as exc:
            raise RuntimeError("failed to get steer events from Redis") from exc
        if not results:
            self._touch_live_run(session_id)
            return [], offset
        events: list[StreamEvent] = []
        for raw in results:
            try:
                events.append(self._decode_event(raw))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        self._touch_live_run(session_id)
        return events, offset + len(results)

    def update_steer_event_data(
        self, session_id: str, message_id: str, event_id: str, data: Mapping[str, Any]
    ) -> bool:
        key = self._steer_key(session_id, message_id)
        try:
            for _ in range(_STEER_UPDATE_MAX_ATTEMPTS):
                results = self.client.lrange(key, 0, -1)
                match: tuple[int, bytes | str, StreamEvent] | None = None
                for index, raw in enumerate(results):
                    try:
                        event = self._decode_event(raw)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
                    if event.id == event_id:
                        match = (index, raw, event)
                        break
                if match is None:
                    return False
                index, raw, event = match
                event.data = {**event.data, **data}
                updated = self.client.eval(
                    _STEER_UPDATE_CAS,
                    1,
                    key,
                    index,
                    self._text(raw),
                    self._serialize_event(event),
                )
                if int(updated) == 1:
                    self.client.expire(key, self.ttl_seconds)
                    return True
            raise RuntimeError(
                f"steer event {event_id} changed concurrently, giving up after {_STEER_UPDATE_MAX_ATTEMPTS} attempts"
            )
        except RedisError as exc:
            raise RuntimeError("failed to update steer event in Redis") from exc

    def delete_steer_event(
        self, session_id: str, message_id: str, event_id: str
    ) -> bool:
        key = self._steer_key(session_id, message_id)
        try:
            for _ in range(_STEER_UPDATE_MAX_ATTEMPTS):
                results = self.client.lrange(key, 0, -1)
                raw_match: bytes | str | None = None
                for raw in results:
                    try:
                        event = self._decode_event(raw)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
                    if event.id == event_id:
                        if event.data.get("consumed") is True:
                            return False
                        raw_match = raw
                        break
                if raw_match is None:
                    return False
                if int(self.client.lrem(key, 1, raw_match)) > 0:
                    return True
            return False
        except RedisError as exc:
            raise RuntimeError("failed to delete steer event from Redis") from exc

    def set_live_run(
        self, session_id: str, assistant_message_id: str, request_id: str
    ) -> None:
        key = self._live_run_key(session_id)
        payload = self._live_run_payload(assistant_message_id, request_id)
        try:
            if self.client.set(key, payload, ex=self.ttl_seconds, nx=True):
                return
            current, _ = self.get_live_run(session_id)
            if current == assistant_message_id:
                return
            if not current and self.client.set(
                key, payload, ex=self.ttl_seconds, nx=True
            ):
                return
            raise LiveRunExistsError("session already has a live run")
        except RedisError as exc:
            raise RuntimeError("failed to set live run marker in Redis") from exc

    def claim_live_run(
        self, session_id: str, assistant_message_id: str, request_id: str
    ) -> None:
        try:
            self.client.set(
                self._live_run_key(session_id),
                self._live_run_payload(assistant_message_id, request_id),
                ex=self.ttl_seconds,
            )
        except RedisError as exc:
            raise RuntimeError("failed to claim live run marker in Redis") from exc

    @staticmethod
    def _live_run_payload(assistant_message_id: str, request_id: str) -> str:
        return json.dumps(
            {"assistant_message_id": assistant_message_id, "request_id": request_id},
            separators=(",", ":"),
        )

    def get_live_run(self, session_id: str) -> tuple[str, str]:
        try:
            raw = self.client.get(self._live_run_key(session_id))
        except RedisError as exc:
            raise RuntimeError("failed to read live run marker from Redis") from exc
        if raw is None:
            return "", ""
        try:
            payload = json.loads(self._text(raw))
            if not isinstance(payload, dict):
                raise ValueError("live run marker must be a JSON object")
            message_id = payload.get("assistant_message_id", "")
            request_id = payload.get("request_id", "")
            if not isinstance(message_id, str) or not isinstance(request_id, str):
                raise ValueError("live run marker fields must be strings")
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError("failed to decode live run marker") from exc
        self._touch_live_run(session_id)
        return message_id, request_id

    def _touch_live_run(self, session_id: str) -> None:
        if not session_id:
            return
        try:
            self.client.expire(self._live_run_key(session_id), self.ttl_seconds)
        except RedisError:
            pass

    def clear_live_run(self, session_id: str, assistant_message_id: str) -> None:
        if not assistant_message_id:
            return
        needle = '"assistant_message_id":' + json.dumps(
            assistant_message_id, separators=(",", ":")
        )
        try:
            self.client.eval(
                _CLEAR_LIVE_RUN_CAS, 1, self._live_run_key(session_id), needle
            )
        except RedisError as exc:
            raise RuntimeError("failed to clear live run marker in Redis") from exc

    def drop_message_streams(self, session_id: str, message_ids: Sequence[str]) -> None:
        if not session_id or not message_ids:
            return
        keys = [
            key
            for message_id in message_ids
            if message_id
            for key in (
                self._key(session_id, message_id),
                self._steer_key(session_id, message_id),
            )
        ]
        try:
            if keys:
                self.client.delete(*keys)
            live_id, _ = self.get_live_run(session_id)
            if live_id in message_ids:
                self.clear_live_run(session_id, live_id)
        except RedisError as exc:
            raise RuntimeError("failed to drop message streams in Redis") from exc


__all__ = ["DEFAULT_STREAM_TTL_SECONDS", "RedisStreamManager"]
