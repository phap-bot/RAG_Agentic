"""Resolve recurring topic labels and promote durable interests for memory."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import logging
from typing import Callable, Protocol, Sequence

from rag_agentic.models.api import ChatResponse, Message, Options
from rag_agentic.models.memory import (
    MemoryScope,
    MemoryTopicStat,
    memory_fingerprint,
    normalize_topic_key,
    sanitize_memory_content,
    sanitize_memory_topic,
    topic_is_specific_enough_to_match_loosely,
    topic_label_is_improvement,
    topic_looks_like_one_question,
    topic_similarity,
)

_logger = logging.getLogger(__name__)
TOPIC_FUZZY_THRESHOLD = 0.80
TOPIC_CANDIDATE_LIMIT = 40
TOPIC_MAX_ALIASES = 12
DEFAULT_INTEREST_THRESHOLD = 3
MAX_INTEREST_THRESHOLD = 20

TOPIC_ADJUDICATION_PROMPT = """你在维护一个人的关注主题列表。下面给出「已有主题」和「新出现的说法」。

对每个新说法，判断它和某个已有主题**说的是不是同一件事**——注意是同一件事，不是有关系。

判为同一件事时，如果其中一个名字明显更完整、更准确，可以在 label 里给出应该保留的那个名字：
- 「CI 流水线」和「持续集成流水线」→ label 用全称「持续集成流水线」。
- 「PostgreSQL 连接池」和「PostgreSQL 连接池调优」→ label 用更具体的那个。
- 两个名字差不多好，就不要填 label。
- **绝对不要**给一个更宽泛的名字（「门店」「系统」「数据库相关」），也不要把两个名字拼起来
  （「A与B」）。名字只能变得更准确，不能变得更笼统——否则每合并一次主题就宽一点，最后变成
  一个什么都装的桶。

算同一件事：
- 同义、换个说法、详略不同的同一件事：「店员班次安排」和「门店排班管理」。
- 加了个无关紧要的限定词：「PostgreSQL 连接池」和「PostgreSQL 连接池问题」。

不算同一件事：
- 同一领域里的不同问题：「PostgreSQL 连接池」和「PostgreSQL 备份恢复」。
- 一个是另一个范围内的**具体查询**：已有「门店排班管理」，新说法是「三号店下周三的排班表」——
  后者确实属于前者的领域，但它是一次具体查询，不是同一个长期关注点。这类要判为不同。
- 一个是另一个的下位概念：「数据库」和「PostgreSQL 连接池」。

拿不准就判不同。合并错了会把两件事的计数混在一起、事后完全看不出来；没合并只是暂时多一条。

只输出 JSON：
{"resolutions":[{"index":<新说法的序号>,"same_as":<已有主题的序号，没有则 null>,"label":<更好的名字，没有则 null>]}]"""

TOPIC_ADJUDICATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "memory_topic_adjudication",
        "schema": {
            "type": "object",
            "properties": {
                "resolutions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer"},
                            "same_as": {"type": ["integer", "null"]},
                            "label": {"type": ["string", "null"]},
                        },
                        "required": ["index", "same_as"],
                    },
                }
            },
            "required": ["resolutions"],
        },
    },
}


class TopicAdjudicationModel(Protocol):
    def chat(self, messages: Sequence[Message], options: Options) -> ChatResponse: ...


class TopicRepository(Protocol):
    def ensure_subject(self, scope: MemoryScope) -> object: ...

    def top_topics(self, scope: MemoryScope, limit: int = 0) -> list[MemoryTopicStat]: ...

    def topic_by_key(self, scope: MemoryScope, normalized_key: str) -> MemoryTopicStat | None: ...

    def bump_topic(
        self, scope: MemoryScope, topic: str, normalized_key: str, alias: str = ""
    ) -> MemoryTopicStat | None: ...

    def has_tombstone(self, scope: MemoryScope, fingerprint: str) -> bool: ...

    def rename_topic(self, scope: MemoryScope, old_key: str, new_key: str, new_label: str) -> bool: ...

    def mark_topic_promoted(self, scope: MemoryScope, normalized_key: str) -> None: ...


@dataclass(slots=True)
class TopicResolution:
    canonical: MemoryTopicStat | None
    surface: str
    tier: str = ""
    merged_label: str = ""


def match_topic_exact(surface: str, existing: Sequence[MemoryTopicStat]) -> MemoryTopicStat | None:
    key = normalize_topic_key(surface)
    if not key:
        return None
    for stat in existing:
        if stat.normalized_key == key or any(
            normalize_topic_key(alias) == key for alias in stat.aliases
        ):
            return stat
    return None


def match_topic_loose(surface: str, existing: Sequence[MemoryTopicStat]) -> MemoryTopicStat | None:
    if not topic_is_specific_enough_to_match_loosely(surface):
        return None
    best: MemoryTopicStat | None = None
    best_score = 0.0
    for stat in existing:
        if not topic_is_specific_enough_to_match_loosely(stat.topic):
            continue
        score = topic_similarity(surface, stat.topic)
        if score > best_score:
            best, best_score = stat, score
    return best if best_score >= TOPIC_FUZZY_THRESHOLD else None


def resolve_topic_surfaces(
    surfaces: Sequence[str],
    existing: Sequence[MemoryTopicStat],
    model: TopicAdjudicationModel | None = None,
) -> list[TopicResolution]:
    """Resolve by normalized identity, conservative fuzzy match, then one LLM call."""
    resolutions: list[TopicResolution] = []
    unresolved: list[int] = []
    for surface in surfaces:
        resolution = TopicResolution(None, surface)
        exact = match_topic_exact(surface, existing)
        if exact is not None:
            resolution.canonical = exact
            resolution.tier = "reused" if surface == exact.topic else "exact"
        else:
            fuzzy = match_topic_loose(surface, existing)
            if fuzzy is not None:
                resolution.canonical = fuzzy
                resolution.tier = "fuzzy"
            else:
                unresolved.append(len(resolutions))
        resolutions.append(resolution)

    if unresolved and existing and model is not None:
        _adjudicate_topics(model, existing, resolutions, unresolved)
    _collapse_new_topics(resolutions)
    return resolutions


def _adjudicate_topics(
    model: TopicAdjudicationModel,
    existing: Sequence[MemoryTopicStat],
    resolutions: list[TopicResolution],
    unresolved: Sequence[int],
) -> None:
    prompt = "已有主题：\n" + "".join(
        f"[{index}] {stat.topic}\n" for index, stat in enumerate(existing)
    )
    prompt += "\n新出现的说法：\n" + "".join(
        f"[{index}] {resolutions[index].surface}\n" for index in unresolved
    )
    try:
        response = model.chat(
            [
                Message(role="system", content=TOPIC_ADJUDICATION_PROMPT),
                Message(role="user", content=prompt),
            ],
            Options(
                temperature=0.0,
                max_completion_tokens=800,
                thinking=False,
                format=deepcopy(TOPIC_ADJUDICATION_SCHEMA),
            ),
        )
        payload = _json_object(response.content)
        decisions = payload.get("resolutions")
        if not isinstance(decisions, list):
            return
        # Go decodes the complete response into typed structs. A malformed
        # field therefore invalidates the whole batch instead of letting
        # otherwise valid entries partially change topic identity.
        for decision in decisions:
            if not isinstance(decision, dict):
                return
            index = decision.get("index", 0)
            target = decision.get("same_as")
            label = decision.get("label", "")
            if isinstance(index, bool) or not isinstance(index, int):
                return
            if target is not None and (isinstance(target, bool) or not isinstance(target, int)):
                return
            if label is not None and not isinstance(label, str):
                return
    except Exception as error:
        _logger.warning("memory topic adjudication failed: %s", error)
        return

    pending = set(unresolved)
    for decision in decisions:
        index = decision.get("index")
        target = decision.get("same_as")
        label = decision.get("label")
        if isinstance(index, bool) or not isinstance(index, int) or index not in pending:
            continue
        if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target < len(existing):
            continue
        canonical = existing[target]
        resolutions[index].canonical = canonical
        resolutions[index].tier = "model"
        if not isinstance(label, str):
            continue
        proposed = sanitize_memory_topic(label)
        if topic_label_is_improvement(canonical.topic, resolutions[index].surface, proposed):
            resolutions[index].merged_label = proposed


def _collapse_new_topics(resolutions: list[TopicResolution]) -> None:
    for index, resolution in enumerate(resolutions):
        if resolution.canonical is not None:
            continue
        key = normalize_topic_key(resolution.surface)
        for previous in resolutions[:index]:
            if previous.canonical is None and normalize_topic_key(previous.surface) == key:
                resolution.surface = previous.surface
                break


def observe_question_topics(
    repository: TopicRepository,
    scope: MemoryScope,
    topics: Sequence[str],
    *,
    model: TopicAdjudicationModel | None,
    interest_threshold: int = DEFAULT_INTEREST_THRESHOLD,
    enabled: bool = True,
    write_interest: Callable[[MemoryScope, str], None],
    rename_interest: Callable[[MemoryScope, str, str], None],
    invalidate_interest: Callable[[MemoryScope, str], None],
) -> list[str]:
    """Count resolved subjects and promote recurrent topics through callbacks."""
    if not enabled or not topics:
        return []
    try:
        repository.ensure_subject(scope)
    except Exception as error:
        _logger.warning("ensure subject for topic observations failed: %s", error)
        return []
    surfaces = [topic for raw in topics if (topic := sanitize_memory_topic(raw))]
    if not surfaces:
        return []
    try:
        existing = repository.top_topics(scope, TOPIC_CANDIDATE_LIMIT)
    except Exception as error:
        _logger.warning("load memory topic candidates failed: %s", error)
        existing = []
    resolutions = resolve_topic_surfaces(surfaces, existing, model)
    threshold = interest_threshold if interest_threshold > 0 else DEFAULT_INTEREST_THRESHOLD
    threshold = min(threshold, MAX_INTEREST_THRESHOLD)
    promoted: list[str] = []

    for resolution in resolutions:
        canonical = resolution.canonical.topic if resolution.canonical is not None else resolution.surface
        key = normalize_topic_key(canonical)
        if not key or _topic_was_forgotten(repository, scope, canonical, resolution.surface):
            continue
        before = repository.topic_by_key(scope, key)
        aliases_before = len(before.aliases) if before is not None else 0
        try:
            stat = repository.bump_topic(scope, canonical, key, resolution.surface)
        except Exception as error:
            _logger.warning("count memory topic %s failed: %s", canonical, error)
            continue
        if stat is None:
            continue
        if len(stat.aliases) > aliases_before:
            invalidate_interest(scope, canonical)

        if resolution.merged_label:
            new_key = normalize_topic_key(resolution.merged_label)
            try:
                renamed = repository.rename_topic(scope, key, new_key, resolution.merged_label)
            except Exception as error:
                _logger.warning("rename memory topic %s failed: %s", canonical, error)
                renamed = False
            if renamed:
                rename_interest(scope, canonical, resolution.merged_label)
                canonical, key = resolution.merged_label, new_key

        if stat.promoted_at is not None or stat.hits < threshold:
            continue
        try:
            write_interest(scope, canonical)
        except Exception as error:
            _logger.warning("promote memory topic %s failed: %s", canonical, error)
        try:
            repository.mark_topic_promoted(scope, key)
        except Exception as error:
            _logger.warning("mark memory topic promoted failed: %s", error)
        if topic_looks_like_one_question(canonical):
            _logger.warning("memory topic %s looks like a single question", canonical)
        promoted.append(canonical)
    return promoted


def _topic_was_forgotten(
    repository: TopicRepository, scope: MemoryScope, *labels: str
) -> bool:
    seen: set[str] = set()
    for label in labels:
        fingerprint = memory_fingerprint(sanitize_memory_content(label))
        if not fingerprint or fingerprint in seen:
            continue
        seen.add(fingerprint)
        try:
            if repository.has_tombstone(scope, fingerprint):
                return True
        except Exception as error:
            _logger.warning("check forgotten memory topic failed: %s", error)
    return False


def _json_object(content: str) -> dict[str, object]:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("topic adjudication response did not contain JSON")
    value = json.loads(content[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("topic adjudication response must be an object")
    return value


__all__ = [
    "DEFAULT_INTEREST_THRESHOLD",
    "MAX_INTEREST_THRESHOLD",
    "TOPIC_ADJUDICATION_PROMPT",
    "TOPIC_ADJUDICATION_SCHEMA",
    "TOPIC_CANDIDATE_LIMIT",
    "TOPIC_FUZZY_THRESHOLD",
    "TOPIC_MAX_ALIASES",
    "TopicResolution",
    "match_topic_exact",
    "match_topic_loose",
    "observe_question_topics",
    "resolve_topic_surfaces",
]
