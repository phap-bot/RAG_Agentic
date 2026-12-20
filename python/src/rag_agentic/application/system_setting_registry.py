"""Registry and update validation for platform-wide system settings.

Ports the registry, typed encoding, and key-specific validation from
``internal/application/service/system_setting.go``. The registry is the
allowlist for settings that the system-admin API may update.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import math
import re
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True, slots=True)
class SettingSpec:
    value_type: str
    env_name: str
    default: object
    category: str
    description: str
    enum: tuple[str, ...] = ()
    requires_restart: bool = False


SYSTEM_SETTING_REGISTRY: Mapping[str, SettingSpec] = MappingProxyType(
    {
        "ssrf.whitelist": SettingSpec(
            "string_list",
            "SSRF_WHITELIST",
            (),
            "security",
            "SSRF 防护白名单。可填入 example.com / *.foo.com / 10.0.0.0/8 / 2001:db8::1。"
            "修改后立即生效。SSRF_WHITELIST_EXTRA 环境变量仍由部署方维护，不在此处覆盖。",
        ),
        "sandbox.docker_enabled": SettingSpec(
            "bool",
            "WEKNORA_SANDBOX_DOCKER_ENABLED",
            False,
            "security",
            "是否允许 Docker 沙箱后端。本机 docker.sock 等同宿主机 root，默认关闭。"
            "仅系统管理员可打开；打开后立即生效，无需重启。私有化单机且已挂载 daemon socket，或配置了带 TLS 的远程 tcp:// 时再启用。",
        ),
        "auth.registration_mode": SettingSpec(
            "string",
            "",
            "self_serve",
            "auth",
            "注册模式。self_serve = 开放注册；invite_register = 仅持有效邀请链接的新用户可注册；"
            "invite_only = 禁止注册，邀请仅供已有账号加入空间。保存后立即生效。",
            ("self_serve", "invite_register", "invite_only"),
        ),
        "auth.default_tenant_mode": SettingSpec(
            "string",
            "WEKNORA_AUTH_DEFAULT_TENANT_MODE",
            "create_personal",
            "auth",
            "公开注册成功后的默认空间策略。create_personal = 自动创建个人空间并设为 Owner；"
            "tenantless = 仅创建用户，等待接受邀请或主动创建空间。修改后只影响新注册用户。",
            ("create_personal", "tenantless"),
        ),
        "auth.complex_password_enabled": SettingSpec(
            "bool",
            "WEKNORA_AUTH_COMPLEX_PASSWORD_ENABLED",
            False,
            "auth",
            "是否启用复杂密码。开启后密码必须包含大小写字母、数字和特殊字符。"
            "修改后立即生效，只影响新注册用户或新密码修改/重置操作。特殊字符包含：!@#$%^&*()_+-=[]{}|;:,.<>?",
        ),
        "gallery.policy": SettingSpec(
            "string",
            "",
            "",
            "gallery",
            "图库属性策略（JSON，可选）。可启停属性来源（sources）或按属性 ID 覆盖用法"
            "（overrides，字段级：in_filter / in_searchfield / in_sortfield），例如："
            "{\"overrides\":{\"system:contain.text\":{\"in_searchfield\":true}}}。"
            "留空 = 完全使用来源端声明。修改后立即生效，刷新图库页可见。",
        ),
        "tenant.max_owned_per_user": SettingSpec(
            "int",
            "WEKNORA_TENANT_MAX_OWNED_PER_USER",
            10,
            "tenant",
            "每个非超管用户通过自助创建可拥有的最大空间数。每次创建空间时实时读取，"
            "修改后立即生效。0 表示使用内置默认值 10；负数表示完全关闭限制（不建议在公开部署使用）。",
        ),
        "tenant.self_service_creation_enabled": SettingSpec(
            "bool",
            "WEKNORA_TENANT_SELF_SERVICE_CREATION_ENABLED",
            True,
            "tenant",
            "是否允许非超管用户主动创建空间。关闭后，普通用户只能通过邀请加入已有空间；"
            "跨空间超管仍可创建。修改后立即生效。",
        ),
        "tenant.default_storage_quota_gb": SettingSpec(
            "int",
            "WEKNORA_TENANT_DEFAULT_STORAGE_QUOTA_GB",
            10,
            "tenant",
            "新建空间时默认分配的存储配额（GB），包含向量、原文、文本、索引等。"
            "仅在创建时读取，修改后只对之后新建的空间生效，不会回写已存在的空间。"
            "0 或负数表示使用内置默认值 10GB。",
        ),
        "tenant.default_storage_quota_mb": SettingSpec(
            "int",
            "WEKNORA_TENANT_DEFAULT_STORAGE_QUOTA_MB",
            0,
            "tenant",
            "新空间默认存储配额（MB），包括注册自动创建的个人空间。"
            "正数优先于 GB 配额；0 或负数沿用 GB 设置。仅新建空间时读取，不自动修改现有空间。",
        ),
        "tenant.auto_create_api_key": SettingSpec(
            "bool",
            "WEKNORA_TENANT_AUTO_CREATE_API_KEY",
            False,
            "tenant",
            "创建空间时是否自动生成一个全量权限（full_access）的 API Key，并在创建接口的响应中返回其明文 token。"
            "用于兼容旧版本「创建空间即下发默认 API Key」的行为（属于破坏性变更的回退开关）。"
            "每次创建空间时实时读取，修改后立即生效。默认 false（不自动创建，需通过 API Key 管理显式创建）。",
        ),
        "tenant.auto_accept_invitation": SettingSpec(
            "bool",
            "WEKNORA_TENANT_AUTO_ACCEPT_INVITATION",
            False,
            "tenant",
            "全局开关：开启后，空间管理员通过邮箱邀请已注册用户加入空间时，"
            "被邀请人将被立即自动加入（直接写入成员关系），无需在收件箱手动接受，也不再生成待接受的邀请记录。"
            "关闭时保持原有「发出邀请 → 被邀请人收件箱确认」流程。每次邀请时实时读取，修改后立即生效。默认 false。",
        ),
        "asynq.core_concurrency": SettingSpec(
            "int",
            "WEKNORA_ASYNQ_CORE_CONCURRENCY",
            8,
            "worker",
            "文档解析、手工重解析等核心任务的每实例保底并发。可额外使用共享弹性池；修改后需重启。",
            requires_restart=True,
        ),
        "asynq.postprocess_concurrency": SettingSpec(
            "int",
            "WEKNORA_ASYNQ_POSTPROCESS_CONCURRENCY",
            2,
            "worker",
            "解析完成后的轻量编排与富化扇出专用并发，避免被长时间文档解析阻塞；修改后需重启。",
            requires_restart=True,
        ),
        "asynq.enrichment_concurrency": SettingSpec(
            "int",
            "WEKNORA_ASYNQ_ENRICHMENT_CONCURRENCY",
            12,
            "worker",
            "摘要、图片、图谱和问题生成的每实例保底并发。可额外使用共享弹性池；修改后需重启。",
            requires_restart=True,
        ),
        "asynq.maintenance_concurrency": SettingSpec(
            "int",
            "WEKNORA_ASYNQ_MAINTENANCE_CONCURRENCY",
            4,
            "worker",
            "数据源同步、批处理、移动和删除清理的每实例保底并发，与用户面流水线硬隔离；修改后需重启。",
            requires_restart=True,
        ),
        "asynq.shared_concurrency": SettingSpec(
            "int",
            "WEKNORA_ASYNQ_SHARED_CONCURRENCY",
            6,
            "worker",
            "核心解析与内容富化共用的每实例弹性并发。空闲容量由有积压的一侧借用；修改后需重启。",
            requires_restart=True,
        ),
        "asynq.wiki_concurrency": SettingSpec(
            "int",
            "WEKNORA_WIKI_ASYNQ_CONCURRENCY",
            8,
            "worker",
            "Wiki 生成专用池的 worker 并发数（与文档解析池相互隔离）。"
            "Wiki 生成以合成大模型调用为主，独立并发预算可避免上传高峰期被解析任务饿死，"
            "同时不会因 Wiki 洪峰拖慢用户面解析。修改后需重启服务进程方可生效。",
            requires_restart=True,
        ),
        "model.max_concurrency": SettingSpec(
            "int",
            "WEKNORA_MODEL_MAX_CONCURRENCY",
            32,
            "worker",
            "后台任务（文档入库/富化）对单个模型的默认并发上限，按模型 ID 全副本共享。"
            "每次调用实时读取，修改后立即生效、无需重启。0 或负数表示关闭默认限制"
            "（各模型仍会尊重自身在模型管理里配置的上限）。仅影响后台任务，不影响交互式对话。",
        ),
    }
)

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_INT_PATTERN = re.compile(r"[+-]?[0-9]+\Z")
_WORKER_CONCURRENCY_KEYS = frozenset(
    {
        "asynq.core_concurrency",
        "asynq.postprocess_concurrency",
        "asynq.enrichment_concurrency",
        "asynq.maintenance_concurrency",
        "asynq.shared_concurrency",
        "asynq.wiki_concurrency",
    }
)


def encode_setting_value(value_type: str, raw_value: object) -> object:
    """Validate an update's declared type and return its canonical JSON value."""
    if value_type == "int":
        if type(raw_value) is int:
            value = raw_value
        elif isinstance(raw_value, float) and math.isfinite(raw_value) and raw_value.is_integer():
            value = int(raw_value)
        elif isinstance(raw_value, str) and _INT_PATTERN.fullmatch(raw_value):
            value = int(raw_value)
        else:
            raise ValueError(f"expected integer, got {type(raw_value).__name__}")
        if not _INT64_MIN <= value <= _INT64_MAX:
            raise ValueError("integer value is outside the signed 64-bit range")
        return value
    if value_type == "string":
        if not isinstance(raw_value, str):
            raise ValueError(f"expected string, got {type(raw_value).__name__}")
        return raw_value
    if value_type == "bool":
        if type(raw_value) is not bool:
            raise ValueError(f"expected bool, got {type(raw_value).__name__}")
        return raw_value
    if value_type == "string_list":
        if isinstance(raw_value, list):
            values = raw_value
            if not all(isinstance(item, str) for item in values):
                for index, item in enumerate(values):
                    if not isinstance(item, str):
                        raise ValueError(
                            f"expected string at index {index}, got {type(item).__name__}"
                        )
        elif isinstance(raw_value, str):
            values = raw_value.split(",")
        else:
            raise ValueError(f"expected string array, got {type(raw_value).__name__}")
        return [item.strip() for item in values if item.strip()]
    raise ValueError(f"unknown declared type: {value_type}")


def validate_setting_update(key: str, raw_value: object) -> object:
    """Apply registry type, enum, and structural checks to an update."""
    spec = SYSTEM_SETTING_REGISTRY.get(key)
    if spec is None:
        raise ValueError(f"unknown setting key {key!r}")
    value = encode_setting_value(spec.value_type, raw_value)
    if spec.enum and value not in spec.enum:
        raise ValueError(f"invalid value for {key!r}: {value!r} not in {list(spec.enum)!r}")
    if key in _WORKER_CONCURRENCY_KEYS:
        if not (
            type(raw_value) is int
            or isinstance(raw_value, float)
            and math.isfinite(raw_value)
            and raw_value.is_integer()
        ):
            raise ValueError(f"expected integer, got {type(raw_value).__name__}")
        if value < 1:
            raise ValueError("concurrency must be at least 1")
    if key == "ssrf.whitelist":
        validate_ssrf_whitelist_entries(value)
    return value


def validate_ssrf_whitelist_entries(entries: list[str]) -> None:
    """Reject malformed CIDRs and unsupported wildcard forms as Go does."""
    for raw_entry in entries:
        entry = raw_entry.strip()
        if not entry:
            continue
        if "/" in entry:
            try:
                ipaddress.ip_network(entry, strict=False)
            except ValueError as exc:
                raise ValueError(f"invalid CIDR {entry!r}: {exc}") from exc
            continue
        if entry.startswith("*."):
            if len(entry) <= 2:
                raise ValueError(
                    f"wildcard entry {entry!r} is missing a domain (use *.example.com)"
                )
            continue
        if "*" in entry:
            raise ValueError(
                f"wildcard pattern {entry!r} is not supported "
                '(only the "*." prefix is allowed)'
            )


__all__ = [
    "SYSTEM_SETTING_REGISTRY",
    "SettingSpec",
    "encode_setting_value",
    "validate_setting_update",
    "validate_ssrf_whitelist_entries",
]
