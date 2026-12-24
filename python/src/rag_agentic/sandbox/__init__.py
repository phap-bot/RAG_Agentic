"""Sandbox-facing contracts shared by execution and approval adapters."""

from rag_agentic.sandbox.path_guard import PathDeniedError, PathGuard
from rag_agentic.sandbox.policy import NetworkMode, Policy, WritableRoot
from rag_agentic.sandbox.policy_builder import Access, ApprovalMode, Grant, PolicyBuilder, Workspace
from rag_agentic.sandbox.denial import Denial, DenialReason, ExitStatus
from rag_agentic.sandbox.workspace import DirLayout, WorkspaceError, WorkspaceResolver, sanitize_segment
from rag_agentic.sandbox.environment import build_command_env, env_slice, filter_inherited_env
from rag_agentic.sandbox.command_parser import script_paths
from rag_agentic.sandbox.config_merge import (
    REDACTED_SECRET_PLACEHOLDER,
    SandboxConfigMergeError,
    merge_sandbox_config_for_update,
    sandbox_config_for_response,
)
from rag_agentic.sandbox.network_policy import (
    CubeEgressRule,
    CubeHeaderInject,
    E2BHostRule,
    SandboxNetworkPolicy,
    SandboxNetworkPolicyValidationError,
    canonicalize_deny_out,
    deny_out_covers_all_ipv4,
    validate_sandbox_network_policy,
)
from rag_agentic.sandbox.tenant_config import (
    CubeSandboxConfig,
    DockerSandboxConfig,
    E2BSandboxConfig,
    SkillImageConfig,
    TenantSandboxConfig,
    VolumeMountConfig,
)
from rag_agentic.sandbox.config_validation import (
    IncompleteSandboxConfigError,
    SandboxConfigValidationError,
    SandboxType,
    UnsupportedSandboxTypeError,
    missing_required_fields,
    normalize_cube_dns_servers,
    parse_sandbox_type,
    require_complete_config,
)
from rag_agentic.sandbox.resolved_network import (
    DockerNetworkPolicyTarget,
    RemoteCubeEgressRule,
    RemoteE2BHostRule,
    RemoteHeaderInject,
    RemoteNetworkPolicy,
    apply_docker_network_policy,
    resolve_network_policy,
    resolved_deny_out_removed,
)
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    UnsafeOutboundURLError,
    dial_control_address,
    guarded_dial_socket,
    validate_outbound_url,
)
from rag_agentic.sandbox.effective_config import (
    DOCKER_BACKEND_ENABLED_ENV,
    EffectiveSandboxConfig,
    check_private_endpoint_policy,
    clear_docker_backend_enabled_override,
    default_config,
    detect_local_docker_host,
    docker_backend_enabled,
    docker_skill_image_override,
    effective_template_id,
    resolve_effective_config,
    set_docker_backend_enabled,
    skill_image_fingerprint,
    validate_docker_host,
    validate_docker_network_mode,
    validate_docker_remote_tls,
)
from rag_agentic.sandbox.http_transport import new_sandbox_http_client
from rag_agentic.sandbox.delete_analysis import (
    CommandSegment,
    CommandVerdict,
    DeleteLocation,
    DeleteRule,
    classify_command,
    delete_locations,
    delete_segments,
    delete_targets,
    deletes_stay_below,
)

__all__ = [
    "Access", "ApprovalMode", "Denial", "DenialReason", "ExitStatus", "Grant", "NetworkMode",
    "PathDeniedError", "PathGuard", "Policy", "PolicyBuilder", "Workspace", "WritableRoot",
    "DirLayout", "WorkspaceError", "WorkspaceResolver", "sanitize_segment",
    "build_command_env", "env_slice", "filter_inherited_env",
    "script_paths",
    "CubeEgressRule", "CubeHeaderInject", "E2BHostRule", "SandboxNetworkPolicy",
    "SandboxNetworkPolicyValidationError", "TenantSandboxConfig", "canonicalize_deny_out",
    "deny_out_covers_all_ipv4", "validate_sandbox_network_policy",
    "CubeSandboxConfig", "DockerSandboxConfig", "E2BSandboxConfig", "SkillImageConfig",
    "VolumeMountConfig",
    "IncompleteSandboxConfigError", "SandboxConfigValidationError", "SandboxType",
    "UnsupportedSandboxTypeError", "missing_required_fields", "normalize_cube_dns_servers",
    "parse_sandbox_type", "require_complete_config",
    "DockerNetworkPolicyTarget", "RemoteCubeEgressRule", "RemoteE2BHostRule",
    "RemoteHeaderInject", "RemoteNetworkPolicy", "apply_docker_network_policy",
    "resolve_network_policy", "resolved_deny_out_removed",
    "OutboundURLPolicy", "UnsafeOutboundURLError", "dial_control_address",
    "guarded_dial_socket", "validate_outbound_url",
    "EffectiveSandboxConfig", "check_private_endpoint_policy", "default_config",
    "DOCKER_BACKEND_ENABLED_ENV", "clear_docker_backend_enabled_override",
    "detect_local_docker_host", "docker_backend_enabled", "docker_skill_image_override", "effective_template_id",
    "resolve_effective_config", "skill_image_fingerprint", "validate_docker_host",
    "set_docker_backend_enabled",
    "validate_docker_network_mode", "validate_docker_remote_tls",
    "new_sandbox_http_client",
    "REDACTED_SECRET_PLACEHOLDER", "SandboxConfigMergeError",
    "merge_sandbox_config_for_update", "sandbox_config_for_response",
    "CommandSegment", "CommandVerdict", "DeleteLocation", "DeleteRule", "classify_command",
    "delete_locations", "delete_segments", "delete_targets", "deletes_stay_below",
]
