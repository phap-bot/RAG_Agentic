from rag_agentic.sandbox.template_catalog import (
    RemoteTemplate,
    classify_weknora_template,
    deduplicate_templates,
    ensure_template_key,
    hide_superseded_templates,
    is_template_build_failed,
    is_template_ready,
    pick_desktop_template,
    pick_standard_template,
    sandbox_identity,
    sort_templates,
    template_ids,
    template_status_rank,
)
from rag_agentic.sandbox.tenant_config import (
    CubeSandboxConfig,
    E2BSandboxConfig,
    TenantSandboxConfig,
)


def test_identity_uses_only_active_provider_operability_fields():
    config = TenantSandboxConfig(
        sandbox_type="cube",
        default_timeout_sec=10,
        cube=CubeSandboxConfig(
            api_url="https://cube.example",
            proxy_url="https://proxy.example",
            sandbox_domain="sandbox.example",
            api_key="secret",
        ),
        e2b=E2BSandboxConfig(api_key="inactive-provider-key"),
    )
    identity = sandbox_identity(config)
    assert identity.provider == "cube"
    assert identity.api_key == "secret"
    assert identity.sandbox_domain == "sandbox.example"

    config.default_timeout_sec = 900
    config.e2b.api_key = "changed-but-inactive"
    assert ensure_template_key(7, config) == ensure_template_key(7, config)
    assert "secret" not in ensure_template_key(7, config)
    config.cube.api_key = "rotated"
    assert ensure_template_key(7, config) != ensure_template_key(7, TenantSandboxConfig())


def test_status_rank_and_template_pick_skip_failed_builds():
    assert template_status_rank(" READY ") == 3
    assert template_status_rank("building") == 2
    assert is_template_ready("succeeded")
    assert is_template_build_failed("untagged")
    templates = [
        RemoteTemplate("failed", "weknora", "failed", standard=True),
        RemoteTemplate("pending", "weknora-pending", "building", standard=True),
        RemoteTemplate("ready", "weknora-old", "ready", standard=True),
        RemoteTemplate("desktop", "desktop", "ready", desktop=True),
    ]
    assert pick_standard_template(templates).id == "ready"
    assert pick_desktop_template(templates).id == "desktop"


def test_dedup_merges_flags_prefers_stronger_status_and_keeps_name_and_image():
    templates = deduplicate_templates(
        [
            RemoteTemplate(" tpl ", "weknora", "building", image="image:1", standard=True),
            RemoteTemplate(
                "tpl", "org/weknora", "ready", version="v2", updated_at="now", desktop=True
            ),
            RemoteTemplate("", "anonymous-a"),
            RemoteTemplate("", "anonymous-b"),
        ]
    )
    assert len(templates) == 3
    assert templates[0].standard is True
    assert templates[0].desktop is True
    assert templates[0].status == "ready"
    assert templates[0].version == "v2"
    assert templates[0].name == "org/weknora"
    assert templates[0].image == "image:1"


def test_template_projection_helpers_filter_superseded_and_sort_stably():
    templates = [
        RemoteTemplate("z", "zeta", standard=True),
        RemoteTemplate("d2", "desktop-old", desktop=True),
        RemoteTemplate("d1", "desktop-new", desktop=True),
        RemoteTemplate("a", "alpha"),
    ]
    assert template_ids(templates, desktop=True) == ["d2", "d1"]
    assert [item.id for item in hide_superseded_templates(templates, "d1", desktop=True)] == [
        "z",
        "d1",
        "a",
    ]
    assert [item.id for item in sort_templates(templates)] == ["z", "d1", "d2", "a"]


def test_template_classification_prefers_alias_and_normalizes_image_registry_tags():
    assert classify_weknora_template("org/weknora-desktop", "wechatopenai/weknora-sandbox:main") == (
        False,
        True,
    )
    assert classify_weknora_template(
        "", "docker.io/wechatopenai/weknora-sandbox@sha256:abc"
    ) == (True, False)
    assert classify_weknora_template(
        "", "registry.example:5000/wechatopenai/weknora-sandbox:main-desktop-cube"
    ) == (False, True)
    assert classify_weknora_template("other", "ubuntu:latest") == (False, False)
