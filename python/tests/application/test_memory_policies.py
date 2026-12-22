from rag_agentic.application.memory_prompt import sanitize_memory_content
from rag_agentic.models.memory import (
    MEMORY_REDACTED_PLACEHOLDER,
    is_mostly_redacted_memory,
    memory_item_key,
    normalize_memory_key,
    normalize_topic_key,
    redact_sensitive_memory,
    sanitize_memory_topic,
)


def test_memory_sanitizers_match_prompt_and_key_boundaries():
    assert sanitize_memory_content("第一行\n\n第二行\t结尾  ") == "第一行 第二行 结尾"
    assert sanitize_memory_topic("  database\n engine\x00  ") == "database engine"
    assert sanitize_memory_topic("界" * 90) == "界" * 80
    assert normalize_topic_key("门店的排班管理问题") == normalize_topic_key("门店排班管理")
    assert memory_item_key("生产库问题", "生产库从 MySQL 改成 PostgreSQL") == normalize_topic_key(
        "生产库问题"
    )
    assert normalize_memory_key("偏好 数据库", "unused") == normalize_memory_key(
        "数据库 偏好", "unused"
    )


def test_sensitive_memory_material_is_redacted_and_mostly_secret_is_rejected():
    sensitive_statements = (
        "我的 key 是 sk-abcdefghijklmnop0123456789ABCDEF",
        "用 ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345 拉代码",
        "AKIAIOSFODNN7EXAMPLE 是我们的 access key",
        "登录用 password: hunter2xyz",
        "数据库密码是 Tiger#2024",
        "-----BEGIN RSA PRIVATE KEY----- 开头那段",
        "我的身份证号是 110101199003078515",
        "工资卡 6222 0202 0001 2345 678",
        "我的手机号 13800138000",
        "token 是 abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGH",
    )
    for statement in sensitive_statements:
        redacted, changed = redact_sensitive_memory(statement)
        assert changed, statement
        assert MEMORY_REDACTED_PLACEHOLDER in redacted

    only_secret, _ = redact_sensitive_memory("sk-abcdefghijklmnop0123456789ABCDEF")
    meaningful_note, _ = redact_sensitive_memory("生产库的密码是 hunter2xyz，库跑在法兰克福")
    assert is_mostly_redacted_memory(only_secret)
    assert not is_mostly_redacted_memory(meaningful_note)


def test_sensitive_redaction_leaves_normal_statements_and_long_order_ids():
    for statement in (
        "生产数据库是 PostgreSQL 17，部署在法兰克福",
        "订单号 20260809 的那笔要加急",
        "我在做医疗影像方向的后端开发",
        "回答请直接给结论，不要铺垫",
        "联系邮箱是 alice@example.com",
        "服务跑在 10.0.12.7 的 8080 端口",
    ):
        assert redact_sensitive_memory(statement) == (statement, False)
