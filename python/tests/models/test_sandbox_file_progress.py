from rag_agentic.models.sandbox_file_progress import (
    EDIT_SANDBOX_FILE_NAME,
    WRITE_SANDBOX_FILE_NAME,
    SandboxFileProgress,
    close_partial_json,
    count_content_lines,
    is_sandbox_mutation_tool,
)


def test_content_line_count_matches_file_line_semantics():
    cases = {"": 0, "hello": 1, "hello\n": 1, "hello\nworld": 2, "hello\nworld\n": 2, "a\n\nb": 3}
    assert {content: count_content_lines(content) for content in cases} == cases


def test_write_progress_waits_for_path_then_reports_lines_bytes_and_bounded_fields():
    progress = SandboxFileProgress(WRITE_SANDBOX_FILE_NAME, min_interval=0)
    assert progress.feed('{"path":"') is None
    initial = progress.feed('/workspace/output/deck.py","content":"')
    assert initial == {
        "path": "/workspace/output/deck.py",
        "added_lines": 0,
        "removed_lines": 0,
        "bytes": 0,
    }

    update = progress.feed("line1\\nline2\\nline3")
    assert update["added_lines"] == 3
    assert update["removed_lines"] == 0
    assert update["bytes"] == len("line1\nline2\nline3".encode())
    assert update["preview"] == "line1\nline2\nline3"
    assert "content" not in update


def test_write_progress_publishes_a_path_before_its_json_string_is_closed():
    progress = SandboxFileProgress(WRITE_SANDBOX_FILE_NAME, min_interval=0)
    payload = progress.feed('{"path":"/workspace/out')
    assert payload["path"] == "/workspace/out"
    assert payload["bytes"] == 0
    next_payload = progress.feed('put.py","content":"')
    assert next_payload["path"] == "/workspace/output.py"


def test_write_preview_caps_at_first_ten_lines():
    progress = SandboxFileProgress(WRITE_SANDBOX_FILE_NAME, min_interval=0)
    raw = '{"path":"/workspace/a.py","content":"' + "\\n".join(f"line-{i}" for i in range(15)) + '"}'
    payload = progress.feed(raw)
    assert payload["added_lines"] == 15
    assert payload["preview"] == "\n".join(f"line-{i}" for i in range(10))
    assert payload["preview"].count("\n") + 1 == 10


def test_write_progress_counts_utf8_bytes_and_keeps_preview_stable_after_cap():
    progress = SandboxFileProgress(WRITE_SANDBOX_FILE_NAME, min_interval=0)
    progress.feed('{"path":"p","content":"')
    emoji = progress.feed("🚀")
    assert emoji["bytes"] == 4
    assert emoji["preview"] == "🚀"
    long = progress.feed("\\n" + "\\n".join(f"l{i}" for i in range(10)) + "\\nextra")
    assert long["added_lines"] == 12
    assert long["preview"] == "🚀\nl0\nl1\nl2\nl3\nl4\nl5\nl6\nl7\nl8"


def test_edit_progress_counts_removed_and_added_lines():
    progress = SandboxFileProgress(EDIT_SANDBOX_FILE_NAME, min_interval=0)
    payload = progress.feed(
        '{"path":"/workspace/a.py","edits":[{"old_string":"a\\nb\\n","new_string":"a\\nb\\nc\\nd\\n"}]}'
    )
    assert payload == {
        "path": "/workspace/a.py",
        "added_lines": 4,
        "removed_lines": 2,
        "bytes": len('{"path":"/workspace/a.py","edits":[{"old_string":"a\\nb\\n","new_string":"a\\nb\\nc\\nd\\n"}]}'.encode()),
    }


def test_edit_progress_can_parse_a_closable_partial_json_prefix():
    progress = SandboxFileProgress(EDIT_SANDBOX_FILE_NAME, min_interval=0)
    payload = progress.feed(
        '{"path":"/workspace/a.py","edits":[{"old_string":"foo","new_string":"foo\\nbar\\nbaz'
    )
    assert payload["path"] == "/workspace/a.py"
    assert payload["added_lines"] == 3
    assert payload["removed_lines"] == 1


def test_edit_line_stats_accept_aliases_and_fall_back_to_root_strings():
    progress = SandboxFileProgress(EDIT_SANDBOX_FILE_NAME, min_interval=0)
    payload = progress.feed('{"oldText":"one\\ntwo","newText":"replacement"}')
    assert payload["removed_lines"] == 2
    assert payload["added_lines"] == 1


def test_partial_json_closer_preserves_escaped_quotes_and_nested_structures():
    partial = '{"path":"/x","edits":[{"new_string":"a\\\"b'
    closed = close_partial_json(partial)
    assert closed.endswith('"}]}')
    assert __import__("json").loads(closed)["edits"][0]["new_string"] == 'a"b'
    assert close_partial_json('{"complete":true}') == '{"complete":true}'


def test_progress_throttles_same_line_byte_updates_but_emits_line_changes():
    now = [0.0]
    progress = SandboxFileProgress(WRITE_SANDBOX_FILE_NAME, min_interval=0.12, clock=lambda: now[0])
    initial = progress.feed('{"path":"x","content":"a')
    assert initial["added_lines"] == 1
    assert progress.feed("b") is None
    now[0] = 0.12
    byte_update = progress.feed("c")
    assert byte_update["bytes"] == 3
    line_update = progress.feed("\\nnext")
    assert line_update["added_lines"] == 2


def test_only_sandbox_mutation_tools_are_tracked():
    assert is_sandbox_mutation_tool(WRITE_SANDBOX_FILE_NAME)
    assert is_sandbox_mutation_tool(EDIT_SANDBOX_FILE_NAME)
    assert not is_sandbox_mutation_tool("thinking")
    assert SandboxFileProgress("other", min_interval=0).feed('{"path":"x"}') is None
