from __future__ import annotations

from rag_agentic.agent.tool_timeouts import (
    DEFAULT_TOOL_EXECUTION_TIMEOUT,
    HUMAN_BROWSER_STEP_TIMEOUT,
    SHELL_EXECUTION_TIMEOUT,
    tool_execution_timeout,
)
from rag_agentic.agent.round_runner import _handler_execution_timeout


def test_default_and_long_running_tool_budgets_match_go_engine_policy():
    assert tool_execution_timeout("unknown") == DEFAULT_TOOL_EXECUTION_TIMEOUT
    assert tool_execution_timeout("shell_exec") == SHELL_EXECUTION_TIMEOUT
    assert (
        tool_execution_timeout("local_browser", {"method": "request_help"})
        == HUMAN_BROWSER_STEP_TIMEOUT
    )
    assert (
        tool_execution_timeout("local_browser", {"method": "tab_borrow"})
        == HUMAN_BROWSER_STEP_TIMEOUT
    )
    assert (
        tool_execution_timeout("local_browser", {"method": "click"})
        == DEFAULT_TOOL_EXECUTION_TIMEOUT
    )


def test_wait_budgets_include_time_for_results_after_wait_finishes():
    assert tool_execution_timeout("work_wait", "{}") == 90
    assert tool_execution_timeout("work_wait", '{"wait_sec":0}') == 30
    assert tool_execution_timeout("work_wait", '{"wait_sec":999}') == 330
    assert tool_execution_timeout("work_wait", "invalid") == 90
    assert tool_execution_timeout("wait_agent", {"timeout_ms": 1_000}) == 31
    assert tool_execution_timeout("wait_agent", {"timeout_ms": 60_000}) == 90
    assert tool_execution_timeout("wait_agent", {"timeout_ms": True}) == 60


def test_web_fetch_budget_uses_go_duration_environment_override(monkeypatch):
    monkeypatch.setenv("WEKNORA_WEB_FETCH_TIMEOUT", "1m30s")
    assert tool_execution_timeout("web_fetch") == 95

    monkeypatch.setenv("WEKNORA_WEB_FETCH_TIMEOUT", "+1m.5s")
    assert tool_execution_timeout("web_fetch") == 65.5

    monkeypatch.setenv("WEKNORA_WEB_FETCH_TIMEOUT", "180")
    assert tool_execution_timeout("web_fetch") == 185

    monkeypatch.setenv("WEKNORA_WEB_FETCH_TIMEOUT", "invalid")
    assert tool_execution_timeout("web_fetch") == 35


def test_web_fetch_budget_accepts_host_supplied_shared_fetch_timeout():
    assert tool_execution_timeout("web_fetch", page_fetch_timeout=12.5) == 17.5


def test_handler_declared_timeout_can_extend_but_not_shorten_engine_budget():
    class ExtendedTool:
        def execution_timeout(self):
            return 120

    class ShortTool:
        execution_timeout = 15

    assert _handler_execution_timeout("query", {}, ExtendedTool()) == 120
    assert (
        _handler_execution_timeout("query", {}, ShortTool())
        == DEFAULT_TOOL_EXECUTION_TIMEOUT
    )
