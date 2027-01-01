from rag_agentic.agent.tool_loop_guard import (
    MAX_PENDING_POLL_ROUNDS,
    MAX_REPEATED_TOOL_ROUNDS,
    MAX_CYCLIC_TOOL_ROUNDS,
    CYCLIC_TOOL_ROUND_NOTICE_AT,
    PENDING_POLL_NOTICE_AT,
    REPEATED_TOOL_ROUND_NOTICE_AT,
    TOOL_LOOP_NO_PROGRESS,
    TOOL_LOOP_REPEATED_FAILURES,
    ToolLoopGuard,
)
from rag_agentic.models.agent import AgentState, AgentToolCall, ToolResult


def call(
    name="read",
    args=None,
    *,
    raw_arguments=None,
    output="same",
    success=True,
    **result_fields,
):
    return AgentToolCall(
        name=name,
        args=args or {"query": "x"},
        result=ToolResult(success=success, output=output, **result_fields),
        raw_arguments=raw_arguments,
    )


def observe(guard, *calls, waiting_for_child=False):
    return guard.observe(
        calls,
        [item.result.output if item.result is not None else "" for item in calls],
        waiting_for_child=waiting_for_child,
    )


def test_identical_successful_calls_warn_once_then_stop():
    guard = ToolLoopGuard()
    notices = []
    stops = []

    for _ in range(MAX_REPEATED_TOOL_ROUNDS):
        decision = observe(guard, call())
        if decision.notify:
            notices.append(True)
        if decision.stop:
            stops.append(decision.stop)

    assert len(notices) == 1
    assert notices and REPEATED_TOOL_ROUND_NOTICE_AT == 3
    assert stops == [TOOL_LOOP_NO_PROGRESS]


def test_identical_failures_have_distinct_terminal_reason():
    guard = ToolLoopGuard()

    decisions = [
        observe(guard, call(success=False, output="failed"))
        for _ in range(MAX_REPEATED_TOOL_ROUNDS)
    ]

    assert decisions[-1].stop == TOOL_LOOP_REPEATED_FAILURES


def test_alternating_successful_calls_stop_after_no_progress_rounds():
    guard = ToolLoopGuard()
    decisions = []
    for round_number in range(1, MAX_CYCLIC_TOOL_ROUNDS + 3):
        name = "read_a" if round_number % 2 else "read_b"
        decisions.append(observe(guard, call(name)))
        if decisions[-1].stop:
            break

    assert decisions[CYCLIC_TOOL_ROUND_NOTICE_AT + 1].notify
    assert decisions[-1].stop == TOOL_LOOP_NO_PROGRESS
    assert len(decisions) == MAX_CYCLIC_TOOL_ROUNDS + 2


def test_raw_argument_key_order_remains_part_of_call_identity_like_go():
    guard = ToolLoopGuard()
    decisions = [
        observe(
            guard,
            call(
                args={"a": 1, "b": 2},
                raw_arguments=raw_arguments,
            ),
        )
        for raw_arguments in (
            '{"a":1,"b":2}',
            '{"b":2,"a":1}',
            '{"a":1,"b":2}',
            '{"b":2,"a":1}',
        )
    ]

    assert not any(decision.notify for decision in decisions)
    assert not any(decision.stop for decision in decisions)


def test_empty_raw_arguments_do_not_fall_back_to_normalized_arguments():
    guard = ToolLoopGuard()
    empty_raw = call(args={}, raw_arguments="", success=False)
    object_raw = call(args={}, raw_arguments="{}", success=False)

    observe(guard, empty_raw)
    decision = observe(guard, object_raw)

    assert not decision.notify
    assert not decision.stop


def test_changed_results_allow_repeated_polls_to_continue():
    guard = ToolLoopGuard()

    for index in range(MAX_REPEATED_TOOL_ROUNDS + 4):
        decision = observe(
            guard,
            call("get_progress", output=f"progress {index}", poll_pending=True),
        )

    assert decision.stop == ""
    assert decision.notify is False


def test_stable_shell_digest_ignores_unstable_rendered_timing():
    guard = ToolLoopGuard()
    observe(
        guard,
        call("shell_exec", output="completed in 10ms", shell_output_digest=b"s" * 32),
    )
    decision = observe(
        guard,
        call("shell_exec", output="completed in 20ms", shell_output_digest=b"s" * 32),
    )

    assert not decision.notify


def test_unchanged_pending_polls_have_a_larger_dedicated_limit():
    guard = ToolLoopGuard()
    notice_round = None
    stop_round = None

    for round_number in range(1, MAX_PENDING_POLL_ROUNDS + 2):
        decision = observe(guard, call("get_progress", poll_pending=True))
        if decision.notify:
            notice_round = round_number
        if decision.stop:
            stop_round = round_number
            break

    assert notice_round == PENDING_POLL_NOTICE_AT + 1
    assert stop_round == MAX_PENDING_POLL_ROUNDS + 1
    assert decision.stop == TOOL_LOOP_NO_PROGRESS


def test_waiting_tool_or_child_wait_resets_loop_history():
    guard = ToolLoopGuard()
    for _ in range(REPEATED_TOOL_ROUND_NOTICE_AT + 1):
        observe(guard, call())

    observe(guard, call("read_file", wait_pending=True))
    assert not observe(guard, call()).notify
    assert not observe(guard, call()).notify

    observe(guard, call("wait_agent"), waiting_for_child=True)
    assert not observe(guard, call()).notify


def test_image_and_output_file_changes_count_as_progress():
    guard = ToolLoopGuard()
    observe(guard, call(images=["image-a"], image_detail="brief"))
    changed_image = observe(guard, call(images=["image-b"], image_detail="brief"))
    assert not changed_image.notify

    guard.reset()
    observe(guard, call(output_files=[]))
    changed_files = observe(guard, call(output_files=["sandbox:report.csv"]))
    assert not changed_files.notify


def test_none_and_empty_output_file_inspection_are_distinct():
    guard = ToolLoopGuard()
    observe(guard, call(output_files=None))
    changed = observe(guard, call(output_files=[]))
    assert not changed.notify


def test_model_visible_data_images_descriptions_and_files_count_as_progress():
    guard = ToolLoopGuard()

    visible_results = [
        (
            ToolResult(success=True, output="ok", data={"title": "first"}),
            '{"title":"first"}',
        ),
        (
            ToolResult(success=True, output="ok", data={"title": "second"}),
            '{"title":"second"}',
        ),
        (ToolResult(success=True, output="ok", images=["image-a"]), "ok"),
        (ToolResult(success=True, output="ok", images=["image-b"]), "ok"),
        (
            ToolResult(
                success=True,
                output="ok",
                images=["same-image"],
                image_descriptions=["first caption"],
            ),
            "ok",
        ),
        (
            ToolResult(
                success=True,
                output="ok",
                images=["same-image"],
                image_descriptions=["second caption"],
            ),
            "ok",
        ),
        (ToolResult(success=True, output="ok", output_files=["report-a.csv"]), "ok"),
        (ToolResult(success=True, output="ok", output_files=["report-b.csv"]), "ok"),
    ]

    for result, model_output in visible_results:
        decision = guard.observe(
            [AgentToolCall(name="lookup", args={"query": "q"}, result=result)],
            [model_output],
        )
        assert not decision.notify
        assert not decision.stop


def test_mixed_batch_requires_every_call_to_repeat_before_cycle_warning():
    guard = ToolLoopGuard()

    def batch(read_output):
        first = call("read", {"page": "one"}, output=read_output)
        failed = call("edit", {"path": "missing"}, success=False, output="ignored")
        return [first, failed]

    assert not observe(guard, *batch("same")).notify
    assert not observe(guard, *batch("same")).notify
    assert observe(guard, *batch("same")).notify
    changed = observe(guard, *batch("new evidence"))
    assert not changed.notify
    assert not changed.stop
    assert guard._repeated == 0
    assert not guard._notified


def test_diagnostic_churn_does_not_change_failure_identity_or_success_identity():
    for mode, expected_round in (
        ("failure", MAX_REPEATED_TOOL_ROUNDS),
        ("success", MAX_REPEATED_TOOL_ROUNDS),
        ("intermittent", 10),
    ):
        guard = ToolLoopGuard()
        for index in range(expected_round):
            if mode == "failure" or (mode == "intermittent" and index % 2 == 0):
                current = call(
                    "probe",
                    {"id": "same"},
                    success=False,
                    error=f"request {index} failed",
                )
            else:
                current = call(
                    "probe", {"id": "same"}, output="same", data={"trace_id": index}
                )
            decision = observe(guard, current)
        assert decision.stop in {TOOL_LOOP_REPEATED_FAILURES, TOOL_LOOP_NO_PROGRESS}
        assert index + 1 == expected_round


def test_pending_poll_with_unrelated_failed_write_uses_normal_repeated_limit():
    guard = ToolLoopGuard()
    pending = call("poll", {"task": "one"}, output="pending", poll_pending=True)
    failed_write = call("write", {"path": "x"}, success=False, output="ignored")

    for index in range(1, MAX_REPEATED_TOOL_ROUNDS + 1):
        decision = observe(guard, pending, failed_write)
        assert bool(decision.stop) is (index == MAX_REPEATED_TOOL_ROUNDS)
    assert decision.stop == TOOL_LOOP_NO_PROGRESS


def test_pending_attachment_resets_guard_before_permanent_failure_is_counted():
    guard = ToolLoopGuard()
    permanent_failure = call("read_file", {"path": "attachment://doc"}, success=False)
    for _ in range(REPEATED_TOOL_ROUND_NOTICE_AT + 1):
        observe(guard, permanent_failure)

    waiting = call(
        "read_file",
        {"path": "attachment://doc"},
        success=False,
        wait_pending=True,
        error="still being parsed",
    )
    assert not observe(guard, waiting).notify
    assert not observe(guard, permanent_failure).notify
    assert not observe(guard, permanent_failure).notify
    assert observe(guard, permanent_failure).notify


def test_only_successful_wait_for_an_active_child_resets_the_loop_guard():
    for active, success in ((True, True), (False, True), (True, False)):
        guard = ToolLoopGuard()
        calls = [
            call("shell", {"command": "status"}),
            call("wait_agent", {"timeout_ms": 30_000}, success=success),
        ]
        decisions = [
            observe(guard, *calls, waiting_for_child=active)
            for _ in range(MAX_REPEATED_TOOL_ROUNDS)
        ]
        assert bool(decisions[-1].stop) is not (active and success)


def test_invalid_or_empty_batch_resets_history():
    guard = ToolLoopGuard()
    for _ in range(REPEATED_TOOL_ROUND_NOTICE_AT + 1):
        observe(guard, call())

    guard.observe([call()], [])
    assert not observe(guard, call()).notify


def test_runtime_detector_metadata_is_excluded_from_durable_wire_contracts():
    result = ToolResult(
        success=True,
        output="running",
        shell_output_digest=b"x" * 32,
        wait_pending=True,
        poll_pending=True,
    )
    state = AgentState(tool_loop_stop=TOOL_LOOP_NO_PROGRESS)
    tool_call = call(raw_arguments='{"query":"x"}')

    assert set(result.to_wire()) == {"success", "output"}
    assert "raw_arguments" not in tool_call.to_wire()
    assert "tool_loop_stop" not in state.to_wire()
