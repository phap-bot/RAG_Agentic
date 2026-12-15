import json
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from dataclasses import replace
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationTaskRuntime
from rag_agentic.application.repository.agent_collaboration import (
    CollaborationClosed,
    CollaborationConflict,
    CollaborationStoreError,
    SQLAgentCollaborationStore,
)
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.agent_collaboration import CollaborationEvent, CollaborationResult, CollaborationScope


class CollaborationSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'scheduler.db'}", connect_args={"timeout": 5})
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.store = SQLAgentCollaborationStore(sessions)
        self.scope = CollaborationScope(tenant_id=7, user_id="user-1", session_id="session-1", id="group-1")
        self.store.ensure(self.scope)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def wait_for(self, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail("condition did not become true before timeout")

    def test_tick_claims_and_commits_result_once_without_storing_answer_twice(self):
        calls = []

        def runner(_cancel, work):
            calls.append(work.run.id)
            return CollaborationResult(answer="child answer", evidence="source evidence")

        runtime = CollaborationTaskRuntime(self.store, runner)
        member_id = runtime.spawn(self.scope, "spawn", "research", "agent", "{}", "find sources")
        runtime.tick()
        self.wait_for(lambda: self.store.read(self.scope).members[0].runs[0].state == "succeeded")

        group = self.store.read(self.scope)
        run = group.members[0].runs[0]
        self.assertEqual("", run.result.answer)
        event_result = json.loads(group.events[0].content)["result"]
        self.assertEqual("child answer", event_result["answer"])
        self.assertEqual("source evidence", run.result.evidence)
        self.assertEqual([run.id], calls)
        self.assertEqual(member_id, group.members[0].id)

    def test_group_concurrency_limit_is_shared_by_competing_scheduler_instances(self):
        entered = []
        entered_lock = threading.Lock()
        release = threading.Event()
        peak = 0
        live = 0
        peak_lock = threading.Lock()

        def runner(_cancel, _work):
            nonlocal live, peak
            with peak_lock:
                live += 1
                peak = max(peak, live)
            with entered_lock:
                entered.append(True)
            release.wait(5)
            with peak_lock:
                live -= 1
            return CollaborationResult(answer="done")

        first = CollaborationTaskRuntime(self.store, runner, concurrency=2)
        second = CollaborationTaskRuntime(self.store, runner, concurrency=2)
        for index in range(5):
            first.spawn(self.scope, f"spawn-{index}", f"task_{index}", "agent", "{}", "q")
        first.start()
        second.start()
        self.wait_for(lambda: len(entered) == 2)
        time.sleep(0.05)
        self.assertEqual(2, len(entered))
        release.set()
        self.wait_for(lambda: all(member.runs[-1].state == "succeeded" for member in self.store.read(self.scope).members))
        first.stop(timeout=5)
        second.stop(timeout=5)
        self.assertEqual(2, peak)

    def test_expired_running_child_is_fenced_without_replay_while_queue_continues(self):
        first_id = self.runtime_spawn("first")
        self.runtime_spawn("second")
        self.store.change(self.scope, lambda group: (
            setattr(group.members[0].runs[0], "state", "running"),
            setattr(group.members[0].runs[0], "owner", "lost-worker"),
            setattr(group.members[0].runs[0], "lease", datetime(2000, 1, 1, tzinfo=timezone.utc)),
        ))
        calls = []
        runtime = CollaborationTaskRuntime(self.store, lambda _cancel, work: (
            calls.append(work.run.id) or CollaborationResult(answer="recovered queued work")
        ))
        runtime.tick()
        self.wait_for(lambda: self.store.read(self.scope).members[1].runs[0].state == "succeeded")
        group = self.store.read(self.scope)
        self.assertEqual("needs_attention", group.members[0].runs[0].state)
        self.assertNotIn(first_id, calls)
        self.assertEqual("executor lease expired; execution was not replayed", group.members[0].runs[0].result.error)

    def runtime_spawn(self, name):
        return CollaborationTaskRuntime(self.store).spawn(self.scope, f"spawn-{name}", name, "agent", "{}", "q")

    def test_runner_error_and_truncated_result_are_terminal_failures(self):
        self.runtime_spawn("failure")
        self.runtime_spawn("truncated")

        def runner(_cancel, work):
            if work.member.name == "failure":
                raise RuntimeError("provider failed")
            return CollaborationResult(answer="partial", truncated=True)

        runtime = CollaborationTaskRuntime(self.store, runner)
        runtime.tick()
        self.wait_for(lambda: all(member.runs[0].state in {"failed", "succeeded"} for member in self.store.read(self.scope).members))
        group = self.store.read(self.scope)
        self.assertEqual("failed", group.members[0].runs[0].state)
        self.assertEqual("provider failed", group.members[0].runs[0].result.error)
        self.assertEqual("failed", group.members[1].runs[0].state)
        self.assertIn("partial, not a complete deliverable", group.members[1].runs[0].result.error)

    def test_interruption_cancels_cooperative_worker_and_fences_its_late_result(self):
        entered = threading.Event()

        def runner(cancel, _work):
            entered.set()
            cancel.wait(3)
            return CollaborationResult(answer="late answer")

        runtime = CollaborationTaskRuntime(self.store, runner, poll_interval=0.01, lease_seconds=1)
        runtime.spawn(self.scope, "spawn", "child", "agent", "{}", "q")
        runtime.start()
        self.assertTrue(entered.wait(3))
        runtime.cancel(self.scope)
        self.wait_for(lambda: self.store.read(self.scope).status == "cancelled")
        runtime.stop(timeout=5)
        group = self.store.read(self.scope)
        run = group.members[0].runs[0]
        self.assertEqual("cancelled", run.state)
        self.assertEqual("", run.result.answer)
        self.assertEqual("cancelled", group.events[0].kind)
        self.assertEqual("late answer", json.loads(group.events[0].content)["result"]["answer"])

    def test_unconsumed_followup_is_converted_into_a_single_new_run(self):
        entered = threading.Event()
        release = threading.Event()
        calls = []

        def runner(_cancel, work):
            calls.append(work.run.query)
            if len(calls) == 1:
                entered.set()
                release.wait(3)
                return CollaborationResult(answer="first answer")
            return CollaborationResult(answer="followup answer")

        runtime = CollaborationTaskRuntime(self.store, runner, poll_interval=0.01, lease_seconds=1)
        member_id = runtime.spawn(self.scope, "spawn", "child", "agent", "{}", "initial")
        runtime.start()
        self.assertTrue(entered.wait(3))
        original_run = self.store.read(self.scope).members[0].runs[0].id
        runtime.send(self.scope, "followup", member_id, "do the next part", original_run, True)
        release.set()
        self.wait_for(lambda: len(self.store.read(self.scope).members[0].runs) == 2
                      and self.store.read(self.scope).members[0].runs[1].state == "succeeded")
        runtime.stop(timeout=5)
        group = self.store.read(self.scope)
        self.assertEqual(["initial", "do the next part"], calls)
        self.assertEqual("first answer", json.loads(group.events[0].content)["result"]["answer"])
        self.assertEqual("followup answer", json.loads(group.events[1].content)["result"]["answer"])

    def test_suspended_child_waits_for_prompt_resolution_instead_of_finishing(self):
        self.runtime_spawn("child")
        self.store.change(self.scope, lambda group: setattr(group.members[0].runs[0], "prompt_id", "prompt-1"))
        runtime = CollaborationTaskRuntime(
            self.store, lambda _cancel, _work: CollaborationResult(suspended=True),
        )
        runtime.tick()
        self.wait_for(lambda: self.store.read(self.scope).members[0].runs[0].state == "waiting")
        group = self.store.read(self.scope)
        run = group.members[0].runs[0]
        self.assertEqual("", run.owner)
        self.assertEqual("waiting", group.events[0].kind)
        self.assertEqual("prompt_required", json.loads(group.events[0].content)["type"])

    def test_inbox_ack_owner_fence_and_parent_finish_sequence(self):
        entered = threading.Event()
        release = threading.Event()
        captured = []

        def runner(_cancel, work):
            captured.append(work)
            entered.set()
            release.wait(3)
            return CollaborationResult(answer="child result")

        runtime = CollaborationTaskRuntime(self.store, runner, poll_interval=0.01, lease_seconds=1)
        member_id = runtime.spawn(self.scope, "spawn", "child", "agent", "{}", "initial")
        runtime.tick()
        self.assertTrue(entered.wait(3))
        work = captured[0]
        runtime.send(self.scope, "message", member_id, "use this source")
        inbox = runtime.inbox(work, 0)
        self.assertEqual("use this source", inbox[0].content)
        self.assertEqual(1, self.store.read(self.scope).members[0].runs[0].delivered_sequence)
        runtime.check_owner(work)
        with self.assertRaises(CollaborationConflict):
            runtime.check_owner(replace(work, run=replace(work.run, owner="stale-owner")))
        observed = self.store.read(self.scope).next_sequence
        self.assertFalse(runtime.finish(self.scope, observed))  # an active child fences parent finish

        release.set()
        self.wait_for(lambda: self.store.read(self.scope).members[0].runs[0].state == "succeeded")
        group = self.store.read(self.scope)
        self.assertEqual(2, group.next_sequence)  # parent guidance plus the child result
        self.assertFalse(runtime.finish(self.scope, 0))
        self.assertTrue(runtime.finish(self.scope, group.next_sequence))
        self.assertEqual("completed", self.store.read(self.scope).status)

    def test_wait_timeout_cancellation_preexisting_event_and_closed_group(self):
        runtime = CollaborationTaskRuntime(self.store, poll_interval=0.005)
        self.assertFalse(runtime.wait(self.scope, 0, 0.01))
        canceled = threading.Event()
        canceled.set()
        with self.assertRaisesRegex(CollaborationStoreError, "wait canceled"):
            runtime.wait(self.scope, 0, 1, cancellation_event=canceled)
        runtime.spawn(self.scope, "spawn", "child", "agent", "{}", "q")
        runtime.interrupt(self.scope, "child")
        self.assertTrue(runtime.wait(self.scope, 0, 1))
        runtime.cancel(self.scope)
        with self.assertRaises(CollaborationClosed):
            runtime.wait(self.scope, 0, 1)

    def test_parent_claim_checkpoint_and_stale_owner_fence(self):
        runtime = CollaborationTaskRuntime(self.store, lease_seconds=10)
        first = runtime.claim_parent(self.scope)
        with self.assertRaisesRegex(ValueError, "already running"):
            runtime.claim_parent(self.scope)

        until = datetime.now(timezone.utc)
        first.seen = 7
        first.save_wait(b'{"safe":true}', until)
        saved = self.store.read(self.scope)
        self.assertEqual(first.owner, saved.parent_owner)
        self.assertEqual(b'{"safe":true}', saved.parent_wait.snapshot)
        self.assertEqual(7, saved.parent_wait.after)
        self.assertEqual(until, saved.parent_wait.until)

        self.store.change(self.scope, lambda group: setattr(group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc)))
        second = runtime.claim_parent(self.scope)
        self.assertNotEqual(first.owner, second.owner)
        with self.assertRaises(CollaborationConflict):
            first.check()
        with self.assertRaises(CollaborationConflict):
            first.clear_wait()
        self.assertIsNone(self.store.read(self.scope).parent_wait)
        second.check()

    def test_parent_heartbeat_renews_lease_and_allows_completed_delivery(self):
        runtime = CollaborationTaskRuntime(self.store, poll_interval=0.005, lease_seconds=0.3)
        binding = runtime.claim_parent(self.scope)
        original_lease = self.store.read(self.scope).parent_lease
        canceled, stop = binding.start()
        self.wait_for(lambda: self.store.read(self.scope).parent_lease > original_lease, timeout=2)
        binding.check()
        self.assertFalse(canceled.is_set())

        self.assertTrue(runtime.finish(self.scope, 0, parent_owner=binding.owner))
        time.sleep(0.15)
        self.assertFalse(canceled.is_set())  # completed parents may finish stream delivery
        stop()

    def test_parent_finalization_authority_is_separate_from_execution_authority(self):
        runtime = CollaborationTaskRuntime(self.store)
        binding = runtime.claim_parent(self.scope)
        self.store.change(self.scope, lambda group: (
            setattr(group, "status", "cancelling"),
            setattr(group, "parent_close_pending", True),
        ))
        runtime.check_parent_finalization(self.scope, binding.owner)
        with self.assertRaises(CollaborationConflict):
            binding.check()

    def test_parent_recovery_claims_a_preexisting_event_once_and_resumes_safe_snapshot(self):
        original = CollaborationTaskRuntime(self.store, lease_seconds=2)
        binding = original.claim_parent(self.scope)
        wait_until = datetime.now(timezone.utc) + timedelta(hours=1)
        binding.save_wait(b'{"safe":true}', wait_until)
        self.store.change(self.scope, lambda group: (
            setattr(group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc)),
            setattr(group, "next_sequence", 1),
            setattr(group, "events", [CollaborationEvent(1, "child", "run-1", "succeeded", "result")]),
        ))
        entered, release = threading.Event(), threading.Event()
        calls = []

        def wake(cancel, recovered, snapshot):
            calls.append((recovered, snapshot))
            entered.set()
            release.wait(3)
            recovered.clear_wait()

        first = CollaborationTaskRuntime(self.store, wake_parent=wake, lease_seconds=2)
        second = CollaborationTaskRuntime(self.store, wake_parent=wake, lease_seconds=2)
        tickers = [threading.Thread(target=runtime.tick) for runtime in (first, second)]
        for ticker in tickers:
            ticker.start()
        for ticker in tickers:
            ticker.join()
        self.assertTrue(entered.wait(3))
        self.assertEqual(1, len(calls))
        recovered, snapshot = calls[0]
        self.assertEqual(b'{"safe":true}', snapshot)
        self.assertEqual(0, recovered.seen)  # the resumed parent must still observe the result event
        self.assertEqual(wait_until, recovered.wait_until)
        with self.assertRaises(CollaborationConflict):
            binding.check()

        release.set()
        self.wait_for(lambda: self.store.read(self.scope).parent_wait is None)

    def test_parent_recovery_waits_for_input_or_event_and_honors_durable_input(self):
        binding = CollaborationTaskRuntime(self.store).claim_parent(self.scope)
        binding.save_wait(b"checkpoint", datetime.now(timezone.utc) + timedelta(hours=1))
        self.store.change(self.scope, lambda group: setattr(
            group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc),
        ))
        calls = []
        runtime = CollaborationTaskRuntime(
            self.store,
            wake_parent=lambda _cancel, _binding, snapshot: calls.append(snapshot),
        )
        runtime.tick()
        self.assertEqual([], calls)
        self.assertIsNotNone(self.store.read(self.scope).parent_wait)

        self.store.change(self.scope, lambda group: setattr(group, "parent_lease", datetime.min.replace(tzinfo=timezone.utc)))
        input_runtime = CollaborationTaskRuntime(
            self.store,
            wake_parent=lambda _cancel, _binding, snapshot: calls.append(snapshot),
            parent_input=lambda _scope, message_id: message_id == self.scope.id,
            lease_seconds=2,
        )
        input_runtime.tick()
        self.wait_for(lambda: len(calls) == 1)
        self.assertEqual(b"checkpoint", calls[0])

    def test_expired_parent_uses_retryable_close_outbox_without_replaying_snapshot(self):
        original = CollaborationTaskRuntime(self.store, lease_seconds=2)
        parent = original.claim_parent(self.scope)
        original.spawn(self.scope, "spawn", "child", "agent", "{}", "work", parent_owner=parent.owner)
        parent.save_wait(b"must not replay", datetime.now(timezone.utc) + timedelta(hours=1))
        self.store.change(self.scope, lambda group: (
            setattr(group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc)),
            setattr(group, "deadline", datetime(2000, 1, 1, tzinfo=timezone.utc)),
        ))
        attempts = []

        def failed_delivery(_cancel, binding, snapshot):
            attempts.append(snapshot)
            self.assertIsNone(snapshot)
            binding.runtime.check_parent_finalization(binding.scope, binding.owner)
            raise RuntimeError("temporary stream delivery failure")

        retrying = CollaborationTaskRuntime(self.store, wake_parent=failed_delivery, lease_seconds=2)
        retrying.tick()
        self.wait_for(lambda: bool(attempts))
        closing = self.store.read(self.scope)
        self.assertEqual("cancelling", closing.status)
        self.assertTrue(closing.parent_close_pending)
        self.assertEqual("cancelled", closing.members[0].runs[0].state)

        self.store.change(self.scope, lambda group: setattr(
            group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc),
        ))
        def successful_delivery(_cancel, binding, snapshot):
            self.assertIsNone(snapshot)
            binding.runtime.check_parent_finalization(binding.scope, binding.owner)
            attempts.append(snapshot)

        successful = CollaborationTaskRuntime(
            self.store,
            wake_parent=successful_delivery,
            runner=lambda _cancel, _work: self.fail("uncertain child execution must never replay"),
            lease_seconds=2,
        )
        successful.tick()
        self.wait_for(lambda: self.store.read(self.scope).status == "cancelled")
        closed = self.store.read(self.scope)
        self.assertFalse(closed.parent_close_pending)
        self.assertEqual([None, None], attempts)

    def test_scheduler_stop_cancels_parent_recovery_without_canceling_the_group(self):
        entered, canceled = threading.Event(), threading.Event()

        def wake(cancellation, _binding, _snapshot):
            entered.set()
            cancellation.wait(3)
            canceled.set()

        runtime = CollaborationTaskRuntime(self.store, wake_parent=wake, poll_interval=0.01, lease_seconds=1)
        parent = runtime.claim_parent(self.scope)
        parent.save_wait(b"checkpoint", datetime.now(timezone.utc) - timedelta(seconds=1))
        self.store.change(self.scope, lambda group: setattr(
            group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc),
        ))

        runtime.start()
        self.assertTrue(entered.wait(3))
        runtime.stop(timeout=3)
        self.assertTrue(canceled.is_set())
        current = self.store.read(self.scope)
        self.assertEqual("active", current.status)
        self.assertIsNotNone(current.parent_wait)

    def test_failed_live_parent_resume_cancels_group_without_replaying_snapshot(self):
        parent = CollaborationTaskRuntime(self.store).claim_parent(self.scope)
        parent.save_wait(b"safe checkpoint", datetime.now(timezone.utc) - timedelta(seconds=1))
        self.store.change(self.scope, lambda group: setattr(
            group, "parent_lease", datetime(2000, 1, 1, tzinfo=timezone.utc),
        ))
        attempts = []

        def fail_resume(_cancel, _binding, snapshot):
            attempts.append(snapshot)
            raise RuntimeError("parent engine could not be resumed")

        runtime = CollaborationTaskRuntime(self.store, wake_parent=fail_resume)
        runtime.tick()
        self.wait_for(lambda: self.store.read(self.scope).status == "cancelled")
        self.assertEqual([b"safe checkpoint"], attempts)
        self.assertIsNone(self.store.read(self.scope).parent_wait)


if __name__ == "__main__":
    unittest.main()
