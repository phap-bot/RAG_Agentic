import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.collaboration_runtime import CollaborationWork
from rag_agentic.application.repository.delegated_transcript import (
    SQLDelegatedTranscriptStore,
    message_artifacts,
    messages,
    metadata,
    sessions,
)
from rag_agentic.models.agent import AgentState, AgentStep, AgentToolCall, ToolResult
from rag_agentic.models.agent_collaboration import CollaborationScope


class DelegatedTranscriptRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'transcripts.db'}")
        metadata.create_all(self.engine)
        self.session_factory = sessionmaker(self.engine, expire_on_commit=False)
        self.store = SQLDelegatedTranscriptStore(self.session_factory)
        self.scope = CollaborationScope(
            tenant_id=17,
            user_id="user-1",
            session_id="parent-session",
            id="parent-message",
        )
        self.work = CollaborationWork(
            self.scope,
            SimpleNamespace(session_id="child-session", name="research"),
            SimpleNamespace(id="run-1", query="Find evidence", message_id="", user_message_id=""),
        )

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def begin_turn(self):
        transcript = self.store.begin_turn(self.work)
        self.work.run.user_message_id = transcript.user_message_id
        self.work.run.message_id = transcript.assistant_message_id
        return transcript

    def test_begin_turn_creates_scoped_go_compatible_session_and_message_pair(self):
        transcript = self.begin_turn()

        with self.session_factory() as db:
            session = db.execute(select(sessions)).mappings().one()
            rows = db.execute(
                select(messages).where(messages.c.session_id == transcript.session_id)
                .order_by(messages.c.role.asc())
            ).mappings().all()

        self.assertEqual("agent_delegated", session["kind"])
        self.assertEqual(17, session["tenant_id"])
        self.assertEqual("user-1", session["user_id"])
        self.assertEqual("research", session["title"])
        self.assertEqual({"assistant", "user"}, {row["role"] for row in rows})
        user = next(row for row in rows if row["role"] == "user")
        assistant = next(row for row in rows if row["role"] == "assistant")
        self.assertEqual("Find evidence", user["content"])
        self.assertTrue(user["is_completed"])
        self.assertEqual("", assistant["content"])
        self.assertFalse(assistant["is_completed"])
        self.assertEqual("run-1", assistant["request_id"])

    def test_resume_validates_session_scope_and_existing_message_roles(self):
        transcript = self.begin_turn()

        self.assertEqual(transcript, self.store.resume_turn(self.work))

        other_user = CollaborationWork(
            CollaborationScope(tenant_id=17, user_id="other-user", session_id="parent", id="message"),
            self.work.member,
            self.work.run,
        )
        with self.assertRaisesRegex(ValueError, "outside the member"):
            self.store.resume_turn(other_user)

    def test_recent_user_message_query_filters_before_limit_and_returns_oldest_first(self):
        transcript = self.begin_turn()
        base = datetime.now(timezone.utc)
        with self.session_factory.begin() as db:
            for index in range(6):
                db.execute(messages.insert().values(
                    id=str(uuid.uuid4()),
                    session_id=transcript.session_id,
                    request_id=f"request-{index}",
                    role="assistant" if index == 4 else "user",
                    content=f"message-{index}",
                    knowledge_references=[],
                    is_completed=True,
                    created_at=base + timedelta(seconds=index),
                    updated_at=base + timedelta(seconds=index),
                    deleted_at=base if index == 3 else None,
                ))

        recent = self.store.get_recent_user_messages(transcript.session_id, 3)

        self.assertEqual(
            ["message-1", "message-2", "message-5"],
            [row["content"] for row in recent],
        )

    def test_finish_turn_persists_agent_state_usage_and_live_artifacts(self):
        transcript = self.begin_turn()
        now = datetime.now(timezone.utc)
        with self.session_factory.begin() as db:
            db.execute(message_artifacts.insert().values(
                id=str(uuid.uuid4()),
                session_id=transcript.session_id,
                message_id=transcript.assistant_message_id,
                position=0,
                url="res://child/report.csv",
                file_name="report.csv",
                file_type=".csv",
                file_size=24,
                content_hash="abc123",
                source_path="/workspace/report.csv",
                mod_time="2026-12-16T09:00:00Z",
                created_at=now,
                deleted_at=None,
            ))
            db.execute(message_artifacts.insert().values(
                id=str(uuid.uuid4()),
                session_id=transcript.session_id,
                message_id=transcript.assistant_message_id,
                position=1,
                url="res://child/removed.csv",
                file_name="removed.csv",
                file_type=".csv",
                file_size=0,
                content_hash="",
                source_path="/workspace/removed.csv",
                mod_time="2026-12-16T09:00:00Z",
                created_at=now,
                deleted_at=now,
            ))

        turn = SimpleNamespace(
            state=AgentState(
                final_answer="Evidence found",
                is_complete=True,
                knowledge_refs=[{"knowledge_id": "knowledge-1"}],
            ),
            completion_steps=[AgentStep(
                iteration=1,
                thought="Search completed",
                tool_calls=[AgentToolCall(
                    name="read_file",
                    result=ToolResult(
                        success=True,
                        output="raw file contents",
                        data={"content": "raw file contents", "path": "report.csv"},
                        images=["data:image/png;base64,raw"],
                    ),
                )],
            )],
        )
        artifacts = self.store.finish_turn(
            self.work, transcript, turn, suspended=False, duration_ms=420
        )

        with self.session_factory() as db:
            assistant = db.execute(
                select(messages).where(messages.c.id == transcript.assistant_message_id)
            ).mappings().one()

        self.assertEqual("Evidence found", assistant["content"])
        self.assertTrue(assistant["is_completed"])
        self.assertEqual("", assistant["run_state"])
        self.assertEqual([{"knowledge_id": "knowledge-1"}], assistant["knowledge_references"])
        self.assertEqual("Search completed", assistant["agent_steps"][0]["thought"])
        stored_tool_result = assistant["agent_steps"][0]["tool_calls"][0]["result"]
        self.assertEqual({"path": "report.csv"}, stored_tool_result["data"])
        self.assertNotIn("images", stored_tool_result)
        self.assertEqual(0, assistant["usage"]["total_tokens"])
        self.assertEqual(420, assistant["agent_duration_ms"])
        self.assertEqual(["report.csv"], [item["file_name"] for item in artifacts])

    def test_suspended_finish_keeps_message_incomplete_with_prompt_run_state(self):
        transcript = self.begin_turn()

        self.store.finish_turn(self.work, transcript, None, suspended=True)

        with self.session_factory() as db:
            assistant = db.execute(
                select(messages).where(messages.c.id == transcript.assistant_message_id)
            ).mappings().one()
        self.assertFalse(assistant["is_completed"])
        self.assertEqual("awaiting_input", assistant["run_state"])

    def test_failed_turn_saves_error_in_an_empty_assistant_message(self):
        transcript = self.begin_turn()

        self.store.finish_turn(self.work, transcript, None, suspended=False, error="provider failed")

        with self.session_factory() as db:
            assistant = db.execute(
                select(messages.c.content, messages.c.is_completed).where(
                    messages.c.id == transcript.assistant_message_id
                )
            ).one()
        self.assertEqual("provider failed", assistant.content)
        self.assertTrue(assistant.is_completed)


if __name__ == "__main__":
    unittest.main()
