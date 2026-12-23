from rag_agentic.application.conversation_history_indexing import ConversationHistoryIndexer
from rag_agentic.application.conversation_vector_search import ConversationHistoryConfig


class ConfigProvider:
    def __init__(self, config):
        self.config = config
        self.calls = []

    def get_chat_history_config(self, tenant_id):
        self.calls.append(tenant_id)
        return self.config

    def get_retrieval_config(self, _tenant_id):
        raise AssertionError("indexing does not load retrieval parameters")


class Messages:
    def __init__(self, linked=True):
        self.linked = linked
        self.calls = []

    def update_message_knowledge_id(self, message_id, knowledge_id):
        self.calls.append((message_id, knowledge_id))
        return self.linked


class PassageWriter:
    def __init__(self, knowledge_id="doc-1", error=None):
        self.knowledge_id = knowledge_id
        self.error = error
        self.calls = []

    def create_passage_knowledge(self, tenant_id, kb_id, embedding_model_id, passage):
        self.calls.append((tenant_id, kb_id, embedding_model_id, passage))
        if self.error:
            raise self.error
        return self.knowledge_id


def test_index_completed_turn_strips_thinking_creates_passage_and_links_message():
    config = ConversationHistoryConfig(True, "history-kb", "embedding-1")
    provider = ConfigProvider(config)
    messages = Messages()
    writer = PassageWriter()
    indexer = ConversationHistoryIndexer(messages, provider, writer)

    indexed = indexer.index_completed_turn(
        7,
        "What did we decide?",
        "<think>private reasoning</think>We chose Python.",
        "assistant-1",
        "session-1",
    )

    assert indexed
    assert provider.calls == [7]
    assert writer.calls == [
        (7, "history-kb", "embedding-1", "[Session: session-1]\nQ: What did we decide?\nA: We chose Python.")
    ]
    assert messages.calls == [("assistant-1", "doc-1")]


def test_index_completed_turn_skips_unconfigured_or_empty_turns():
    provider = ConfigProvider(ConversationHistoryConfig(enabled=True, knowledge_base_id="history-kb"))
    messages = Messages()
    writer = PassageWriter()
    indexer = ConversationHistoryIndexer(messages, provider, writer)

    assert not indexer.index_completed_turn(7, "question", "answer", "assistant-1", "session-1")
    assert not indexer.index_completed_turn(7, "  ", "<think>only reasoning</think>", "assistant-1", "session-1")
    assert not writer.calls
    assert not messages.calls


def test_index_completed_turn_is_best_effort_when_writer_or_message_link_fails():
    config = ConversationHistoryConfig(True, "history-kb", "embedding-1")
    writer_failure = ConversationHistoryIndexer(
        Messages(), ConfigProvider(config), PassageWriter(error=RuntimeError("queue unavailable"))
    )
    link_failure_messages = Messages(linked=False)
    link_failure = ConversationHistoryIndexer(
        link_failure_messages, ConfigProvider(config), PassageWriter()
    )

    assert not writer_failure.index_completed_turn(7, "q", "a", "assistant-1", "session-1")
    assert not link_failure.index_completed_turn(7, "q", "a", "assistant-1", "session-1")
    assert link_failure_messages.calls == [("assistant-1", "doc-1")]
